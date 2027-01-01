"""Makes reader-v5-int8.xml and .bin: V5 with most convolutions in 8 bit, for processors without AMX. Needs: pip install nncf openvino onnx

    python tools/make_int8.py --ckpt reader-v5.pt --out reader-v5-int8.xml

1. OpenVINO's NNCF learns the number range in front of every convolution on tiles from public pages of five scrolls. No labels are used.
   The tiles are 192 pixels wide, because a tile of 384 would need 15 GB of memory (this way it takes 5).
2. The few tables of the network that depend on the size of a tile are taken from the network for 384 pixels.
3. The pooling over depth and the first half of the way back up (dec5, dec4, dec3) get their full numbers back. They lose the most and cost little time.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import nncf
import numpy as np
import openvino as ov
from openvino import opset13 as op

from reader_v5.cli import open_array, to_u8
from reader_v5.infer import TILE, centre_layers, normalise
from reader_v5.network import LAYERS
from reader_v5.portable import convert

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PAGES = [f"{BUCKET}{scroll}/segments/{page}.zarr" for scroll, page in (
    ("PHerc0841", "20260220213127-w00/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531"),
    ("PHerc0841", "20260221022814-auto_grown_20260220174252405/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531"),
    ("PHerc0814", "20250925161630-auto_grown_20250925161630635/surface-volumes/9.362um-1.2m-113keV-volume-20250804134230"),
    ("PHerc0814", "20250925182632-auto_grown_20250925182632715/surface-volumes/9.362um-1.2m-113keV-volume-20250804134230"),
    ("PHerc0343P", "20250902170435--5_b2/surface-volumes/8.64um-1.2m-116keV-volume-20250521134555"),
    ("PHerc0343P", "20250902170441--4_b2/surface-volumes/8.64um-1.2m-116keV-volume-20250521134555"),
    ("PHerc0009B", "20250510172639/surface-volumes/8.64um-1.2m-116keV-volume-20250521125136"),
    ("PHerc0009B", "20250511200236/surface-volumes/8.64um-1.2m-116keV-volume-20250521125136"),
    ("PHerc0306B", "20261028110559-w074own_touchup_V5Rc/surface-volumes/8.64um-1.2m-116keV-volume-20250521133212"),
    ("PHerc0306B", "20261028110559-w074own_touchup_V5Rc/surface-volumes/8.64um-1.2m-116keV-volume-20261202112005"),
)]
FULL = ("volumetric/zpool", "volumetric/dec5", "volumetric/dec4", "volumetric/dec3")      # these layers stay as they are
SMALL = 192


def tiles_of(page: str, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """n tiles from random places of the page that are at least 80% papyrus."""
    arr, out = open_array(page), []
    d, h, w = arr.shape
    for _ in range(60 * n):
        y, x = int(rng.integers(0, h - SMALL + 1)), int(rng.integers(0, w - SMALL + 1))
        if (np.asarray(arr[d // 2, y : y + SMALL, x : x + SMALL]) > 0).mean() < 0.8:
            continue
        out.append(normalise(centre_layers(to_u8(np.asarray(arr[:, y : y + SMALL, x : x + SMALL]))))[None, None])
        if len(out) == n:
            break
    print(f"{len(out)} tiles from {page[len(BUCKET):] if page.startswith(BUCKET) else page}", flush=True)
    return out


def constant(value: np.ndarray, kind, name: str):
    c = op.constant(value, dtype=kind)
    c.set_friendly_name(name)
    return c.output(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="reader-v5.pt")
    ap.add_argument("--out", required=True, help="reader-v5-int8.xml")
    ap.add_argument("--pages", nargs="+", default=PAGES, help="surface volumes to learn the number ranges on (default: ten public pages)")
    ap.add_argument("--tiles", type=int, default=96)
    args = ap.parse_args()
    rng, core, t = np.random.default_rng(5), ov.Core(), time.time()
    each = -(-args.tiles // len(args.pages))
    tiles = [x for page in args.pages for x in tiles_of(page, each, rng)][: args.tiles]
    with tempfile.TemporaryDirectory() as tmp:
        small = core.read_model(convert(args.ckpt, Path(tmp) / "small.onnx", tile=SMALL))
        large = core.read_model(convert(args.ckpt, Path(tmp) / "large.onnx", tile=TILE))
        a, b = small.get_ordered_ops(), large.get_ordered_ops()
        assert [o.get_type_name() for o in a] == [o.get_type_name() for o in b], "the two networks differ in more than the tile"
        tables = {x.get_friendly_name(): (x, y) for x, y in zip(a, b) if x.get_type_name() == "Constant"}
        others = sorted({o.get_type_name() for o in b} - {"Convolution", "Constant", "Convert", "Parameter", "Result"})
        net = nncf.quantize(small, nncf.Dataset([{"layers": x} for x in tiles]), subset_size=len(tiles), preset=nncf.QuantizationPreset.MIXED,
                            target_device=nncf.TargetDevice.CPU, fast_bias_correction=True, ignored_scope=nncf.IgnoredScope(types=others, validate=False))
        for o in net.get_ordered_ops():
            x, y = tables.get(o.get_friendly_name(), (None, None))
            if x is not None and (tuple(x.shape) != tuple(y.shape) or not np.array_equal(x.data, y.data)):
                o.output(0).replace(constant(np.array(y.data), y.get_element_type(), o.get_friendly_name()))
        net.inputs[0].get_node().set_partial_shape(ov.PartialShape([1, 1, LAYERS, TILE, TILE]))
        kept, convs = 0, {o.get_friendly_name(): o for o in b if "Convolution" in o.get_type_name()}
        for o in net.get_ordered_ops():
            if "Convolution" not in o.get_type_name() or not any(p in o.get_friendly_name() for p in FULL):
                continue
            before = o.input_value(0).get_node()
            if before.get_type_name() == "FakeQuantize":
                o.input(0).replace_source_output(before.input_value(0))
            w = convs[o.get_friendly_name()].input_value(1).get_node()
            while w.get_type_name() != "Constant":
                w = w.input_value(0).get_node()
            o.input(1).replace_source_output(constant(np.array(w.data, np.float32).reshape(tuple(o.input(1).get_shape())), np.float32, o.get_friendly_name() + "/weights"))
            kept += 1
        net.validate_nodes_and_infer_types()
        ov.save_model(net, args.out, compress_to_fp16=True)
    size = sum(Path(args.out).with_suffix(s).stat().st_size for s in (".xml", ".bin")) / 1e6
    print(f"wrote {args.out} and its .bin, {size:.0f} MB, {kept} of {len(convs)} convolutions in full numbers, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
