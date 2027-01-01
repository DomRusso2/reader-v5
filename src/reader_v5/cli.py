"""Command line: read-sv for a rendered surface volume, read-tifxyz to read straight from a mesh and a scan, read-folder for many meshes."""
from __future__ import annotations

import argparse
import functools
import importlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import tifffile
import torch
import zarr

from .infer import TILE, find_direction, normalise, read_slab
from .network import LAYERS, load_reader

BASE_UM = 8.64
SURE = 0.12          # smallest gap between the two layer-order scores that counts as a decision


def to_u8(a: np.ndarray) -> np.ndarray:
    """uint8 stays as it is, uint16 keeps its high byte."""
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a >> 8).astype(np.uint8)
    raise SystemExit(f"the scan holds {a.dtype} values, V5 needs the grey values as uint8 or uint16")


def open_array(path: str, level: int = 0):
    for codec in ("volcomp_zarr", "vc_delta3d.zarr3"):      # packed scans: each registers its codec when it is installed
        try:
            importlib.import_module(codec)
        except ImportError:
            pass
    z = zarr.open(path, mode="r")
    if hasattr(z, "shape"):
        if level:
            raise SystemExit("--level needs the folder that holds all levels of the scan, not a single level")
        return z
    return z[str(level)]


def load_mesh(folder: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {}
    zyx = np.stack([tifffile.imread(folder / f"{k}.tif").astype(np.float32) for k in "zyx"], -1)
    ok = np.isfinite(zyx).all(-1) & (zyx >= 0).all(-1) & (zyx > 0).any(-1)      # empty vertices are negative or all zero
    if (folder / "mask.tif").exists():
        m = tifffile.imread(folder / "mask.tif")
        ok &= (m[..., 0] if m.ndim == 3 else m) > 0
    return zyx, ok, meta


def fill_empty(zyx: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Empty vertices take the nearest real one, so nothing next to an edge or a hole is mixed with an empty value."""
    if ok.all() or not ok.any():
        return zyx
    return zyx[tuple(ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True))]


def mesh_normals(zyx: np.ndarray, ok: np.ndarray) -> np.ndarray:
    zyx = fill_empty(zyx, ok)
    n = np.cross(np.gradient(zyx, axis=0), np.gradient(zyx, axis=1))
    size = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(size > 1e-6, n / np.maximum(size, 1e-6), 0)
    n[~ok] = 0
    return n.astype(np.float32)


def upsample_mesh(zyx, nrm, ok, up: int):
    if up == 1:
        return zyx, nrm, ok
    big = lambda a: np.stack([ndi.zoom(a[..., k], up, order=1) for k in range(3)], -1)
    n = big(fill_empty(nrm, ok))
    size = np.linalg.norm(n, axis=-1, keepdims=True)
    return big(fill_empty(zyx, ok)), np.where(size > 1e-6, n / np.maximum(size, 1e-6), 0), ndi.zoom(ok.astype(np.float32), up, order=1) > 0.999


def lean(zyx: np.ndarray, ok: np.ndarray) -> float:
    """How far the sheet lies askew: degrees between the columns of the mesh and z, the long axis of the scroll. The rows of writing run across that axis."""
    down, right = np.diff(zyx[..., 0], axis=0)[ok[1:] & ok[:-1]], np.diff(zyx[..., 0], axis=1)[ok[:, 1:] & ok[:, :-1]]
    return float(np.degrees(np.arctan2(np.median(right), np.median(down)))) if down.size and right.size else 0.0


def turn_mesh(zyx, nrm, ok, up: int, degrees: float):
    """Like upsample_mesh, with the grid turned by some degrees, so that the rows of writing lie level. Also gives the matrix that finds the pixels of upsample_mesh in the turned picture."""
    h, w = ok.shape
    a = np.radians(degrees)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])                # turned (row, column) -> (row, column) of the mesh
    at = np.argwhere(ok) @ turn                                                       # and back: the matrix is its own inverse when transposed
    first, size = at.min(0), np.ceil((at.max(0) - at.min(0)) * up).astype(int) + 1
    grid = lambda m, mode="nearest": ndi.affine_transform(m, turn / up, turn @ first, tuple(size), order=1, mode=mode)
    big = lambda m: np.stack([grid(m[..., k]) for k in range(3)], -1)
    n = big(fill_empty(nrm, ok))
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    old = np.array([(h - 1) / max(h * up - 1, 1), (w - 1) / max(w * up - 1, 1)])      # size of a pixel of upsample_mesh, in mesh points
    back = up * turn.T * old
    move = -first * up
    back = np.float64([[back[1, 1], back[1, 0], move[1]], [back[0, 1], back[0, 0], move[0]]])       # OpenCV counts x, y
    return (big(fill_empty(zyx, ok)), np.where(length > 1e-6, n / np.maximum(length, 1e-6), 0), grid(ok.astype(np.float32), "constant") > 0.999), back


def load_box(arr, lo, hi) -> np.ndarray:
    """Part of the scan as uint8. Online scans: a dropped connection is tried again before giving up."""
    for wait in (1, 3, 10, 30, 0):
        try:
            return to_u8(np.asarray(arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]))
        except Exception:
            if not wait:
                raise
            time.sleep(wait)


def sample_layers(arr, zyx: np.ndarray, nrm: np.ndarray, ok: np.ndarray, block: int = 256, views=(1.0,)) -> dict[float, np.ndarray]:
    """21 layers along the normals for every depth view (voxels between two layers), from one load of the scan. Works block by block, so only the part of the scan next to the sheet is loaded."""
    h, w = ok.shape
    half = LAYERS // 2
    reach = int(np.ceil(half * max(1.0, *views)))
    out = {v: np.zeros((LAYERS, h, w), np.uint8) for v in views}
    limit = np.array(arr.shape)
    inside = ((zyx[ok] >= 0) & (zyx[ok] < limit)).all(-1)
    if not inside.any():
        raise SystemExit("the mesh lies outside this scan: check that mesh, scan and --level belong together")
    if inside.mean() < 0.9:
        print(f"warning: {1 - inside.mean():.0%} of the mesh lies outside this scan")

    def one(at):
        m = ok[at]
        if not m.any():
            return
        p, n = zyx[at][m].astype(np.float64), nrm[at][m]
        lo = np.clip(np.floor(p.min(0)).astype(int) - reach - 2, 0, limit - 1)
        hi = np.clip(np.ceil(p.max(0)).astype(int) + reach + 3, lo + 1, limit)
        ct = load_box(arr, lo, hi).astype(np.float32)
        top = np.array(ct.shape)[:, None] - 1
        for v in views:
            for d in range(LAYERS):
                q = np.clip((p - lo + (d - half) * v * n).T, 0, top)
                layer = np.zeros(m.shape, np.uint8)
                layer[m] = np.clip(np.round(ndi.map_coordinates(ct, q, order=1, mode="nearest")), 0, 255)
                out[v][d][at] = layer

    with ThreadPoolExecutor(16) as pool:      # mostly waiting for downloads
        list(pool.map(one, [np.s_[y : y + block, x : x + block] for y in range(0, h, block) for x in range(0, w, block)]))
    return out


def rescale(stack: np.ndarray, voxel_um: float | None, scale: float) -> np.ndarray:
    f = scale * (voxel_um / BASE_UM if voxel_um else 1.0)
    if abs(f - 1) <= 0.02:
        return stack
    size = (max(32, round(stack.shape[2] * f)), max(32, round(stack.shape[1] * f)))
    return np.stack([cv2.resize(np.ascontiguousarray(l), size, interpolation=cv2.INTER_LINEAR) for l in stack])


def save_map(path: Path, m: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(m * 255), 0, 255).astype(np.uint8)
    if path.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(path, u8)
    elif not cv2.imwrite(str(path), u8):
        raise SystemExit(f"could not write {path}")


@functools.lru_cache(maxsize=1)      # read-folder asks for it once per sheet
def load(ckpt: str, device: str):
    """The network for this device, and where PyTorch has to put the tiles for it."""
    if device.split(":")[0] in ("openvino", "dml"):
        from .portable import PortableReader
        return PortableReader(ckpt, device), "cpu"
    return load_reader(ckpt, device), device


def read(args, stacks: dict[float, np.ndarray], ok: np.ndarray | None, back=None) -> dict[bool, np.ndarray]:
    """Read, save the map(s), and return the focus offsets for each direction that was read.
    stacks: one 21-layer stack per depth view; several views are averaged into one map.
    back: for a turned sheet, puts a picture back onto the grid of the mesh. The upright map is saved as well, it is the one to look at."""
    t = time.time()
    model, where = load(args.ckpt, args.device)
    shape = next(iter(stacks.values())).shape
    scaled = {v: rescale(s, args.voxel_um, args.scale) for v, s in stacks.items()}
    if args.direction == "auto":
        rev, f, r = find_direction(model, next(iter(scaled.values())), device=where)
        if abs(f - r) >= SURE:
            print(f"layer order: {'reverse' if rev else 'forward'} (forward {f:.2f}, reverse {r:.2f})")
            todo = [rev]
        else:
            print(f"layer order unclear (forward {f:.2f}, reverse {r:.2f}): saving both, keep the one that shows letters")
            todo = [False, True]
    else:
        todo = {"forward": [False], "reverse": [True], "both": [False, True]}[args.direction]
    offsets, ink_area, out = {}, {}, Path(args.out)
    if getattr(args, "save_papyrus", False):
        papyrus = next(iter(stacks.values()))[LAYERS // 2].astype(np.float32) / 255
        if back:
            save_map(out.with_name(f"{out.stem}_papyrus_upright{out.suffix}"), papyrus)
            papyrus = back(papyrus)
        save_map(out.with_name(f"{out.stem}_papyrus{out.suffix}"), papyrus)
    for rev in todo:
        logit, dz = 0.0, 0.0
        for view, s in scaled.items():
            maps = read_slab(model, s, reverse=rev, passes=args.passes, overlap=args.overlap, batch_size=args.batch_size, device=where)
            p, z = (cv2.resize(m, shape[:0:-1], interpolation=cv2.INTER_LINEAR) if m.shape != shape[1:] else m for m in maps)
            if len(scaled) == 1:
                ink, dz = p, z * view
            else:
                p = np.clip(p.astype(np.float32), 0.002, 0.998)
                logit, dz = logit + np.log(p / (1 - p)) / len(scaled), dz + z * view / len(scaled)
                ink = 1 / (1 + np.exp(-logit))
        if ok is not None:
            ink, dz = np.where(ok, ink, 0), np.where(ok, dz, 0)
        dst = out.with_name(f"{out.stem}_{'reverse' if rev else 'forward'}{out.suffix}") if len(todo) > 1 else out
        if back:
            save_map(dst.with_name(f"{dst.stem}_upright{dst.suffix}"), ink)
            ink, dz = back(ink), back(dz)
        save_map(dst, ink)
        if args.save_offset:
            tifffile.imwrite(dst.with_name(dst.stem + "_offset.tif"), dz.astype(np.float32))
        offsets[rev], ink_area[rev] = dz, float((ink > 0.5).mean())
        print(f"wrote {dst} ({time.time() - t:.0f} s)")
    return {rev: offsets[rev] for rev in sorted(offsets, key=ink_area.get, reverse=True)}      # the reading with more ink first


def read_sv(args) -> None:
    arr = open_array(args.sv)
    if len(arr.shape) != 3 or arr.shape[0] > min(arr.shape[1:]):
        raise SystemExit(f"expected a volume of (layers, height, width), got {tuple(arr.shape)}")
    read(args, {1.0: to_u8(np.asarray(arr[:]))}, None)


def read_tifxyz(args) -> list[str]:
    """Returns the layer order(s) that were read."""
    folder = Path(args.tifxyz)
    zyx, ok, meta = load_mesh(folder)
    f = 2 ** args.level                 # every level halves the scan, voxel centres included
    zyx[ok] = (zyx[ok] + 0.5) / f - 0.5
    nrm = mesh_normals(zyx, ok)
    up = args.upsample
    if up is None:
        given = meta.get("scale")
        if isinstance(given, (list, tuple)) and given and 0 < float(given[0]) <= 1:
            up = round(1 / float(given[0]) / f)
        else:
            step = np.linalg.norm(np.diff(zyx, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]]
            up = round(float(np.median(step))) if step.size else 20
        up = min(max(up, 1), 20)
    back, askew = None, lean(zyx, ok)
    if args.upright and abs((askew + 45) % 90 - 45) > 3:         # V5 knows sheets that are turned by 90 or 180 degrees
        big, matrix = turn_mesh(zyx, nrm, ok, up, askew)
        size = (ok.shape[1] * up, ok.shape[0] * up)
        back = lambda m: cv2.warpAffine(m.astype(np.float32), matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        print(f"the sheet lies askew by {askew:.0f} degrees, reading it upright")
    else:
        big = upsample_mesh(zyx, nrm, ok, up)
    print(f"sampling {big[2].shape[0]} x {big[2].shape[1]} px from {args.zarr}")
    stacks, shown = sample_layers(open_array(args.zarr, args.level), *big, views=tuple(dict.fromkeys(args.view))), big[2]
    del big                             # 24 bytes per pixel that the reading does not need
    offsets = read(args, stacks, shown, back) if back else read(args, stacks, shown)
    if args.refine_tifxyz:
        rev, dz = next(iter(offsets.items()))
        if len(offsets) > 1:
            print(f"moving the mesh with the {'reverse' if rev else 'forward'} reading, which shows more ink")
        w = ok.astype(np.float32)
        dz = cv2.resize(dz.astype(np.float32), ok.shape[::-1], interpolation=cv2.INTER_AREA)
        dz = ndi.gaussian_filter(dz * w, 1.2) / np.maximum(ndi.gaussian_filter(w, 1.2), 1e-6)
        new = zyx.copy()
        new[ok] += (-1 if rev else 1) * dz[ok][:, None] * nrm[ok]
        new[ok] = (new[ok] + 0.5) * f - 0.5
        dst = Path(args.refine_tifxyz)
        dst.mkdir(parents=True, exist_ok=True)
        for k, name in enumerate("zyx"):
            tifffile.imwrite(dst / f"{name}.tif", new[..., k].astype(np.float32))
        if (folder / "mask.tif").exists():
            tifffile.imwrite(dst / "mask.tif", tifffile.imread(folder / "mask.tif"))
        (dst / "meta.json").write_text(json.dumps({**meta, "refined_by": "reader-v5"}, indent=2))
        print(f"wrote {dst} (median shift {np.median(np.abs(dz[ok])) * f:.2f} voxels)")
    return ["reverse" if rev else "forward" for rev in offsets]


def time_devices(args) -> None:
    """Seconds per tile on everything this computer has, to pick --device."""
    from .portable import devices
    x = torch.from_numpy(normalise(np.random.default_rng(0).integers(1, 255, (LAYERS, TILE, TILE), np.uint8))[None, None])
    for name in devices():
        try:
            model, where = load(args.ckpt, name)
            took = []
            with torch.inference_mode():
                for _ in range(4):
                    t = time.time()
                    model(x.to(where))[0].float().cpu()
                    took.append(time.time() - t)
            print(f"--device {name}: {min(took):.2f} s per tile")
        except (Exception, SystemExit) as e:
            if isinstance(e, SystemExit) and name in ("dml:1", "dml:2", "dml:3"):
                continue                                                # no such card, they were only tried
            print(f"--device {name}: does not work ({str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__})")


def read_folder(args) -> None:
    from .folder import read_folder as run
    run(args)


def positive(text: str) -> float:
    if not 0 < float(text) < float("inf"):
        raise argparse.ArgumentTypeError("must be larger than 0")
    return float(text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="reader-v5", description="Reader V5: ink reader for 8 to 9.4 um scans of the Herculaneum scrolls")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("read-sv", help="read a rendered surface volume (OME-Zarr, layers along the surface normal)")
    a.add_argument("--sv", required=True)
    a.set_defaults(run=read_sv)
    b = sub.add_parser("read-tifxyz", help="read straight from a tifxyz mesh and a scan volume")
    b.add_argument("--tifxyz", required=True, help="folder with x.tif, y.tif, z.tif")
    b.add_argument("--zarr", required=True, help="scan volume, local path or URL")
    b.add_argument("--refine-tifxyz", help="also save the mesh moved onto the sheet by the auto-focus")
    b.set_defaults(run=read_tifxyz)
    c = sub.add_parser("devices", help="time one tile on everything this computer has, to choose --device")
    c.add_argument("--ckpt", required=True, help="reader-v5.pt")
    c.set_defaults(run=time_devices, device="all")
    e = sub.add_parser("read-folder", help="read many tifxyz meshes one after the other, with one page to look through the maps")
    e.add_argument("--folder", required=True, help="folder with the meshes, at any depth")
    e.add_argument("--zarr", required=True, help="scan volume, or the folder of volumes of the scroll when every mesh names its own in meta.json")
    e.add_argument("--umbilicus", help="centre line of the scroll (json of VC3D): it gives the layer order, V5 only decides where the sheet does not tell")
    e.add_argument("--least", type=float, default=0, metavar="CM2", help="leave out meshes smaller than this")
    e.set_defaults(run=read_folder)
    for p in (b, e):
        p.add_argument("--level", type=int, default=0, choices=range(8), metavar="LEVEL", help="scan level to read; a 2.4 um scan needs 2 (9.6 um)")
        p.add_argument("--view", type=positive, nargs="+", default=[1.0], help="depth between two layers, in voxels; 0.5 to 0.75 keeps to one sheet where sheets are packed tightly, several values are averaged")
        p.add_argument("--upsample", type=int, help="pixels per mesh step (default: from meta.json)")
        p.add_argument("--upright", action=argparse.BooleanOptionalAction, default=p is e, help="turn a sheet that lies askew while it is read, so that the rows of writing are level; the turned map is saved as well (default: only in read-folder)")
    for p in (a, b, e):
        p.add_argument("--ckpt", required=True, help="reader-v5.pt")
        p.add_argument("--out", required=True, help="folder for the maps" if p is e else "ink map to write (.tif, .png or .jpg)")
        p.add_argument("--direction", default="auto", choices=["auto", "forward", "reverse", "both"], help="layer order (default: auto)")
        p.add_argument("--voxel-um", type=positive, help="voxel size, only for scans that are neither 8.64 nor 9.36 um")
        p.add_argument("--scale", type=positive, default=1.0, help="read the page larger or smaller; 1.2 can separate soft letters better")
        p.add_argument("--passes", type=int, default=1, choices=[1, 4, 8], help="also read turned and mirrored copies")
        p.add_argument("--overlap", type=float, default=0.5)
        p.add_argument("--batch-size", type=int, default=6)
        p.add_argument("--device", help="cuda or cpu (default: the GPU when PyTorch sees one). Without an NVIDIA card: openvino (Intel graphics, else "
                       "the processor; also openvino:gpu, openvino:cpu) or dml (any graphics card under Windows; dml:1 is the second one)")
        p.add_argument("--save-offset", action="store_true", help="also save the auto-focus offset map, in layers of the volume (read-sv) or voxels of the scan (read-tifxyz)")
    args = ap.parse_args(argv)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.device == "cpu":
            print("PyTorch sees no GPU, reading on the CPU. This is slow; see pytorch.org for the CUDA build. Without an NVIDIA card "
                  "try --device openvino, or under Windows --device dml (see README).")
    args.run(args)


if __name__ == "__main__":
    main()
