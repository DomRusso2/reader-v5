"""Reader V5 without an NVIDIA card: the same network as an ONNX file, run by OpenVINO or by ONNX Runtime with DirectML.

OpenVINO runs on processors (Intel and AMD) and on Intel graphics, DirectML on every graphics card under Windows (AMD, Intel, NVIDIA).
The file is made once from reader-v5.pt and kept beside it.

Four steps of the network are written differently, because no ONNX runtime has them on the graphics card. The numbers stay the same:
  - the auto-focus moves layers only up and down, so the 3D grid_sample is a mix of two neighbouring layers per pixel
  - the bicubic stretch of the offset map (24 x 24 to 384 x 384) is a matrix from the left and one from the right
  - the uneven average over depth in front of the layer-order score is a matrix, too
  - the size of a tile is fixed, so nothing depends on the shape of the input
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .infer import TILE
from .network import LAYERS, AutoFocus, ReaderV5, load_reader

HALF = LAYERS // 2


def _stretch_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """The bicubic stretch of PyTorch along one side, as a matrix (n_out, n_in)."""
    unit = torch.eye(n_in).view(n_in, 1, n_in, 1).expand(n_in, 1, n_in, n_in).contiguous()
    return F.interpolate(unit, size=(n_out, n_out), mode="bicubic", align_corners=False)[:, 0, :, 0].T.contiguous()


def _pool_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """AdaptiveAvgPool along one side, as a matrix (n_out, n_in)."""
    m = torch.zeros(n_out, n_in)
    for i in range(n_out):
        a, b = i * n_in // n_out, -(-(i + 1) * n_in // n_out)
        m[i, a:b] = 1 / (b - a)
    return m


class _Focus(nn.Module):
    """AutoFocus.forward in steps that every runtime knows."""

    def __init__(self, focus: AutoFocus, tile: int = TILE):
        super().__init__()
        self.focus = focus
        self.register_buffer("stretch", _stretch_matrix(tile // 16, tile))
        self.register_buffer("pool", _pool_matrix((LAYERS + 1) // 2, 5))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o, r = self.focus, self.focus.reach
        f = o.stem(x)
        b, _, d, h, w = f.shape
        z = (o.z_in / HALF).view(1, 1, d, 1, 1)
        f = o.pos_proj(torch.cat([f, torch.cat([z, z * z], 1).expand(b, 2, d, h, w)], 1))
        f = o.act(f + o.block1(f))
        f = o.act(f + o.block2(f))
        near = f[:, :, HALF - r : HALF + r + 1]
        zr = o.z_in[HALF - r : HALF + r + 1].view(1, -1, 1, 1)
        sigma = torch.exp(o.log_prior_sigma).clamp(1.5, 14.0)
        p = F.softmax(o.depth_logits(near).squeeze(1) - 0.5 * (zr / sigma) ** 2, dim=1)
        soft = (p * zr).sum(1, keepdim=True)
        low = soft + 2.5 * torch.tanh(o.dz_refine(torch.cat([(near * p.unsqueeze(1)).sum(2), soft], 1)))
        low = o.max_shift * torch.tanh(low / o.max_shift)
        dz = (self.stretch @ low @ self.stretch.t()).clamp(-o.max_shift, o.max_shift)
        side = o.pol_head[:3](f).mean((3, 4)) @ self.pool.t()
        side = o.pol_head[5](side.flatten(1)).squeeze(-1)
        at = (o.z_out.view(1, -1, 1, 1) + dz + HALF).clamp(0, LAYERS - 1)          # the layer to read, between two layers
        low_layer = at.floor().clamp(0, LAYERS - 2)
        t, i, layers = at - low_layer, low_layer.long(), x.squeeze(1)
        y = torch.gather(layers, 1, i) * (1 - t) + torch.gather(layers, 1, i + 1) * t
        return y.unsqueeze(1), dz, side


class PortableV5(nn.Module):
    """ReaderV5 for one tile of fixed size. Returns ink logits, focus offset and layer-order logit in one go."""

    def __init__(self, model: ReaderV5, tile: int = TILE):
        super().__init__()
        self.model = model
        self.focus_volumetric, self.focus_planar = _Focus(model.focus_volumetric, tile), _Focus(model.focus_planar, tile)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        focused, dz_v, side_v = self.focus_volumetric(x)
        v = m.w_plain * m.volumetric(x[:, :, 2:18]) + (1 - m.w_plain) * m.volumetric(focused)
        focused, dz_p, side_p = self.focus_planar(x)
        ink = m.w_volumetric * v + (1 - m.w_volumetric) * m.planar(focused)
        return ink, 0.5 * (dz_v + dz_p), 0.5 * (side_v + side_p)


def convert(ckpt: str | Path, out: str | Path, tile: int = TILE) -> Path:
    """Write the network as an ONNX file for one tile. The weights stay in 16 bit, like in reader-v5.pt."""
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        raise SystemExit("making the ONNX file needs one more package: pip install onnx") from None
    out = Path(out)
    model = load_reader(ckpt, "cpu")
    net = PortableV5(model, tile).eval().requires_grad_(False)
    x = torch.randn(1, 1, LAYERS, tile, tile, generator=torch.Generator().manual_seed(0))
    part = out.with_name(out.name + ".part")
    with torch.no_grad():
        torch.onnx.export(net, (x,), str(part), input_names=["layers"], output_names=["ink", "focus", "side"], opset_version=18, dynamo=False)
    del net, model
    file = onnx.load(str(part))
    weights, casts = [], []
    for w in file.graph.initializer:
        a = numpy_helper.to_array(w)
        if a.dtype == np.float32 and a.size > 64:
            weights.append(numpy_helper.from_array(a.astype(np.float16), w.name + "_16"))
            casts.append(helper.make_node("Cast", [w.name + "_16"], [w.name], to=TensorProto.FLOAT))
        else:
            weights.append(w)
    nodes = casts + list(file.graph.node)
    del file.graph.initializer[:], file.graph.node[:]
    file.graph.initializer.extend(weights)
    file.graph.node.extend(nodes)
    onnx.save(file, str(part))
    os.replace(part, out)
    return out


def devices() -> list[str]:
    """Everything --device can be on this computer. DirectML has no list of its cards, so the first four are tried by whoever asks."""
    found = ["cuda"] if torch.cuda.is_available() else []
    try:
        import openvino as ov
        found += [f"openvino:{d.lower()}" for d in ov.Core().available_devices if d.startswith(("GPU", "CPU"))]
    except ImportError:
        pass
    try:
        import onnxruntime as ort
        found += [f"dml:{k}" for k in range(4)] if "DmlExecutionProvider" in ort.get_available_providers() else []
    except ImportError:
        pass
    return found + ["cpu"]


class PortableReader:
    """Stands in for ReaderV5 in infer.py: called with a batch of tiles it returns ink logits and the focus offset."""

    def __init__(self, ckpt: str | Path, device: str):
        ckpt = Path(ckpt)
        onnx_file = ckpt if ckpt.suffix in (".onnx", ".xml") else ckpt.with_suffix(".onnx")      # .xml: OpenVINO's own format, the 8-bit version
        if not onnx_file.exists():
            print(f"making {onnx_file} from {ckpt.name}, only the first time")
            convert(ckpt, onnx_file)
        kind, _, which = device.partition(":")
        self.run = (_openvino if kind == "openvino" else _directml)(onnx_file, which)

    def _tiles(self, x: torch.Tensor) -> list[tuple[np.ndarray, ...]]:
        return [self.run(t[None]) for t in x.numpy()]

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = self._tiles(x)
        return tuple(torch.from_numpy(np.concatenate([t[k] for t in r]).astype(np.float32)) for k in (0, 1))

    def side(self, x: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(np.concatenate([t[2].reshape(-1) for t in self._tiles(x)]).astype(np.float32))


def _openvino(file: Path, which: str):
    try:
        import openvino as ov
    except ImportError:
        raise SystemExit("pip install openvino") from None
    core = ov.Core()
    name = which.upper() or ("GPU" if any(d.startswith("GPU") for d in core.available_devices) else "CPU")
    net = core.compile_model(core.read_model(file), name, {"PERFORMANCE_HINT": "LATENCY"})
    print(f"reading with OpenVINO on {core.get_property(name, 'FULL_DEVICE_NAME')}")

    def run(t: np.ndarray) -> tuple[np.ndarray, ...]:
        r = net({"layers": t})
        return tuple(np.array(r[k]) for k in ("ink", "focus", "side"))

    return run


def _directml(file: Path, which: str):
    try:
        import onnxruntime as ort
    except ImportError:
        raise SystemExit("pip install onnxruntime-directml") from None
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise SystemExit("this onnxruntime has no DirectML: pip uninstall onnxruntime, then pip install onnxruntime-directml")
    opt = ort.SessionOptions()
    opt.enable_mem_pattern = False                                      # DirectML asks for that
    try:                                                                # without a card of that number it would quietly take the processor
        net = ort.InferenceSession(str(file), opt, providers=[("DmlExecutionProvider", {"device_id": int(which or 0)}), "CPUExecutionProvider"], enable_fallback=0)
    except (ValueError, RuntimeError):
        net = None
    if net is None or net.get_providers()[0] != "DmlExecutionProvider":
        raise SystemExit(f"DirectML finds no graphics card {which or 0}")
    print(f"reading with DirectML on graphics card {which or 0}")
    return lambda t: tuple(net.run(["ink", "focus", "side"], {"layers": t}))
