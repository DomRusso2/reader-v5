"""Tiled reading of a layer stack that is already in memory."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import cv2
import numpy as np
import torch

from .network import LAYERS, ReaderV5

TILE = 384
_UINT8_BINS_F64 = np.arange(256, dtype=np.float32).astype(np.float64)


def normalise(patch: np.ndarray) -> np.ndarray:
    """Clip to the 1st and 99th percentile, centre on the median, scale by the MAD. Empty voxels (0) stay 0 and do not count."""
    if patch.dtype == np.uint8 and patch.size > 0 and patch.ndim >= 2:
        counts = np.bincount(patch.reshape(-1)[::23], minlength=256)
        nz = int(counts[1:].sum())
        masked = nz >= 64
        if masked:
            q_counts = counts.copy()
            q_counts[0] = 0
            total = nz
        else:
            q_counts = counts
            total = int(counts.sum())
        if total > 0:
            cdf = np.cumsum(q_counts, dtype=np.int64)

            def _pct(p: float) -> float:
                idx = (total - 1) * (p / 100.0)
                i0 = int(np.floor(idx))
                i1 = min(i0 + 1, total - 1)
                t = idx - i0
                v0 = float(_UINT8_BINS_F64[int(np.searchsorted(cdf, i0 + 1, side="left"))])
                v1 = float(_UINT8_BINS_F64[int(np.searchsorted(cdf, i1 + 1, side="left"))])
                return v1 - (v1 - v0) * (1.0 - t) if t >= 0.5 else v0 + (v1 - v0) * t

            lo, hi = _pct(1.0), _pct(99.0)
            clipped = np.clip(_UINT8_BINS_F64, lo, hi)
            half = total // 2
            if total % 2 == 1:
                med = float(clipped[int(np.searchsorted(cdf, half + 1, side="left"))])
            else:
                m0 = float(clipped[int(np.searchsorted(cdf, half, side="left"))])
                m1 = float(clipped[int(np.searchsorted(cdf, half + 1, side="left"))])
                med = 0.5 * (m0 + m1)

            abs_dev = np.abs(clipped - med)
            order = np.argsort(abs_dev, kind="stable")
            dev_cdf = np.cumsum(q_counts[order], dtype=np.int64)
            if total % 2 == 1:
                mad = float(abs_dev[order[int(np.searchsorted(dev_cdf, half + 1, side="left"))]])
            else:
                d0 = float(abs_dev[order[int(np.searchsorted(dev_cdf, half, side="left"))]])
                d1 = float(abs_dev[order[int(np.searchsorted(dev_cdf, half + 1, side="left"))]])
                mad = 0.5 * (d0 + d1)

            scale = 1.4826 * mad
            if not (scale > 1e-6):
                mean = float((clipped * q_counts).sum() / total)
                diff = clipped - mean
                var = float((diff * diff * q_counts).sum() / total)
                scale = max(float(np.sqrt(var)), 1.0)

            lut = ((clipped - med) / scale).astype(np.float32)
            if masked:
                lut[0] = np.float32(0.0)
            return cv2.LUT(patch.reshape(-1, patch.shape[-1]), lut).reshape(patch.shape)

    a = patch.astype(np.float32)
    s = a.reshape(-1)[::23]
    filled = s[s > 0]
    masked = filled.size >= 64
    q = filled if masked else s
    lo, hi = np.percentile(q, [1, 99])
    q = np.clip(q, lo, hi)
    med = np.median(q)
    scale = 1.4826 * np.median(np.abs(q - med))
    scale = scale if scale > 1e-6 else max(float(q.std()), 1.0)
    out = (np.clip(a, lo, hi) - med) / scale
    if masked:
        out[a <= 0] = 0
    return out.astype(np.float32)


def centre_layers(stack: np.ndarray) -> np.ndarray:
    """The 21 layers around the surface (layer D // 2). Thinner stacks are filled up by repeating the outer layers."""
    d, half = stack.shape[0], LAYERS // 2
    i = np.arange(d // 2 - half, d // 2 + half + 1)
    return stack[i[0] : i[-1] + 1] if d >= LAYERS and i[0] >= 0 and i[-1] < d else stack[np.clip(i, 0, d - 1)]


def _starts(size: int, stride: int) -> list[int]:
    s = list(range(0, max(1, size - TILE + 1), stride))
    return s if s[-1] + TILE >= size else s + [size - TILE]


def _window() -> np.ndarray:
    g = np.exp(-0.5 * (np.linspace(-1, 1, TILE, dtype=np.float32) / 0.38) ** 2)
    edge = np.maximum(0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, 24, dtype=np.float32))), 1e-3)
    g[:24] *= edge
    g[-24:] *= edge[::-1]
    g = np.maximum(g, 1e-4)
    return g[:, None] * g[None]


def _amp(device: str):
    if not str(device).startswith("cuda"):
        return nullcontext()
    # GPUs before the RTX 30 series only emulate bfloat16, which is slow: they get float16
    new = torch.version.hip or torch.cuda.get_device_properties(torch.device(device)).major >= 8
    return torch.amp.autocast("cuda", dtype=torch.bfloat16 if new else torch.float16)


@torch.inference_mode()
def _read_once(model: ReaderV5, stack: np.ndarray, overlap: float, batch_size: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    _, h, w = stack.shape
    pad = ((0, 0), (0, max(0, TILE - h)), (0, max(0, TILE - w)))
    s = np.pad(stack, pad, mode="reflect") if pad[1][1] or pad[2][1] else stack
    stride = max(32, int(round(TILE * (1 - overlap))))
    tiles = [(y, x) for y in _starts(s.shape[1], stride) for x in _starts(s.shape[2], stride) if s[:, y : y + TILE, x : x + TILE].any()]
    ink, dz, weight = (np.zeros(s.shape[1:], np.float32) for _ in range(3))
    win = _window()
    batches = [tiles[i : i + batch_size] for i in range(0, len(tiles), batch_size)]
    prepare = lambda b: np.stack([normalise(s[:, y : y + TILE, x : x + TILE]) for y, x in b])[:, None]
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(prepare, b) for b in batches[:4]]
        for k, b in enumerate(batches):
            x_in = torch.from_numpy(waiting.pop(0).result()).to(device)
            if k + 4 < len(batches):
                waiting.append(pool.submit(prepare, batches[k + 4]))
            with _amp(device):
                logit, off = model(x_in)
            p, o = torch.sigmoid(logit.float())[:, 0].cpu().numpy(), off.float()[:, 0].cpu().numpy()
            for j, (y, x) in enumerate(b):
                at = np.s_[y : y + TILE, x : x + TILE]
                ink[at] += p[j] * win
                dz[at] += o[j] * win
                weight[at] += win
    weight = np.maximum(weight, 1e-6)
    return (ink / weight)[:h, :w], (dz / weight)[:h, :w]


def read_slab(model: ReaderV5, stack: np.ndarray, *, reverse: bool = False, passes: int = 1, overlap: float = 0.5,
              batch_size: int = 6, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Read a (layers, H, W) stack. Returns the ink map (0 to 1) and the focus offset in layers.

    passes=4 or 8 also reads turned and mirrored copies and keeps the consensus.
    """
    s = centre_layers(stack[::-1] if reverse else stack)
    views = {1: [(0, False)], 4: [(0, False), (1, False), (0, True), (1, True)], 8: [(k, m) for m in (False, True) for k in range(4)]}[passes]
    inks, offs = [], []
    for k, mirror in views:
        v = np.ascontiguousarray(np.rot90(s[:, :, ::-1] if mirror else s, k, axes=(1, 2)))
        for out, m in zip((inks, offs), _read_once(model, v, overlap, batch_size, device)):
            m = np.rot90(m, -k)
            out.append(np.ascontiguousarray(m[:, ::-1] if mirror else m))
    if passes == 1:
        return inks[0], offs[0]
    trim = passes // 4
    return np.sort(np.stack(inks), 0)[trim:-trim].mean(0).astype(np.float32), np.median(np.stack(offs), 0).astype(np.float32)


@torch.inference_mode()
def find_direction(model: ReaderV5, stack: np.ndarray, *, samples: int = 12, device: str = "cuda") -> tuple[bool, float, float]:
    """Which way round to read the layers. Returns (reverse, score forward, score reverse) from a few tiles across the page."""
    s = centre_layers(stack)
    pad = ((0, 0), (0, max(0, TILE - s.shape[1])), (0, max(0, TILE - s.shape[2])))
    s = np.pad(s, pad, mode="reflect") if pad[1][1] or pad[2][1] else s
    n = max(1, int(np.sqrt(samples)))
    grid = [(y, x) for y in np.linspace(0, s.shape[1] - TILE, n).astype(int) for x in np.linspace(0, s.shape[2] - TILE, n).astype(int)]
    tiles = [t for t in (s[:, y : y + TILE, x : x + TILE] for y, x in grid) if (t[LAYERS // 2] > 0).mean() >= 0.25]
    if not tiles:
        return False, 0.5, 0.5
    score = []
    for flip in (1, -1):
        x = torch.from_numpy(np.stack([normalise(t[::flip]) for t in tiles])[:, None]).to(device)
        with _amp(device):
            score.append(float(torch.sigmoid(model.side(x)).mean()))
    return score[1] > score[0], score[0], score[1]
