"""Tiled reading of a layer stack that is already in memory."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch

from .network import LAYERS, ReaderV5

TILE = 384
BATCH = 3      # tiles read at once; 6 takes 1.7 times the card memory, and was 3% faster on one card and 3% slower on another


def _scaling(patch: np.ndarray) -> tuple:
    s = patch.reshape(-1)[::23].astype(np.float32)
    filled = s[s > 0]
    masked = filled.size >= 64
    q = filled if masked else s
    lo, hi = np.percentile(q, [1, 99])
    q = np.clip(q, lo, hi)
    med = np.median(q)
    scale = 1.4826 * np.median(np.abs(q - med))
    return lo, hi, med, scale if scale > 1e-6 else max(float(q.std()), 1.0), masked


def _rescale(a: np.ndarray, lo, hi, med, scale, masked) -> np.ndarray:
    out = (np.clip(a, lo, hi) - med) / scale
    if masked:
        out[a <= 0] = 0
    return out.astype(np.float32)


def normalise(patch: np.ndarray) -> np.ndarray:
    """Clip to the 1st and 99th percentile, centre on the median, scale by the MAD. Empty voxels (0) stay 0 and do not count."""
    return _rescale(patch.astype(np.float32), *_scaling(patch))


def _pack(tiles: list[np.ndarray], device: str) -> tuple:
    """Normalised tiles. For the GPU: the grey values as they are, and what each of the 256 values becomes in each tile."""
    if not str(device).startswith("cuda") or tiles[0].dtype != np.uint8:
        return (torch.from_numpy(np.stack([normalise(t) for t in tiles])[:, None]),)
    grey = torch.empty((len(tiles), 1, *tiles[0].shape), dtype=torch.uint8, pin_memory=True)      # filled by NumPy: Tensor.pin_memory() starts many threads
    np.stack(tiles, out=grey.numpy()[:, 0])
    tables = np.stack([_rescale(np.arange(256, dtype=np.float32), *_scaling(t)) for t in tiles])
    return grey, torch.from_numpy(tables)


def _unpack(packed: tuple, device: str) -> torch.Tensor:
    x, *tables = (p.to(device, non_blocking=True) for p in packed)
    if not tables:
        return x
    first = torch.arange(len(x), device=device, dtype=torch.int32).view(-1, 1, 1, 1, 1) * 256
    return tables[0].view(-1).index_select(0, (x.int() + first).view(-1)).view(x.shape)


def _filled(tile: np.ndarray) -> bool:
    return bool(tile[len(tile) // 2].any() or tile.any())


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
    cut = lambda y, x: s[:, y : y + TILE, x : x + TILE]
    tiles = [(y, x) for y in _starts(s.shape[1], stride) for x in _starts(s.shape[2], stride) if _filled(cut(y, x))]
    ink, dz, weight = (np.zeros(s.shape[1:], np.float32) for _ in range(3))
    win = _window()
    batches = [tiles[i : i + batch_size] for i in range(0, len(tiles), batch_size)]
    prepare = lambda b: _pack([cut(y, x) for y, x in b], device)

    def add(b, p, o, done):
        if done:
            done.synchronize()
        for (y, x), pj, oj in zip(b, p.numpy(), o.numpy()):
            at = np.s_[y : y + TILE, x : x + TILE]
            ink[at] += pj * win
            dz[at] += oj * win
            weight[at] += win

    running = []        # batches the GPU still works on while the previous one is added to the map
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(prepare, b) for b in batches[:4]]
        for k, b in enumerate(batches):
            x_in = _unpack(waiting.pop(0).result(), device)
            if k + 4 < len(batches):
                waiting.append(pool.submit(prepare, batches[k + 4]))
            with _amp(device):
                logit, off = model(x_in)
            p, o = (m[:, 0].to("cpu", non_blocking=True) for m in (torch.sigmoid(logit.float()), off.float()))
            running.append((b, p, o, torch.cuda.current_stream(x_in.device).record_event() if x_in.is_cuda else None))
            if len(running) > 1:
                add(*running.pop(0))
        for r in running:
            add(*r)
    weight = np.maximum(weight, 1e-6)
    return (ink / weight)[:h, :w], (dz / weight)[:h, :w]


def read_slab(model: ReaderV5, stack: np.ndarray, *, reverse: bool = False, passes: int = 1, overlap: float = 0.5,
              batch_size: int = BATCH, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Read a (layers, H, W) stack. Returns the ink map (0 to 1) and the focus offset in layers.

    passes=4 or 8 also reads turned and mirrored copies and keeps the consensus.
    """
    s = centre_layers(stack[::-1] if reverse else stack)
    views = {1: [(0, False)], 4: [(0, False), (1, False), (0, True), (1, True)], 8: [(k, m) for m in (False, True) for k in range(4)]}[passes]
    inks, offs = [], []
    for k, mirror in views:
        v = np.ascontiguousarray(np.rot90(s[:, :, ::-1] if mirror else s, k, axes=(1, 2))) if k or mirror else s      # reversed layers need no copy, 21 bytes a pixel
        for out, m in zip((inks, offs), _read_once(model, v, overlap, batch_size, device)):
            m = np.rot90(m, -k)
            out.append(np.ascontiguousarray(m[:, ::-1] if mirror else m))
    if passes == 1:
        return inks[0], offs[0]
    trim = passes // 4
    return np.sort(np.stack(inks), 0)[trim:-trim].mean(0).astype(np.float32), np.median(np.stack(offs), 0).astype(np.float32)


@torch.inference_mode()
def find_direction(model: ReaderV5, stack: np.ndarray, *, samples: int = 12, batch_size: int = BATCH, device: str = "cuda") -> tuple[bool, float, float]:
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
        side = []
        for i in range(0, len(tiles), batch_size):
            x = _unpack(_pack([t[::flip] for t in tiles[i : i + batch_size]], device), device)
            with _amp(device):
                side.append(torch.sigmoid(model.side(x)))
        score.append(float(torch.cat(side).mean()))
    return score[1] > score[0], score[0], score[1]
