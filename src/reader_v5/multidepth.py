"""Single-fetch multi-depth slab reuse for reading several normal shifts at once."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.ndimage as ndi

from .network import LAYERS


def validate_shifts(shifts: Sequence[int]) -> tuple[int, ...]:
    """Validate unique integer normal offsets and return them as a tuple."""
    if not shifts:
        raise ValueError("--shifts requires at least one integer offset")
    out: list[int] = []
    seen: set[int] = set()
    for raw in shifts:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"--shifts values must be integers, got {raw!r}")
        val = int(raw)
        if val in seen:
            raise ValueError(f"duplicate offset {val} in --shifts")
        seen.add(val)
        out.append(val)
    return tuple(out)


def slab_depth(shifts: Sequence[int]) -> int:
    """Layer count D = LAYERS + max(s) - min(s) needed to serve all shifts from one slab."""
    s = validate_shifts(shifts)
    return LAYERS + max(s) - min(s)


def sv_slab_bounds(n_layers: int, shifts: Sequence[int]) -> tuple[int, int]:
    """Slice bounds [start, stop) inside a surface volume whose surface lies at n_layers // 2."""
    s = validate_shifts(shifts)
    center = n_layers // 2
    half = LAYERS // 2
    start = center + min(s) - half
    stop = center + max(s) + half + 1
    if start < 0 or stop > n_layers:
        raise ValueError(
            f"surface volume has {n_layers} layers (centre {center}), "
            f"but --shifts {list(s)} needs layers [{start}, {stop}) (span {stop - start})"
        )
    return start, stop


def slice_slab(slab: np.ndarray, shifts: Sequence[int]) -> dict[int, np.ndarray]:
    """Slice a D-layer slab into zero-copy (LAYERS, H, W) views, one per shift."""
    s = validate_shifts(shifts)
    min_s = min(s)
    need = LAYERS + max(s) - min_s
    if slab.ndim != 3 or slab.shape[0] != need:
        raise ValueError(f"expected a ({need}, H, W) slab for shifts {list(s)}, got {tuple(slab.shape)}")
    return {shift: slab[shift - min_s : shift - min_s + LAYERS] for shift in s}


def shift_out_path(out: Path, shift: int, count: int) -> Path:
    """Output path for one shift; leaves --out unchanged when only one shift is requested."""
    if count == 1:
        return out
    return out.with_name(f"{out.stem}_shift_{shift}{out.suffix}")


def sample_shifts(
    arr,
    zyx: np.ndarray,
    nrm: np.ndarray,
    ok: np.ndarray,
    shifts: Sequence[int],
    *,
    block: int = 256,
    views: Sequence[float] = (1.0,),
) -> dict[int, dict[float, np.ndarray]]:
    """Sample 21-layer stacks for every (shift, view) from a single CT box fetch per mesh block.

    For view=1.0, samples one D-layer slab (D = LAYERS + max_s - min_s, e.g. 37 layers for
    -8..+8) and slices slab[s - min_s : s - min_s + LAYERS] per shift. Commensurate non-unit
    views reuse a shared slab when no larger than separate per-shift stacks; other views are
    sampled directly from the same loaded CT box.
    """
    from .cli import load_box

    s = validate_shifts(shifts)
    views = tuple(dict.fromkeys(views))
    min_s, max_s = min(s), max(s)
    h, w = ok.shape
    half = LAYERS // 2
    max_v = max(1.0, *views)
    lo_off = min_s - half * max_v
    hi_off = max_s + half * max_v
    limit = np.array(arr.shape)
    inside = ((zyx[ok] >= 0) & (zyx[ok] < limit)).all(-1)
    if not inside.any():
        raise SystemExit("the mesh lies outside this scan: check that mesh, scan and --level belong together")
    if inside.mean() < 0.9:
        print(f"warning: {1 - inside.mean():.0%} of the mesh lies outside this scan")

    slabs: dict[float, np.ndarray] = {}
    step_idx: dict[float, dict[int, int]] = {}
    direct: dict[float, dict[int, np.ndarray]] = {}
    for v in views:
        if v == 1.0:
            slabs[v] = np.zeros((LAYERS + max_s - min_s, h, w), np.uint8)
            step_idx[v] = {shift: shift - min_s for shift in s}
        else:
            idxs = {shift: (shift - min_s) / v for shift in s}
            d_v = LAYERS + int(round((max_s - min_s) / v))
            if all(abs(idx - round(idx)) < 1e-9 for idx in idxs.values()) and d_v <= LAYERS * len(s):
                slabs[v] = np.zeros((d_v, h, w), np.uint8)
                step_idx[v] = {shift: int(round(idx)) for shift, idx in idxs.items()}
            else:
                direct[v] = {shift: np.zeros((LAYERS, h, w), np.uint8) for shift in s}

    def one(at):
        m = ok[at]
        if not m.any():
            return
        p, n = zyx[at][m].astype(np.float64), nrm[at][m]
        a = p + lo_off * n
        b = p + hi_off * n
        lo = np.clip(np.floor(np.minimum(a, b).min(0)).astype(int) - 2, 0, limit - 1)
        hi = np.clip(np.ceil(np.maximum(a, b).max(0)).astype(int) + 3, lo + 1, limit)
        ct = load_box(arr, lo, hi).astype(np.float32)
        top = np.array(ct.shape)[:, None] - 1
        for v, slab in slabs.items():
            for k in range(slab.shape[0]):
                off = min_s + (k - half) * v
                q = np.clip((p - lo + off * n).T, 0, top)
                layer = np.zeros(m.shape, np.uint8)
                layer[m] = np.clip(np.round(ndi.map_coordinates(ct, q, order=1, mode="nearest")), 0, 255)
                slab[k][at] = layer
        for v, per_shift in direct.items():
            for shift, stack in per_shift.items():
                for d in range(LAYERS):
                    q = np.clip((p - lo + (shift + (d - half) * v) * n).T, 0, top)
                    layer = np.zeros(m.shape, np.uint8)
                    layer[m] = np.clip(np.round(ndi.map_coordinates(ct, q, order=1, mode="nearest")), 0, 255)
                    stack[d][at] = layer

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, [np.s_[y : y + block, x : x + block] for y in range(0, h, block) for x in range(0, w, block)]))

    out: dict[int, dict[float, np.ndarray]] = {shift: {} for shift in s}
    for v in views:
        if v in slabs:
            slab = slabs[v]
            for shift in s:
                i0 = step_idx[v][shift]
                out[shift][v] = slab[i0 : i0 + LAYERS]
        else:
            for shift in s:
                out[shift][v] = direct[v][shift]
    return out


def read_sv_shifts(args, arr) -> dict[int, dict[bool, np.ndarray]]:
    """Slice one shared slab out of a surface volume and run cli.read for each requested shift."""
    from . import cli

    try:
        shifts = validate_shifts(args.shifts)
        start, stop = sv_slab_bounds(arr.shape[0], shifts)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    per_shift = slice_slab(cli.to_u8(np.asarray(arr[start:stop])), shifts)
    out = Path(args.out)
    results = {}
    for shift in shifts:
        shift_args = copy.copy(args)
        shift_args.out = str(shift_out_path(out, shift, len(shifts)))
        results[shift] = cli.read(shift_args, {1.0: per_shift[shift]}, None)
    return results


def read_tifxyz_shifts(args, zyx: np.ndarray, nrm: np.ndarray, ok: np.ndarray) -> dict[int, dict[bool, np.ndarray]]:
    """Sample one shared slab per mesh block and run cli.read for each requested shift."""
    from . import cli

    if args.refine_tifxyz:
        raise SystemExit("--refine-tifxyz cannot be combined with --shifts; refine from a single-shift mesh instead")
    try:
        shifts = validate_shifts(args.shifts)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    arr = cli.open_array(args.zarr, args.level)
    per_shift = sample_shifts(arr, zyx, nrm, ok, shifts, views=tuple(dict.fromkeys(args.view)))
    out = Path(args.out)
    results = {}
    for shift in shifts:
        shift_args = copy.copy(args)
        shift_args.out = str(shift_out_path(out, shift, len(shifts)))
        results[shift] = cli.read(shift_args, per_shift[shift], ok)
    return results
