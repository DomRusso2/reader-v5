"""Does V5 see writing in a scroll? Writing stands in rows, so the ink maps fit to themselves again when they are moved down by one, two or three rows.
Stains, fibres and cracks don't do that. This needs no letters and no labels, only the maps and the height of the mesh.
One small sheet says little. All sheets of a folder together say it well: about 80 cm2 are enough where the writing is clear, weak writing needs more than 300."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

STRIP, STEP, SMOOTH = 8.0, 0.1, 2.5      # mm: width of a strip, one number of a strip, and slower changes than this are taken off
THIN = 5                                 # steps: a running median takes out thin lines, like the ones where two tiles meet
ROWS = np.arange(30, 81)                  # a row distance is looked for between 3 and 8 mm
LONGEST = 240                            # steps a strip is moved down, three times the largest row distance
LEAST = 0.02                             # rows less clear than this are never called certain, so much comes by chance even on whole scrolls
SAME = 0.06                              # mm: two sheets closer than this show the same papyrus, the next layer is 0.1 to 0.2 mm away


def voxel_mm(meta: dict, zarr: str) -> float:
    """Size of a voxel of the full scan: from meta.json, or from a name like 9.366um-1.2m-113keV-volume-20250821151531.zarr"""
    um = meta.get("voxelsize_um") or meta.get("voxel_um")
    if not um:
        found = re.findall(r"(\d+(?:\.\d+)?)um", f"{meta.get('volume_name', '')} {zarr}")
        um = found[0] if found else 9.366
    return float(um) / 1000


def only_new(zyx: np.ndarray, ok: np.ndarray, used: list[np.ndarray]) -> np.ndarray:
    """What earlier sheets have not shown yet, so that every piece of papyrus counts once. zyx in mm; used gets a point for every mm2."""
    rough = max(1, round(0.2 / max(_step(zyx, ok), 1e-6)))
    place, there = zyx[::rough, ::rough], ok[::rough, ::rough]
    seen, inner = np.zeros(there.shape, bool), ndi.binary_erosion(there)
    if used and inner.any():
        out = np.cross(np.gradient(place, axis=0)[inner], np.gradient(place, axis=1)[inner])
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        points, old = place[inner], np.concatenate(used)
        near, which = cKDTree(points).query(old, distance_upper_bound=0.15)
        old, which = old[np.isfinite(near)], which[np.isfinite(near)]
        hit = np.zeros(len(points), bool)
        hit[which[np.abs(((old - points[which]) * out[which]).sum(1)) < SAME]] = True      # straight through the sheet
        seen[inner] = hit
        seen = ndi.maximum_filter(seen, size=7)
    used.append(place[::5, ::5][(there & ~seen)[::5, ::5]])
    return ok & ~np.repeat(np.repeat(seen, rough, 0), rough, 1)[: ok.shape[0], : ok.shape[1]]


def _step(zyx: np.ndarray, ok: np.ndarray) -> float:
    """mm from one mesh point to the next."""
    d = np.linalg.norm(np.diff(zyx, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]]
    return float(np.median(d)) if d.size else 0.0


def _cut(ink, across, along, pixel: float) -> list[np.ndarray]:
    """Mean ink for every 0.1 mm of the way, in strips 8 mm wide. Empty where there is too little papyrus."""
    out, number = [], np.floor((across - across.min()) / STRIP).astype(int)
    for i in range(number.max() + 1):
        m = number == i
        if m.sum() * pixel**2 < 25:
            continue
        at = np.round(along[m] / STEP).astype(int)
        at -= at.min()
        n = np.bincount(at)
        full = n >= max(3, 0.3 * np.median(n[n > 0]))
        out.append(np.where(full, np.bincount(at, ink[m]) / np.maximum(n, 1), np.nan).astype(np.float32))
    return out


def strips(ink: np.ndarray, zyx: np.ndarray, ok: np.ndarray) -> tuple[list, list, float]:
    """Strips down the scroll and, as a check, along the rows, and the cm2 in them. ink: the map on the grid of the mesh; zyx in mm."""
    up = ink.shape[0] / ok.shape[0]
    every = max(1, round(0.05 / (_step(zyx, ok) / up)))
    ink = ink[::every, ::every].astype(np.float32)
    pixel = every * _step(zyx, ok) / up
    z = zyx[..., 0][tuple(ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True))]
    at = [np.clip(a, 0, n - 1) for a, n in zip(np.indices(ink.shape) * every / up, ok.shape)]
    height = ndi.map_coordinates(z, at, order=1)
    inside = ndi.map_coordinates(ok.astype(np.float32), at, order=1) > 0.999
    if inside.sum() * pixel**2 < 25:
        return [], [], 0.0
    down = np.median(np.diff(height, axis=0)[inside[1:] & inside[:-1]])
    right = np.median(np.diff(height, axis=1)[inside[:, 1:] & inside[:, :-1]])
    a = np.arctan2(right, down)                                  # sheets can lie askew
    y, x = np.nonzero(inside)
    along = (x * np.cos(a) - y * np.sin(a)) * pixel
    return _cut(ink[inside], along, height[inside], pixel), _cut(ink[inside], height[inside], along, pixel), float(inside.sum() * pixel**2 / 100)


def _even(strip: np.ndarray):
    """Slow changes and thin lines off, all strips equally strong. None for a strip without any mark."""
    full = np.isfinite(strip)
    v = np.where(full, strip, 0).astype(np.float64)
    slow = ndi.gaussian_filter1d(v, SMOOTH / STEP) / np.maximum(ndi.gaussian_filter1d(full.astype(float), SMOOTH / STEP), 1e-3)
    v = np.where(full, ndi.median_filter(np.where(full, v - slow, 0), THIN), 0)
    if full.sum() < 60 or v[full].std() <= 1e-6 * np.abs(strip[full]).max():
        return None
    return np.clip(v / v[full].std(), -2.5, 2.5) * full, full


def _clear(curve: np.ndarray) -> np.ndarray:
    """For every row distance: how much better do the strips fit after one, two and three rows than half way between them? 1 is perfect, 0 is no rows."""
    at = lambda k: curve[..., np.round(k * ROWS).astype(int)]
    return (at(1) + at(2) + at(3)) / 3 - (at(1.5) + at(2.5)) / 2


def measure(cut: list[np.ndarray], groups: list) -> tuple[float, float, float, bool] | None:
    """Row distance in mm, how clear the rows are, the error from leaving out one group after the other, and whether it is a real peak and not the end of the range."""
    total = {}
    for strip, group in zip(cut, groups):
        even = _even(strip)
        if even is None:
            continue
        v, full = even
        p, n = total.setdefault(group, (np.zeros(LONGEST + 1), np.zeros(LONGEST + 1)))
        for d in range(min(LONGEST + 1, len(v) - 1)):
            p[d] += v[: len(v) - d] @ v[d:]
            n[d] += np.count_nonzero(full[: len(v) - d] & full[d:])
    if len(total) < 3:
        return None
    p, n = (np.array(a) for a in zip(*total.values()))
    curve = lambda p, n: np.where(n > 0.1 * n[..., :1], p / np.maximum(n, 1), np.nan)      # hardly any strip is longer than this shift: say nothing
    clear = _clear(curve(p.sum(0), n.sum(0)))
    if np.isnan(clear).all():
        return None
    k, best = len(p), int(np.nanargmax(clear))
    left_out = _clear(curve(p.sum(0) - p, n.sum(0) - n))
    error = np.sqrt((k - 1) / k * ((left_out - left_out.mean(0)) ** 2).sum(0))
    return float(ROWS[best] * STEP), float(clear[best]), float(np.nanmedian(error)), 0 < best < len(ROWS) - 1


def judge(down: list, groups: list, along: list = (), along_groups: list = ()) -> dict | None:
    """certain: at least four errors, a real peak, and twice as clear as the best that chance finds along the rows, where nothing can be."""
    if len(set(groups)) < 8:                                     # few sheets: every strip counts alone
        groups, along_groups = range(len(down)), range(len(along))
    found = measure(down, groups)
    if found is None:
        return None
    mm, clear, error, peak = found
    check = measure(along, along_groups) if len(along) else None
    chance = check[1] if check else 0.0
    certain = peak and clear >= max(4 * error, 2 * chance, LEAST)
    return {"mm": mm, "clear": clear, "error": error, "along": chance, "certain": certain, "strips": len(down)}


def save(file: Path, down: list, along: list, points: np.ndarray, cm2: float) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    flat = lambda a: np.concatenate(a) if a else np.zeros(0, np.float32)
    np.savez_compressed(file, down=flat(down), down_len=[len(s) for s in down], along=flat(along), along_len=[len(s) for s in along], points=points, cm2=cm2)


def load(file: Path) -> tuple[list, list, np.ndarray, float]:
    with np.load(file) as f:
        cut = lambda k: [s for s in np.split(f[k], np.cumsum(f[k + "_len"]).astype(int)[:-1]) if len(s)]
        return cut("down"), cut("along"), f["points"], float(f["cm2"])
