"""Command line: read-sv for a rendered surface volume, read-tifxyz to read straight from a mesh and a scan."""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import tifffile
import torch
import zarr

from .infer import find_direction, read_slab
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
    try:
        import volcomp_zarr  # noqa: F401  (registers the volcomp codec when it is installed)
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


def load_box(arr, lo, hi) -> np.ndarray:
    """Part of the scan as uint8. Online scans: a dropped connection is tried again before giving up."""
    for wait in (1, 3, 10, 30, 0):
        try:
            return to_u8(np.asarray(arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]))
        except Exception:
            if not wait:
                raise
            time.sleep(wait)


def _coords(p, n, views, limit):
    """All sampling points of a tile, (3, views * LAYERS * points), clipped to the scan."""
    half = LAYERS // 2
    q = np.stack([p + (d - half) * v * n for v in views for d in range(LAYERS)])      # (V*L, N, 3)
    return np.clip(q.reshape(-1, 3).T, 0, limit[:, None] - 1)


def _touched(p, n, views, chunk, limit) -> set[tuple[int, int, int]]:
    """Every chunk the interpolation of a tile can read. Three depths are tried and widened by the distance to the depths in between."""
    half = LAYERS // 2
    view, step = max(views), 7
    q = np.stack([p + d * view * n for d in (-step, 0, step)]).reshape(-1, 3).T
    margin = step / 2 * view * np.abs(n).max(0)[:, None] + 1e-3
    top, grid = limit[:, None] - 1, -(-limit // chunk)
    lo = np.floor(np.clip(q - margin, 0, top)).astype(np.int64)
    hi = np.minimum(np.floor(np.clip(q + margin, 0, top)).astype(np.int64) + 1, top)
    a, b = lo // chunk[:, None], hi // chunk[:, None]
    key = lambda c: (c[0] * grid[1] + c[1]) * grid[2] + c[2]
    keys = [np.unique(key(a))]
    split = (a != b).any(0)
    if split.any():
        a, b = a[:, split], b[:, split]
        keys += [np.unique(key([(b if k >> i & 1 else a)[i] for i in range(3)])) for k in range(1, 8)]
    return {(int(k // (grid[1] * grid[2])), int(k // grid[2] % grid[1]), int(k % grid[2])) for k in np.unique(np.concatenate(keys))}


def sample_layers(arr, zyx: np.ndarray, nrm: np.ndarray, ok: np.ndarray, block: int = 64, views=(1.0,), *,
                  downloads: int = 32, workers: int | None = None, max_live: int = 1024) -> dict[float, np.ndarray]:
    """21 layers along the normals for every depth view, from one load of the scan.

    A sheet is thin and tilted, so the bounding box of a page block is mostly chunks the sheet never touches, and neighbouring
    blocks share chunks. The chunks a tile really needs are worked out first; each is fetched once, shared, and dropped after
    its last use.

    downloads: parallel requests. max_live: chunks kept in memory before new ones are requested (1024 of 128^3 uint8 = 2 GB).
    """
    views = tuple(views)
    h, w = ok.shape
    out = {v: np.zeros((LAYERS, h, w), np.uint8) for v in views}
    limit = np.array(arr.shape)
    inside = ((zyx[ok] >= 0) & (zyx[ok] < limit)).all(-1)
    if not inside.any():
        raise SystemExit("the mesh lies outside this scan: check that mesh, scan and --level belong together")
    if inside.mean() < 0.9:
        print(f"warning: {1 - inside.mean():.0%} of the mesh lies outside this scan")
    chunk = np.array(getattr(arr, "chunks", None) or (128, 128, 128))
    chunk = np.where(chunk > 512, 128, chunk)
    ys, xs = range(0, h, block), range(0, w, block)
    tiles = [(y, x) for x in xs for y in ys] if w > h else [(y, x) for y in ys for x in xs]     # short side first keeps few chunks alive
    workers = workers or min(16, 2 * (os.cpu_count() or 4))

    def points(at):
        m = ok[at]
        return (m, zyx[at][m].astype(np.float64), nrm[at][m]) if m.any() else None

    def plan(yx):
        at = np.s_[yx[0]:yx[0] + block, yx[1]:yx[1] + block]
        got = points(at)
        return (at, _touched(got[1], got[2], views, chunk, limit)) if got else None

    with ThreadPoolExecutor(workers) as pool:
        jobs = [j for j in pool.map(plan, tiles, chunksize=8) if j]
    left = Counter(c for _, need in jobs for c in need)
    live, lock = {}, threading.Lock()

    def load(c):
        lo = np.array(c) * chunk
        return load_box(arr, lo, np.minimum(lo + chunk, limit))

    def fill(at, need):
        m, p, n = points(at)
        q = _coords(p, n, views, limit)
        lo = np.floor(q.min(1)).astype(int)
        hi = np.minimum(np.floor(q.max(1)).astype(int) + 2, limit)
        box = np.zeros(hi - lo, np.float32)
        for c in need:
            a = np.array(c) * chunk
            data = live[c].result()
            s, e = np.maximum(a, lo), np.minimum(a + data.shape, hi)
            if (s < e).all():
                box[tuple(map(slice, s - lo, e - lo))] = data[tuple(map(slice, s - a, e - a))]
        r = ndi.map_coordinates(box, q - lo[:, None], order=1, mode="nearest")
        r = np.clip(np.round(r), 0, 255).astype(np.uint8).reshape(len(views), LAYERS, -1)
        for i, v in enumerate(views):
            for d in range(LAYERS):
                out[v][d][at][m] = r[i, d]
        with lock:
            for c in need:
                left[c] -= 1
                if not left[c]:
                    del live[c]

    with ThreadPoolExecutor(downloads) as net, ThreadPoolExecutor(workers) as pool:
        running = set()
        try:
            for at, need in jobs:
                while running and (len(live) >= max_live or len(running) >= 64 * workers):
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    [f.result() for f in done]
                with lock:
                    for c in need:
                        if c not in live:
                            live[c] = net.submit(load, c)
                running.add(pool.submit(fill, at, need))
            [f.result() for f in running]
        except BaseException:
            net.shutdown(wait=False, cancel_futures=True)
            pool.shutdown(wait=False, cancel_futures=True)
            raise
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


def read(args, stacks: dict[float, np.ndarray], ok: np.ndarray | None) -> dict[bool, np.ndarray]:
    """Read, save the map(s), and return the focus offsets for each direction that was read.
    stacks: one 21-layer stack per depth view; several views are averaged into one map."""
    t = time.time()
    model = load_reader(args.ckpt, args.device)
    shape = next(iter(stacks.values())).shape
    scaled = {v: rescale(s, args.voxel_um, args.scale) for v, s in stacks.items()}
    if args.direction == "auto":
        rev, f, r = find_direction(model, next(iter(scaled.values())), device=args.device)
        if abs(f - r) >= SURE:
            print(f"layer order: {'reverse' if rev else 'forward'} (forward {f:.2f}, reverse {r:.2f})")
            todo = [rev]
        else:
            print(f"layer order unclear (forward {f:.2f}, reverse {r:.2f}): saving both, keep the one that shows letters")
            todo = [False, True]
    else:
        todo = {"forward": [False], "reverse": [True], "both": [False, True]}[args.direction]
    offsets, ink_area, out = {}, {}, Path(args.out)
    for rev in todo:
        logit, dz = 0.0, 0.0
        for view, s in scaled.items():
            maps = read_slab(model, s, reverse=rev, passes=args.passes, overlap=args.overlap, batch_size=args.batch_size, device=args.device)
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


def read_tifxyz(args) -> None:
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
    big = upsample_mesh(zyx, nrm, ok, up)
    print(f"sampling {big[2].shape[0]} x {big[2].shape[1]} px from {args.zarr}")
    offsets = read(args, sample_layers(open_array(args.zarr, args.level), *big, views=tuple(dict.fromkeys(args.view))), big[2])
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
    b.add_argument("--level", type=int, default=0, choices=range(8), metavar="LEVEL", help="scan level to read; a 2.4 um scan needs 2 (9.6 um)")
    b.add_argument("--view", type=positive, nargs="+", default=[1.0], help="depth between two layers, in voxels; 0.5 to 0.75 keeps to one sheet where sheets are packed tightly, several values are averaged")
    b.add_argument("--refine-tifxyz", help="also save the mesh moved onto the sheet by the auto-focus")
    b.add_argument("--upsample", type=int, help="pixels per mesh step (default: from meta.json)")
    b.set_defaults(run=read_tifxyz)
    for p in (a, b):
        p.add_argument("--ckpt", required=True, help="reader-v5.pt")
        p.add_argument("--out", required=True, help="ink map to write (.tif, .png or .jpg)")
        p.add_argument("--direction", default="auto", choices=["auto", "forward", "reverse", "both"], help="layer order (default: auto)")
        p.add_argument("--voxel-um", type=positive, help="voxel size, only for scans that are neither 8.64 nor 9.36 um")
        p.add_argument("--scale", type=positive, default=1.0, help="read the page larger or smaller; 1.2 can separate soft letters better")
        p.add_argument("--passes", type=int, default=1, choices=[1, 4, 8], help="also read turned and mirrored copies")
        p.add_argument("--overlap", type=float, default=0.5)
        p.add_argument("--batch-size", type=int, default=6)
        p.add_argument("--device", help="cuda or cpu (default: the GPU when PyTorch sees one)")
        p.add_argument("--save-offset", action="store_true", help="also save the auto-focus offset map, in layers of the volume (read-sv) or voxels of the scan (read-tifxyz)")
    args = ap.parse_args(argv)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.device == "cpu":
            print("PyTorch sees no GPU, reading on the CPU. This is slow; see pytorch.org for the CUDA build.")
    args.run(args)


if __name__ == "__main__":
    main()
