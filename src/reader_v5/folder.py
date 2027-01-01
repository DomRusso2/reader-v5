"""read-folder: read many traced sheets one after the other, for example over night on a laptop, and look through them on one page."""
from __future__ import annotations

import argparse
import csv
import html
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import cli, rows

COLUMNS = ["sheet", "cm2", "layer_order", "map", "strokes", "seconds"]


def outward(folder: Path, umbilicus: str) -> float:
    """Share of the sheet whose normals point away from the centre line of the scroll.
    The writing faces the centre line: with the normals outward the sheet is read in reverse, with the normals inward forward."""
    points = json.loads(Path(umbilicus).read_text())["control_points"]
    line = np.array(sorted((p["z"], p["y"], p["x"]) for p in points), np.float64)
    zyx, ok, _ = cli.load_mesh(folder)
    p, n = zyx[ok].astype(np.float64), cli.mesh_normals(zyx, ok)[ok]
    centre = np.stack([np.interp(p[:, 0], line[:, 0], line[:, k]) for k in (1, 2)], -1)
    return float((((p[:, 1:] - centre) * n[:, 1:]).sum(-1) > 0).mean())


def strokes(ink: np.ndarray, papyrus: np.ndarray, window: int = 1400) -> float:
    """How clear the best 12 mm of the sheet look, 0 to 1: many sure pixels, few unsure ones around them. Only for sorting, no proof of letters."""
    ink, papyrus = (cv2.resize(a, (max(1, a.shape[1] // 4), max(1, a.shape[0] // 4)), interpolation=cv2.INTER_AREA) for a in (ink, papyrus))
    size = (min(window // 4, ink.shape[1]), min(window // 4, ink.shape[0]))
    share = lambda m: cv2.blur(m.astype(np.float32), size, borderType=cv2.BORDER_CONSTANT)
    filled = share(papyrus > 0)
    sure, maybe = share(ink > 178), share(ink > 102)
    score = sure / np.maximum(maybe, 1e-6) * np.minimum(sure / np.maximum(filled, 1e-6) / 0.03, 1)
    return float(np.where(filled >= 0.8 * min(0.55, filled.max()), score, 0).max())


def _preview(src: Path, dst: Path, side: int = 1100) -> None:
    a = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    f = min(1.0, side / max(a.shape))
    dst.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(dst), cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _to_look_at(picture: Path) -> Path:
    """The upright copy, where the sheet was turned for the reading."""
    turned = picture.with_name(f"{picture.stem}_upright{picture.suffix}")
    return turned if turned.exists() else picture


def measure_rows(out: Path, folder: Path, meta: dict, zarr: str, name: str, ink: np.ndarray) -> None:
    """Keeps what is needed to find rows of writing over all sheets, in out/rows. Papyrus that an earlier sheet has shown is left out."""
    zyx, ok, _ = cli.load_mesh(folder)
    zyx = np.where(ok[..., None], zyx, 0) * rows.voxel_mm(meta, zarr)
    used = [rows.load(f)[2] for f in sorted((out / "rows").glob("*.npz")) if f.stem != name]
    new = rows.only_new(zyx, ok, used)
    down, along, cm2 = rows.strips(ink, zyx, new)
    rows.save(out / "rows" / f"{name}.npz", down, along, used[-1], cm2)


def all_rows(out: Path) -> tuple[str, dict[str, dict]]:
    """One sentence about all sheets together, and the numbers of every sheet with at least 4 strips."""
    down, down_of, along, along_of, cm2, single = [], [], [], [], 0.0, {}
    for f in sorted((out / "rows").glob("*.npz")):
        d, a, _, area = rows.load(f)
        down, down_of, along, along_of, cm2 = down + d, down_of + [f.stem] * len(d), along + a, along_of + [f.stem] * len(a), cm2 + area
        if len(d) >= 4 and (one := rows.judge(d, [f.stem] * len(d))):
            single[f.stem] = one
    r = rows.judge(down, down_of, along, along_of) if cm2 >= 20 else None
    if r is None:
        return f"Rows of writing: not enough papyrus yet to say anything ({cm2:.0f} cm2).", single
    numbers = f"how clear: {r['clear']:.3f} +- {r['error']:.3f}, along the rows {r['along']:.3f}"
    if r["certain"]:
        return (f"Rows of writing: yes. The marks on {cm2:.0f} cm2 come back every {r['mm']:.1f} mm by height ({numbers}). The scan itself is not "
                "checked: if the papyrus shows the same pattern, it isn't writing."), single
    return (f"Rows of writing: not certain on these {cm2:.0f} cm2 (best at {r['mm']:.1f} mm, {numbers}). Clear writing needs about 80 cm2 for a "
            "sure answer, weak writing more than 300. So it can still be there."), single


def overview(out: Path) -> None:
    """index.html: every map beside its papyrus, the clearest first. Open it at any time, also while the reading goes on."""
    rows = sorted(_table(out), key=lambda r: -float(r["strokes"]))
    together, single = all_rows(out)
    clear = sorted((s for s in single if single[s]["clear"] >= 3 * single[s]["error"]), key=lambda s: -single[s]["clear"] / max(single[s]["error"], 1e-6))[:10]
    parts = ["<!doctype html><meta charset=utf-8><title>Reader V5</title><style>body{background:#111;color:#ddd;font:15px sans-serif;margin:2em}"
             "div{display:flex;gap:1em;margin-bottom:3em}img{max-width:48vw;max-height:90vh}a{color:#ddd}</style>",
             f"<h1>{len(rows)} maps, {sum({r['sheet']: float(r['cm2']) for r in rows}.values()):.0f} cm&sup2;</h1>",
             f"<p>{together}</p>", *([f"<p>Sheets with the clearest rows: {', '.join(html.escape(s) for s in clear)}</p>"] if clear else []),
             "<p>Sorted by how clear the strokes look. That is no proof of letters. A click opens the full map.</p>"]
    for r in rows:
        name = html.escape(Path(r["map"]).stem)
        parts.append(f"<h2>{name}</h2><p>{float(r['cm2']):.1f} cm&sup2;, layer order {r['layer_order']}, strokes {float(r['strokes']):.2f}{_rows_of(single.get(r['sheet']))}</p><div><a href='{html.escape(_to_look_at(out / r['map']).name)}'>"
                     f"<img loading=lazy src='preview/{name}.jpg'></a><img loading=lazy src='preview/{html.escape(r['sheet'])}_papyrus.jpg'></div>")
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")


def _rows_of(one: dict | None) -> str:
    return f", rows every {one['mm']:.1f} mm ({one['clear']:.2f} +- {one['error']:.2f})" if one else ""


def _table(out: Path) -> list[dict]:
    if not (out / "table.csv").exists():
        return []
    with open(out / "table.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scan_of(meta: dict, zarr: str) -> str:
    """--zarr is one scan for all sheets, or the folder with the scans of the scroll: then every sheet names its own in meta.json."""
    if zarr.rstrip("/").endswith(".zarr"):
        return zarr
    if not meta.get("volume_name"):
        raise SystemExit("meta.json names no volume_name: give the scan itself with --zarr")
    return f"{zarr.rstrip('/')}/{meta['volume_name']}"


def read_folder(args) -> None:
    """The largest sheet first. What is in table.csv is done, so the run can be stopped and started again at any time."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root, sheets = Path(args.folder), []
    folders = [x.parent for x in root.rglob("x.tif")]
    same = len({f.name for f in folders}) < len(folders)      # two sheets with one name: take the whole path
    for f in folders:
        meta = json.loads((f / "meta.json").read_text()) if (f / "meta.json").exists() else {}
        sheets.append((float(meta.get("area_cm2") or 0), "_".join(f.relative_to(root).parts) if same else f.name, f, meta))
    sheets = sorted((s for s in sheets if s[0] >= args.least), key=lambda s: (-s[0], s[1]))
    done = {r["sheet"] for r in _table(out)}
    todo = [s for s in sheets if s[1] not in done]
    print(f"{len(sheets)} sheets, {sum(s[0] for s in sheets):.0f} cm2; {len(sheets) - len(todo)} are done already")
    began, area_read = time.time(), 0.0
    for k, (area, name, folder, meta) in enumerate(todo, 1):
        t = time.time()
        print(f"\n{k} of {len(todo)}: {name}, {area:.1f} cm2")
        try:
            order = args.direction
            if args.umbilicus and order == "auto":
                away = outward(folder, args.umbilicus)
                order = "reverse" if away > 0.8 else "forward" if away < 0.2 else "auto"
                print(f"layer order from the centre line: {order if order != 'auto' else 'unclear, V5 decides'} ({away:.0%} of the normals point outward)")
            one = {"tifxyz": str(folder), "zarr": scan_of(meta, args.zarr), "out": str(out / f"{name}.png"), "direction": order, "refine_tifxyz": None, "save_papyrus": True}
            read = cli.read_tifxyz(argparse.Namespace(**{**vars(args), **one}))
        except (Exception, SystemExit) as e:
            print(f"left out: {str(e)[:300] or type(e).__name__}")
            continue
        papyrus = out / f"{name}_papyrus.png"
        grey = cv2.imread(str(papyrus), cv2.IMREAD_GRAYSCALE)
        _preview(_to_look_at(papyrus), out / "preview" / f"{name}_papyrus.jpg")
        maps = {o: out / f"{name}{o}.png" for o in ("", "_forward", "_reverse") if (out / f"{name}{o}.png").exists()}
        new, clearest = not (out / "table.csv").exists(), (-1.0, None)
        with open(out / "table.csv", "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLUMNS)
            if new:
                w.writeheader()
            for o, m in maps.items():
                _preview(_to_look_at(m), out / "preview" / f"{m.stem}.jpg")
                ink = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
                score = round(strokes(ink, grey), 3)
                clearest = max(clearest, (score, m.name))
                w.writerow({"sheet": name, "cm2": round(area, 2), "layer_order": o[1:] or read[0], "map": m.name, "strokes": score, "seconds": round(time.time() - t)})
        measure_rows(out, folder, meta, args.zarr, name, cv2.imread(str(out / clearest[1]), cv2.IMREAD_GRAYSCALE))
        overview(out)
        area_read += area
        left = sum(s[0] for s in todo[k:])
        if area_read and left:
            print(f"about {(time.time() - began) / area_read * left / 3600:.1f} h left, look at {out / 'index.html'}")
    overview(out)
    print(f"\n{all_rows(out)[0]}\ndone: {out / 'index.html'}")
