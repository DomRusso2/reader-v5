"""read-folder without the network: which side of the sheet, what is done already, the page with the maps."""
import json

import cv2
import numpy as np
import pytest
import tifffile

from reader_v5 import cli, folder


def sheet(where, area=3.0, mirrored=False, **meta):
    """A quarter of a turn, 60 voxels around a centre line at x = 200, y = 150."""
    where.mkdir(parents=True)
    z, a = np.meshgrid(np.arange(20, 100, 4.0), np.linspace(0.2, 1.7, 30)[:: -1 if mirrored else 1], indexing="ij")
    for k, v in {"x": 200 + 60 * np.cos(a), "y": 150 + 60 * np.sin(a), "z": z}.items():
        tifffile.imwrite(where / f"{k}.tif", v.astype(np.float32))
    (where / "meta.json").write_text(json.dumps({"area_cm2": area, "scale": [0.25, 0.25], **meta}))
    return where


def test_the_centre_line_tells_the_side(tmp_path):
    line = tmp_path / "line.json"
    line.write_text(json.dumps({"control_points": [{"x": 200, "y": 150, "z": 110}, {"x": 200, "y": 150, "z": 10}]}))
    one, other = (folder.outward(sheet(tmp_path / n, mirrored=m), str(line)) for n, m in (("a", False), ("b", True)))
    assert sorted((one, other)) == [0, 1]
    zyx, ok, _ = cli.load_mesh(tmp_path / ("a" if one == 1 else "b"))
    n = cli.mesh_normals(zyx, ok)[5, 15]
    assert np.dot(n[1:], zyx[5, 15, 1:] - np.array([150, 200])) > 0                # the one with share 1 really points outward


def test_every_sheet_finds_its_scan():
    assert folder.scan_of({}, "https://x/scan.zarr/") == "https://x/scan.zarr/"
    assert folder.scan_of({"volume_name": "2026.zarr"}, "https://x/volumes/") == "https://x/volumes/2026.zarr"
    with pytest.raises(SystemExit):
        folder.scan_of({}, "https://x/volumes/")


def test_strokes_come_before_a_grey_haze():
    grey, clear, haze = np.full((1500, 1500), 120, np.uint8), np.zeros((1500, 1500), np.uint8), np.full((1500, 1500), 130, np.uint8)
    clear[200:1300:300, 100:1400] = clear[210:1300:300, 100:1400] = 250
    clear[:, 100:1400:200] = clear[:, 110:1400:200] = 250
    clear = cv2.dilate(clear, np.ones((25, 25), np.uint8))
    assert folder.strokes(clear, grey) > 0.7 > 0.1 > folder.strokes(haze, grey) and folder.strokes(np.zeros_like(grey), grey) == 0


def test_a_run_can_be_stopped_and_started_again(tmp_path, monkeypatch, capsys):
    for name, area in (("small", 2.5), ("large", 9.0), ("tiny", 0.3), ("broken", 4.0)):
        sheet(tmp_path / "in" / "set" / name, area, volume_name="scan.zarr")
    seen = []

    def fake(args):
        name = args.tifxyz.replace("\\", "/").split("/")[-1]
        seen.append((name, args.zarr, args.direction))
        if name == "broken":
            raise RuntimeError("no connection")
        for end in ("_papyrus", "") if name == "large" else ("_papyrus", "_forward", "_reverse"):
            cv2.imwrite(args.out.replace(".png", f"{end}.png"), np.full((300, 200), 200, np.uint8))
        return ["reverse"] if name == "large" else ["reverse", "forward"]

    monkeypatch.setattr(cli, "read_tifxyz", fake)
    run = ["read-folder", "--folder", str(tmp_path / "in"), "--zarr", "https://x/volumes", "--ckpt", "x.pt", "--out", str(tmp_path / "out"), "--least", "1", "--device", "cpu"]
    cli.main(run)
    assert seen == [("large", "https://x/volumes/scan.zarr", "auto"), ("broken", "https://x/volumes/scan.zarr", "auto"), ("small", "https://x/volumes/scan.zarr", "auto")]
    assert "left out: no connection" in capsys.readouterr().out
    rows = folder._table(tmp_path / "out")
    assert [(r["sheet"], r["layer_order"], r["map"]) for r in rows] == [("large", "reverse", "large.png"), ("small", "forward", "small_forward.png"), ("small", "reverse", "small_reverse.png")]
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert all(r["map"] in page for r in rows) and "3 maps, 12 cm" in page and (tmp_path / "out" / "preview" / "small_reverse.jpg").exists()
    seen.clear()
    cli.main(run)
    assert [s[0] for s in seen] == ["broken"]                                      # only what failed is tried again


def test_two_sheets_with_one_name_stay_apart(tmp_path, monkeypatch):
    for part in ("top", "bottom"):
        sheet(tmp_path / "in" / part / "sheet1", volume_name="scan.zarr")

    def fake(args):
        for end in ("_papyrus", ""):
            cv2.imwrite(args.out.replace(".png", f"{end}.png"), np.full((300, 200), 200, np.uint8))
        return ["forward"]

    monkeypatch.setattr(cli, "read_tifxyz", fake)
    cli.main(["read-folder", "--folder", str(tmp_path / "in"), "--zarr", "https://x/volumes", "--ckpt", "x.pt", "--out", str(tmp_path / "out"), "--device", "cpu"])
    assert {r["map"] for r in folder._table(tmp_path / "out")} == {"top_sheet1.png", "bottom_sheet1.png"}
