"""Rows of writing: artificial sheets where the right answer is known, and the sentence on the page of read-folder."""
import json

import numpy as np
import pytest
import scipy.ndimage as ndi
import tifffile

from reader_v5 import folder, rows

PIXEL, UP, SIZE = 0.06, 8, 480                                                     # mm, pixels for a mesh point, 29 x 29 mm


def sheet(rng, distance=5.0, askew=25, depth=0.0, up=UP):
    """Ink map and mesh (mm) of a flat sheet that lies askew. distance: blots in rows this far apart, None: blots anywhere."""
    a = np.radians(askew)
    y, x = np.indices((SIZE, SIZE)) * PIXEL
    height, along = y * np.cos(a) + x * np.sin(a) + 20, x * np.cos(a) - y * np.sin(a) + 20
    at = rng.uniform(0, SIZE - 1, (160, 2)).astype(int)
    if distance:
        off = (height[tuple(at.T)] - rng.normal(0, 0.4, 160)) % distance            # move every blot straight down to its row
        at = np.round(at - off[:, None] / PIXEL * np.array([np.cos(a), np.sin(a)])).astype(int)
        at = at[(at >= 0).all(1)]
    blots = np.zeros((SIZE, SIZE))
    np.add.at(blots, tuple(at.T), 1)
    ink = 60 + rng.normal(0, 20, blots.shape) + 100 * 2 * np.pi * (0.4 / PIXEL) ** 2 * ndi.gaussian_filter(blots, 0.4 / PIXEL)
    zyx = np.stack([height, np.full_like(height, 20 + depth), along], -1)[::up, ::up]
    return np.clip(ink, 0, 255).astype(np.uint8), zyx, np.ones(zyx.shape[:2], bool)


def judge(distance):
    rng, down, along = np.random.default_rng(3), [], []
    for _ in range(12):
        d, a, cm2 = rows.strips(*sheet(rng, distance))
        down, along = down + d, along + a
    assert 7 < cm2 < 9
    return rows.judge(down, range(len(down)), along, range(len(along)))


def test_rows_are_found_and_blots_without_order_are_not():
    r = judge(5.0)
    assert r["certain"] and abs(r["mm"] - 5) < 0.25 and r["clear"] > 0.3
    r = judge(None)
    assert not r["certain"]


def test_the_same_papyrus_counts_once():
    rng, used = np.random.default_rng(1), []
    first, double, next_layer = (sheet(rng, depth=d, up=3)[1:] for d in (0, 0.04, 0.12))
    assert rows.only_new(*first, used).all()
    assert rows.only_new(*double, used).mean() < 0.05
    assert rows.only_new(*next_layer, used).all()                                  # 0.12 mm away is the next layer of the roll


def test_the_voxel_size_comes_from_the_mesh_or_the_name_of_the_scan():
    assert rows.voxel_mm({"voxelsize_um": 2.4}, "x/9.366um-a.zarr") == pytest.approx(0.0024)
    assert rows.voxel_mm({"volume_name": "20250521120456-8.64um-1.2m-116keV-masked.zarr"}, "https://x/volumes") == pytest.approx(0.00864)
    assert rows.voxel_mm({}, "https://x/scan.zarr") == pytest.approx(0.009366)


def test_the_page_says_if_there_are_rows(tmp_path):
    rng = np.random.default_rng(5)
    for k in range(9):
        ink, zyx, ok = sheet(rng)
        where = tmp_path / "in" / f"s{k}"
        where.mkdir(parents=True)
        for name, a in zip("zyx", np.moveaxis(zyx + [0, k, 0], -1, 0)):              # nine sheets, 1 mm apart
            tifffile.imwrite(where / f"{name}.tif", (a / 0.009366).astype(np.float32))
        folder.measure_rows(tmp_path / "out", where, {}, "https://x/scan.zarr", f"s{k}", ink)
    text, single = folder.all_rows(tmp_path / "out")
    assert text.startswith("Rows of writing: yes") and "come back every 5." in text.replace("4.9", "5.0") and len(single) == 9
    folder.measure_rows(tmp_path / "out", where, {}, "https://x/scan.zarr", "s8", ink)     # read once more: nothing counts twice
    assert folder.all_rows(tmp_path / "out")[0] == text


def test_without_papyrus_nothing_is_claimed(tmp_path):
    assert "not enough papyrus" in folder.all_rows(tmp_path)[0]
