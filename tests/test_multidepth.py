"""Tests for single-fetch multi-depth (--shifts) slab reuse."""
from __future__ import annotations

import json

import numpy as np
import pytest
import scipy.ndimage as ndi
import tifffile
import torch
import zarr

from reader_v5 import cli
from reader_v5.multidepth import (
    sample_shifts,
    shift_out_path,
    slab_depth,
    slice_slab,
    sv_slab_bounds,
    validate_shifts,
)
from reader_v5.network import LAYERS


class TinyReader(torch.nn.Module):
    """Fast deterministic model sensitive to every input layer and pixel."""

    def forward(self, x):
        w = torch.linspace(-1.0, 1.0, LAYERS, dtype=x.dtype, device=x.device).view(1, 1, LAYERS, 1, 1)
        ink = (x * (1.0 + 0.3 * w)).mean(dim=2)
        dz = (x * w).mean(dim=2)
        return ink, dz


class CountingArray:
    """Wrap an ndarray/zarr array and record every __getitem__ fetch."""

    def __init__(self, data):
        self._data = data
        self.shape = data.shape
        self.dtype = data.dtype
        self.calls: list[tuple] = []

    def __getitem__(self, item):
        self.calls.append(item)
        return self._data[item]


def _write_mesh(folder, zyx: np.ndarray, *, scale=(1.0, 1.0), mask: np.ndarray | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate("zyx"):
        tifffile.imwrite(folder / f"{name}.tif", zyx[..., k].astype(np.float32))
    if mask is not None:
        tifffile.imwrite(folder / "mask.tif", mask.astype(np.uint8))
    (folder / "meta.json").write_text(json.dumps({"scale": list(scale)}))


def _flat_mesh(shape=(20, 24), z=30.0, step=1.0) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32) * step
    zyx = np.stack([np.full_like(x, z), y + 24.0, x + 24.0], -1)
    ok = np.ones(shape, bool)
    return zyx, ok


def _curved_mesh(shape=(18, 22)) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    z = 35.0 + 3.0 * np.sin(y / 5.0) + 2.5 * np.cos(x / 6.0)
    zyx = np.stack([z, y * 1.2 + 24.0, x * 1.1 + 24.0], -1).astype(np.float32)
    ok = np.ones(shape, bool)
    ok[2, 3] = False
    zyx[2, 3] = -1.0
    return zyx, ok


def test_slab_depth_and_zero_copy_slicing():
    shifts = (-8, -4, 0, 4, 8)
    assert slab_depth(shifts) == 37
    slab = np.arange(37 * 6 * 8, dtype=np.uint8).reshape(37, 6, 8)
    views = slice_slab(slab, shifts)
    assert list(views.keys()) == list(shifts)
    for s in shifts:
        want = slab[s - (-8) : s - (-8) + LAYERS]
        assert np.array_equal(views[s], want)
        assert views[s].shape == (LAYERS, 6, 8)
        assert np.shares_memory(slab, views[s])


def test_read_sv_shifts_bit_exact_and_single_fetch(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    vol = rng.integers(1, 255, (37, 40, 44), np.uint8)
    sv_path = tmp_path / "sv37.zarr"
    zarr.save_array(str(sv_path), vol)

    model = TinyReader().eval()
    monkeypatch.setattr(cli, "load_reader", lambda *a: model)

    shifts = (-8, -4, 0, 4, 8)
    orig_open = cli.open_array
    counted = {}

    def counting_open(path, level=0):
        arr = CountingArray(orig_open(path, level))
        counted["arr"] = arr
        return arr

    monkeypatch.setattr(cli, "open_array", counting_open)
    multi_out = tmp_path / "multi.tif"
    cli.main([
        "read-sv", "--sv", str(sv_path), "--ckpt", "unused", "--out", str(multi_out),
        "--direction", "forward", "--save-offset", "--device", "cpu",
        "--shifts", *[str(s) for s in shifts],
    ])
    assert len(counted["arr"].calls) == 1
    assert counted["arr"].calls[0] == slice(0, 37)

    # Compare against 5 separate single-shift read-sv runs on 21-layer slices.
    monkeypatch.setattr(cli, "open_array", orig_open)
    for s in shifts:
        sub_path = tmp_path / f"sv_{s}.zarr"
        zarr.save_array(str(sub_path), vol[s + 8 : s + 8 + LAYERS])
        single_out = tmp_path / f"single_{s}.tif"
        cli.main([
            "read-sv", "--sv", str(sub_path), "--ckpt", "unused", "--out", str(single_out),
            "--direction", "forward", "--save-offset", "--device", "cpu",
        ])
        got_ink = tifffile.imread(shift_out_path(multi_out, s, len(shifts)))
        want_ink = tifffile.imread(single_out)
        assert np.array_equal(got_ink, want_ink)

        got_off = tifffile.imread(tmp_path / f"multi_shift_{s}_offset.tif")
        want_off = tifffile.imread(tmp_path / f"single_{s}_offset.tif")
        assert np.array_equal(got_off, want_off)


def test_read_sv_thicker_and_asymmetric_volume(tmp_path, monkeypatch):
    vol = np.arange(45, dtype=np.uint8)[:, None, None] * np.ones((1, 48, 48), np.uint8)
    sv_path = tmp_path / "sv45.zarr"
    zarr.save_array(str(sv_path), vol)

    counted = {}
    orig_open = cli.open_array

    def counting_open(path, level=0):
        arr = CountingArray(orig_open(path, level))
        counted["arr"] = arr
        return arr

    seen = {}

    def fake_read(args, stacks, ok):
        seen[args.out] = stacks[1.0].copy()
        return {False: np.zeros(stacks[1.0].shape[1:], np.float32)}

    monkeypatch.setattr(cli, "open_array", counting_open)
    monkeypatch.setattr(cli, "read", fake_read)

    out = tmp_path / "asym.tif"
    cli.main([
        "read-sv", "--sv", str(sv_path), "--ckpt", "unused", "--out", str(out),
        "--direction", "forward", "--device", "cpu", "--shifts", "0", "4", "8",
    ])
    # centre = 45 // 2 = 22 -> [22 + 0 - 10, 22 + 8 + 10 + 1) = [12, 41)
    assert counted["arr"].calls == [slice(12, 41)]
    for s in (0, 4, 8):
        key = str(shift_out_path(out, s, 3))
        assert np.array_equal(seen[key], vol[12 + s : 12 + s + LAYERS])


def test_sample_shifts_flat_and_curved_bit_exact_and_fewer_reads(monkeypatch):
    rng = np.random.default_rng(11)
    vol = rng.integers(1, 255, (80, 96, 104), np.uint8)
    shifts = (-8, -4, 0, 4, 8)

    # 1. Flat mesh: bit-exact against float32 zyx + s * nrm and single-block fetch counts 1 vs 5, map_coords 37 vs 105.
    zyx, ok = _flat_mesh()
    nrm = cli.mesh_normals(zyx, ok)

    map_calls = {"n": 0}
    orig_map = ndi.map_coordinates

    def counting_map(*a, **k):
        map_calls["n"] += 1
        return orig_map(*a, **k)

    monkeypatch.setattr(ndi, "map_coordinates", counting_map)

    arr_multi = CountingArray(vol)
    got = sample_shifts(arr_multi, zyx, nrm, ok, shifts)
    multi_fetches, multi_maps = len(arr_multi.calls), map_calls["n"]
    assert multi_fetches == 1
    assert multi_maps == 37

    arr_single = CountingArray(vol)
    map_calls["n"] = 0
    for s in shifts:
        want = cli.sample_layers(arr_single, zyx + s * nrm, nrm, ok)[1.0]
        assert np.array_equal(got[s][1.0], want)
    assert len(arr_single.calls) == 5
    assert map_calls["n"] == 105

    # 2. Curved mesh with hole: bit-exact against exact float64 translation and multi-block fetch reduction.
    czyx, cok = _curved_mesh()
    cnrm = cli.mesh_normals(czyx, cok)
    arr_cm = CountingArray(vol)
    map_calls["n"] = 0
    got_c = sample_shifts(arr_cm, czyx, cnrm, cok, shifts, block=8)
    cm_fetches, cm_maps = len(arr_cm.calls), map_calls["n"]

    arr_cs = CountingArray(vol)
    cs_maps = 0
    for s in shifts:
        shifted = czyx.astype(np.float64) + s * cnrm.astype(np.float64)
        map_calls["n"] = 0
        want = cli.sample_layers(arr_cs, shifted, cnrm, cok, block=8)[1.0]
        cs_maps += map_calls["n"]
        if s == 0:
            assert np.array_equal(got_c[s][1.0], want)
        else:
            diff = got_c[s][1.0].astype(int) - want.astype(int)
            # cli.sample_layers keeps nrm as float32 (L109), so off * n can break an exact .5 tie differently
            # between (s + d - 10) * n32 and s * n64 + (d - 10) * n32 (~2e-7 voxel).
            assert np.abs(diff).max() <= 1
            for d_i, r_i, c_i in np.argwhere(diff != 0):
                q = czyx[r_i, c_i].astype(np.float64) + (s + d_i - LAYERS // 2) * cnrm[r_i, c_i].astype(np.float64)
                raw = float(orig_map(vol.astype(np.float32), q[:, None], order=1, mode="nearest")[0])
                assert abs((raw % 1.0) - 0.5) < 1e-4
        # Also bit-exact against single-shift sample_shifts call on the original float32 mesh.
        one = sample_shifts(vol, czyx, cnrm, cok, (s,), block=8)[s][1.0]
        assert np.array_equal(got_c[s][1.0], one)
    assert len(arr_cs.calls) == 5 * cm_fetches
    assert cm_maps == 37 * cm_fetches
    assert cs_maps == 105 * cm_fetches


def test_sample_shifts_multiple_views(monkeypatch):
    rng = np.random.default_rng(13)
    vol = rng.integers(1, 255, (80, 72, 76), np.uint8)
    zyx, ok = _flat_mesh()
    nrm = cli.mesh_normals(zyx, ok)
    shifts = (-8, -4, 0, 4, 8)

    map_calls = {"n": 0}
    orig_map = ndi.map_coordinates

    def counting_map(*a, **k):
        map_calls["n"] += 1
        return orig_map(*a, **k)

    monkeypatch.setattr(ndi, "map_coordinates", counting_map)

    # Commensurate view 0.5 reuses a 53-layer slab (vs 105); non-commensurate 0.75 still uses 1 CT fetch.
    arr = CountingArray(vol)
    got = sample_shifts(arr, zyx, nrm, ok, shifts, views=(1.0, 0.5, 0.75))
    assert len(arr.calls) == 1
    assert map_calls["n"] == 37 + 53 + 105
    for s in shifts:
        want = cli.sample_layers(vol, zyx + s * nrm, nrm, ok, views=(1.0, 0.5, 0.75))
        for v in (1.0, 0.5, 0.75):
            assert np.array_equal(got[s][v], want[v])


def test_read_tifxyz_shifts_cli_bit_exact_and_single_fetch(tmp_path, monkeypatch):
    rng = np.random.default_rng(19)
    vol = rng.integers(1, 255, (80, 80, 80), np.uint8)
    zarr_path = tmp_path / "scan.zarr"
    root = zarr.open_group(zarr_path, mode="w")
    root.create_array("0", shape=(160, 160, 160), dtype=np.uint8, chunks=(32, 32, 32))
    root.create_array("1", shape=vol.shape, dtype=vol.dtype, chunks=(32, 32, 32))[:] = vol

    # Flat mesh in level-0 coords (mapped to level-1 z=40 via (z + 0.5) / 2 - 0.5).
    y, x = np.mgrid[20:40, 20:44].astype(np.float32)
    zyx0 = np.stack([np.full_like(x, 40.0), y, x], -1)
    zyx0 = (zyx0 + 0.5) * 2.0 - 0.5
    mesh = tmp_path / "mesh"
    _write_mesh(mesh, zyx0, scale=(0.5, 0.5))

    shifts = (-8, -4, 0, 4, 8)
    model = TinyReader().eval()
    monkeypatch.setattr(cli, "load_reader", lambda *a: model)

    orig_open = cli.open_array
    counted = {}

    def counting_open(path, level=0):
        arr = CountingArray(orig_open(path, level))
        counted["arr"] = arr
        return arr

    monkeypatch.setattr(cli, "open_array", counting_open)
    multi_out = tmp_path / "page.tif"
    cli.main([
        "read-tifxyz", "--tifxyz", str(mesh), "--zarr", str(zarr_path), "--level", "1",
        "--ckpt", "unused", "--out", str(multi_out), "--direction", "forward",
        "--save-offset", "--device", "cpu", "--shifts", *[str(s) for s in shifts],
    ])
    assert len(counted["arr"].calls) == 1

    # Compare against 5 separate read-tifxyz runs with meshes shifted by s * nrm at level 1.
    monkeypatch.setattr(cli, "open_array", orig_open)
    zyx1, ok, _ = cli.load_mesh(mesh)
    zyx1[ok] = (zyx1[ok] + 0.5) / 2.0 - 0.5
    nrm1 = cli.mesh_normals(zyx1, ok)
    for s in shifts:
        smesh = tmp_path / f"mesh_{s}"
        shifted0 = ((zyx1 + s * nrm1) + 0.5) * 2.0 - 0.5
        _write_mesh(smesh, shifted0, scale=(0.5, 0.5))
        single_out = tmp_path / f"single_{s}.tif"
        cli.main([
            "read-tifxyz", "--tifxyz", str(smesh), "--zarr", str(zarr_path), "--level", "1",
            "--ckpt", "unused", "--out", str(single_out), "--direction", "forward",
            "--save-offset", "--device", "cpu",
        ])
        assert np.array_equal(tifffile.imread(shift_out_path(multi_out, s, len(shifts))), tifffile.imread(single_out))
        assert np.array_equal(
            tifffile.imread(tmp_path / f"page_shift_{s}_offset.tif"),
            tifffile.imread(tmp_path / f"single_{s}_offset.tif"),
        )


def test_single_shift_writes_directly_to_out(tmp_path, monkeypatch):
    vol = np.full((37, 40, 40), 100, np.uint8)
    sv_path = tmp_path / "sv.zarr"
    zarr.save_array(str(sv_path), vol)
    monkeypatch.setattr(cli, "load_reader", lambda *a: None)
    monkeypatch.setattr(cli, "read_slab", lambda m, s, **k: (np.full(s.shape[1:], 0.5, np.float32),) * 2)
    out = tmp_path / "ink.png"
    cli.main([
        "read-sv", "--sv", str(sv_path), "--ckpt", "unused", "--out", str(out),
        "--direction", "forward", "--device", "cpu", "--shifts", "4",
    ])
    assert [p.name for p in tmp_path.glob("*.png")] == ["ink.png"]


@pytest.mark.parametrize("bad", [(), (1.5,), (True,), (0, 0), (-4, 0, -4)])
def test_validate_shifts_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        validate_shifts(bad)


def test_slice_slab_and_sv_bounds_reject_wrong_depth():
    with pytest.raises(ValueError, match="expected a \\(37, H, W\\) slab"):
        slice_slab(np.zeros((21, 8, 8), np.uint8), (-8, 0, 8))
    with pytest.raises(ValueError, match="needs layers"):
        sv_slab_bounds(21, (-8, 0, 8))
    with pytest.raises(ValueError, match="needs layers"):
        sv_slab_bounds(36, (-8, 0, 8))
    with pytest.raises(ValueError, match="needs layers"):
        sv_slab_bounds(25, (0, 4))


@pytest.mark.parametrize("opt", [["--shifts"], ["--shifts", "1.5"], ["--shifts", "abc"]])
def test_cli_rejects_malformed_shifts(opt):
    with pytest.raises(SystemExit):
        cli.main(["read-sv", "--sv", "x", "--ckpt", "x", "--out", "x.png", *opt])


def test_cli_rejects_duplicate_and_too_thin_sv_and_refine(tmp_path):
    sv_path = tmp_path / "thin.zarr"
    zarr.save_array(str(sv_path), np.ones((21, 40, 40), np.uint8))
    with pytest.raises(SystemExit, match="duplicate offset"):
        cli.main(["read-sv", "--sv", str(sv_path), "--ckpt", "x", "--out", "x.png", "--device", "cpu", "--shifts", "0", "0"])
    with pytest.raises(SystemExit, match="needs layers"):
        cli.main(["read-sv", "--sv", str(sv_path), "--ckpt", "x", "--out", "x.png", "--device", "cpu", "--shifts", "-8", "0", "8"])

    sv_f32 = tmp_path / "f32.zarr"
    zarr.save_array(str(sv_f32), np.ones((37, 40, 40), np.float32))
    with pytest.raises(SystemExit, match="uint8 or uint16"):
        cli.main(["read-sv", "--sv", str(sv_f32), "--ckpt", "x", "--out", "x.png", "--device", "cpu", "--shifts", "-8", "0", "8"])

    zyx, _ = _flat_mesh()
    mesh = tmp_path / "mesh"
    _write_mesh(mesh, zyx)
    with pytest.raises(SystemExit, match="--refine-tifxyz cannot be combined with --shifts"):
        cli.main([
            "read-tifxyz", "--tifxyz", str(mesh), "--zarr", "unused", "--ckpt", "x",
            "--out", "x.png", "--device", "cpu", "--shifts", "-4", "0", "4",
            "--refine-tifxyz", str(tmp_path / "moved"),
        ])


def test_sample_shifts_refuses_mesh_outside_scan():
    zyx, ok = _flat_mesh(z=500.0)
    with pytest.raises(SystemExit, match="outside this scan"):
        sample_shifts(np.ones((60, 60, 60), np.uint8), zyx, cli.mesh_normals(zyx, ok), ok, (-8, 0, 8))
