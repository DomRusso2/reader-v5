"""Tests for mask.png support and optional vc-delta3d (.vcd3d.zarr) opening."""
import builtins
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
import zarr
import zarr.registry

from reader_v5 import cli


def _write_mesh(folder: Path, shape=(4, 4), z=20.0) -> dict[str, np.ndarray]:
    folder.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    zyx = {"z": np.full(shape, z, np.float32), "y": y + 4.0, "x": x + 4.0}
    for k, a in zyx.items():
        tifffile.imwrite(folder / f"{k}.tif", a)
    (folder / "meta.json").write_text(json.dumps({"scale": [1.0, 1.0]}))
    return zyx


def test_load_mesh_mask_png_2d(tmp_path):
    mesh = tmp_path / "mesh_2d"
    _write_mesh(mesh, shape=(2, 3))
    mask = np.array([[255, 0, 128], [1, 0, 255]], np.uint8)
    assert cv2.imwrite(str(mesh / "mask.png"), mask)
    _, ok, _ = cli.load_mesh(mesh)
    assert np.array_equal(ok, mask > 0)


def test_load_mesh_mask_png_bgr(tmp_path):
    mesh = tmp_path / "mesh_bgr"
    _write_mesh(mesh, shape=(2, 3))
    mask = np.zeros((2, 3, 3), np.uint8)
    mask[0, 0] = (255, 255, 255)  # white -> True
    mask[0, 1] = (0, 0, 0)        # black -> False
    mask[0, 2] = (0, 0, 255)      # red -> True
    mask[1, 0] = (0, 255, 0)      # green -> True
    mask[1, 1] = (255, 0, 0)      # blue -> True
    mask[1, 2] = (0, 0, 0)        # black -> False
    assert cv2.imwrite(str(mesh / "mask.png"), mask)
    _, ok, _ = cli.load_mesh(mesh)
    assert np.array_equal(ok, np.array([[True, False, True], [True, True, False]]))


def test_load_mesh_mask_png_bgra(tmp_path):
    mesh = tmp_path / "mesh_bgra"
    _write_mesh(mesh, shape=(2, 3))
    mask = np.zeros((2, 3, 4), np.uint8)
    mask[0, 0] = (255, 255, 255, 255)  # opaque white -> True
    mask[0, 1] = (255, 255, 255, 0)    # transparent white -> False
    mask[0, 2] = (0, 0, 0, 255)        # opaque black -> False
    mask[1, 0] = (0, 0, 255, 255)      # opaque red -> True
    mask[1, 1] = (0, 0, 0, 0)          # transparent black -> False
    mask[1, 2] = (0, 255, 0, 128)      # translucent green -> True
    assert cv2.imwrite(str(mesh / "mask.png"), mask)
    _, ok, _ = cli.load_mesh(mesh)
    assert np.array_equal(ok, np.array([[True, False, False], [True, False, True]]))


def test_load_mesh_ignores_a_mask_png_of_another_size(tmp_path, capsys):
    mesh = tmp_path / "mesh_size"
    _write_mesh(mesh, shape=(4, 5))
    assert cv2.imwrite(str(mesh / "mask.png"), np.zeros((80, 100), np.uint8))
    _, ok, _ = cli.load_mesh(mesh)
    assert ok.all() and "not used" in capsys.readouterr().out


def test_load_mesh_mask_png_unreadable(tmp_path):
    mesh = tmp_path / "mesh_bad"
    _write_mesh(mesh, shape=(2, 2))
    (mesh / "mask.png").write_bytes(b"not a png")
    with pytest.raises(SystemExit, match="could not read"):
        cli.load_mesh(mesh)


def test_load_mesh_prefers_mask_tif_over_mask_png(tmp_path):
    mesh = tmp_path / "mesh_both"
    _write_mesh(mesh, shape=(2, 2))
    tif_mask = np.array([[255, 0], [0, 255]], np.uint8)
    png_mask = np.zeros((2, 2), np.uint8)
    tifffile.imwrite(mesh / "mask.tif", tif_mask)
    assert cv2.imwrite(str(mesh / "mask.png"), png_mask)
    _, ok, _ = cli.load_mesh(mesh)
    assert np.array_equal(ok, tif_mask > 0)


def test_refine_tifxyz_preserves_mask_png(tmp_path, monkeypatch):
    mesh = tmp_path / "mesh"
    _write_mesh(mesh, shape=(8, 8), z=20.0)
    mask = np.zeros((8, 8, 4), np.uint8)
    mask[1:7, 1:7] = (255, 255, 255, 255)
    assert cv2.imwrite(str(mesh / "mask.png"), mask)
    original_bytes = (mesh / "mask.png").read_bytes()

    vol = np.random.default_rng(7).integers(1, 255, (40, 32, 32), np.uint8)
    zarr.save_array(str(tmp_path / "scan.zarr"), vol)
    seen = {}

    def fake_read(args, stacks, ok):
        seen["ok"] = ok
        return {False: np.zeros(ok.shape, np.float32)}

    monkeypatch.setattr(cli, "read", fake_read)
    dst = tmp_path / "refined"
    cli.main([
        "read-tifxyz",
        "--tifxyz", str(mesh),
        "--zarr", str(tmp_path / "scan.zarr"),
        "--ckpt", "x",
        "--out", str(tmp_path / "ink.png"),
        "--refine-tifxyz", str(dst),
        "--device", "cpu",
    ])
    assert seen["ok"].sum() == 36
    assert (dst / "mask.png").exists()
    assert (dst / "mask.png").read_bytes() == original_bytes

    # In-place refine must not raise shutil.SameFileError.
    cli.main([
        "read-tifxyz",
        "--tifxyz", str(mesh),
        "--zarr", str(tmp_path / "scan.zarr"),
        "--ckpt", "x",
        "--out", str(tmp_path / "ink2.png"),
        "--refine-tifxyz", str(mesh),
        "--device", "cpu",
    ])
    assert (mesh / "mask.png").read_bytes() == original_bytes


def test_open_array_decodes_local_vcd3d_zarr(tmp_path):
    vc_delta3d_zarr3 = pytest.importorskip("vc_delta3d.zarr3")
    vc_delta3d_zarr3.register()
    codec = vc_delta3d_zarr3.Delta3DCodec()
    rng = np.random.default_rng(11)
    vol = rng.integers(0, 255, (32, 32, 32), np.uint8)

    single = tmp_path / "single.vcd3d.zarr"
    arr = zarr.create_array(
        str(single),
        shape=vol.shape,
        chunks=(32, 32, 32),
        dtype=vol.dtype,
        compressors=codec,
        zarr_format=3,
    )
    arr[:] = vol
    opened = cli.open_array(str(single))
    assert np.array_equal(np.asarray(opened[:]), vol)

    group_path = tmp_path / "multi.vcd3d.zarr"
    root = zarr.open_group(str(group_path), mode="w", zarr_format=3)
    sub = root.create_array(
        "2",
        shape=vol.shape,
        chunks=(32, 32, 32),
        dtype=vol.dtype,
        compressors=codec,
    )
    sub[:] = vol
    assert np.array_equal(np.asarray(cli.open_array(str(group_path), level=2)[:]), vol)


def _block_vcd3d(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "vc_delta3d" or name.startswith("vc_delta3d."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(zarr.registry._codec_registries, "vc-delta3d", raising=False)


def test_open_array_missing_vcd3d_codec_raises_system_exit(tmp_path, monkeypatch):
    array_meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [32, 32, 32],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [32, 32, 32]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {}},
            {"name": "vc-delta3d", "configuration": {}},
        ],
    }
    single = tmp_path / "scan.vcd3d.zarr"
    single.mkdir()
    (single / "zarr.json").write_text(json.dumps(array_meta))

    multi = tmp_path / "pyramid.vcd3d.zarr"
    (multi / "0").mkdir(parents=True)
    (multi / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))
    (multi / "0" / "zarr.json").write_text(json.dumps(array_meta))

    _block_vcd3d(monkeypatch)
    for target, lvl in ((single, 0), (multi, 0)):
        with pytest.raises(SystemExit, match="pip install 'vc-delta3d>=0.3.2'"):
            cli.open_array(str(target), level=lvl)


def test_open_array_does_not_mask_unrelated_vcd3d_errors(monkeypatch):
    def raise_validation(path, mode="r"):
        raise ValueError("vc-delta3d supports uint8, uint16, int8 and int16, not float32")

    monkeypatch.setattr(zarr, "open", raise_validation)
    with pytest.raises(ValueError, match="not float32"):
        cli.open_array("bad.vcd3d.zarr")
