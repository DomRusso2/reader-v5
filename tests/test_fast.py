"""The fast path must read the same as the plain network."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reader_v5 import fast, infer
from reader_v5.infer import _rescale, _scaling, _starts, _window, normalise
from reader_v5.network import LAYERS, PlanarReader, ReaderV5, load_reader


def make_tile(kind: str) -> np.ndarray:
    tile = np.random.default_rng(0).integers(1, 255, (LAYERS, 96, 96), np.uint8)
    if kind == "zero_cols":
        tile[:, :, :40] = 0
    elif kind == "zeros":
        tile[:] = 0
    elif kind == "const7":
        tile[:] = 7
    elif kind == "outliers":
        tile[:] = 100
        tile[0, 0, :5], tile[1, 10, :5] = 250, 1
    return tile


@pytest.mark.parametrize("kind", ["random", "zero_cols", "zeros", "const7", "outliers"])
def test_grey_table_equals_normalise(kind):
    tile = make_tile(kind)
    table = _rescale(np.arange(256, dtype=np.float32), *_scaling(tile))
    assert np.array_equal(table[tile], normalise(tile))


def test_overlapping_batches_are_blended_like_one_by_one(monkeypatch):
    monkeypatch.setattr(infer, "TILE", 64)
    model = lambda x: (x.mean(2) + 1, x[:, :, 10])
    stack = np.random.default_rng(1).integers(1, 255, (LAYERS, 150, 170), np.uint8)
    stack[:, :80, :80] = 0
    one, four = (infer._read_once(model, stack, 0.5, b, "cpu") for b in (1, 4))
    ink, weight, win = np.zeros((150, 170), np.float32), np.zeros((150, 170), np.float32), _window()
    for y in _starts(150, 32):
        for x in _starts(170, 32):
            at = np.s_[y : y + 64, x : x + 64]
            if stack[(slice(None), *at)].any():
                ink[at] += torch.sigmoid(model(torch.from_numpy(normalise(stack[(slice(None), *at)]))[None, None])[0])[0, 0].numpy() * win
                weight[at] += win
    assert np.allclose(one, four, atol=1e-6) and np.allclose(one[0], ink / np.maximum(weight, 1e-6), atol=1e-6)
    assert one[0][10, 10] == 0


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="needs an NVIDIA GPU")
def test_fast_kernels_read_the_same():
    torch.manual_seed(0)
    model, x = ReaderV5().eval().cuda(), torch.randn(2, 1, LAYERS, 128, 160, device="cuda")
    with torch.inference_mode():
        want = [model(x), model(x[:1])]
        fast.accelerate(model)
        for part, (ink, dz) in zip((x, x[:1]), want):
            got, moved = model(part)
            assert (torch.sigmoid(got.float()) - torch.sigmoid(ink)).abs().max() < 1 / 255
            assert (moved.float() - dz).abs().max() < 0.02


def test_a_failed_acceleration_gives_the_plain_network(tmp_path, monkeypatch, capsys):
    path = tmp_path / "ckpt.pt"
    torch.save({"format": "reader-v5", "w_volumetric": 0.8, "w_plain": 0.55, "state_dict": ReaderV5().state_dict()}, path)

    def broken(model):
        model.planar = torch.nn.Identity()
        raise RuntimeError("no kernels")

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(major=8))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: self)
    monkeypatch.setattr(fast, "accelerate", broken)
    assert isinstance(load_reader(path, "cuda", fast=True).planar, PlanarReader)
    assert "no kernels" in capsys.readouterr().out


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])
def test_the_library_gives_a_network_that_can_be_trained(tmp_path, device):
    path = tmp_path / "ckpt.pt"
    torch.save({"format": "reader-v5", "w_volumetric": 0.8, "w_plain": 0.55, "state_dict": ReaderV5().state_dict()}, path)
    model = load_reader(path, device).train()
    ink, dz = model(torch.randn(1, 1, LAYERS, 64, 64, device=device))
    (ink.mean() + dz.mean()).backward()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all(p.dtype == torch.float32 for p in params)
    assert sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params) > 0.9 * len(params)
