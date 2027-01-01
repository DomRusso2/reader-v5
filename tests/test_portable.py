"""The network for OpenVINO and DirectML gives the numbers of the PyTorch network. Random weights, no checkpoint."""
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from reader_v5 import cli, portable
from reader_v5.network import LAYERS, ReaderV5


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = ReaderV5().eval()
    for focus, push in ((m.focus_volumetric, 0.9), (m.focus_planar, -0.6)):      # random weights hardly focus: push the layers
        focus.dz_refine[-1].bias.data.fill_(push)
    return m


@pytest.fixture(scope="module")
def tile():
    return torch.randn(1, 1, LAYERS, 64, 64, generator=torch.Generator().manual_seed(1))


def test_the_two_matrices():
    low = torch.randn(1, 1, 24, 24)
    m = portable._stretch_matrix(24, 384)
    want = F.interpolate(low, size=(384, 384), mode="bicubic", align_corners=False)
    assert torch.allclose(m @ low @ m.t(), want, atol=1e-5)
    f = torch.randn(1, 4, 11, 6, 6)
    assert torch.allclose(f.mean((3, 4)) @ portable._pool_matrix(11, 5).t(), nn.AdaptiveAvgPool3d((5, 1, 1))(f)[..., 0, 0], atol=1e-6)


@torch.no_grad()
def test_same_numbers_as_the_pytorch_network(model, tile):
    ink, dz = model(tile)
    ink2, dz2, side2 = portable.PortableV5(model, 64)(tile)
    assert dz.abs().max() > 0.5                                                  # the auto-focus has something to do
    assert torch.allclose(ink, ink2, atol=1e-4) and torch.allclose(dz, dz2, atol=1e-4)
    assert torch.allclose(model.side(tile), side2, atol=1e-4)


@torch.no_grad()
def test_openvino_reads_the_same(model, tile, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("openvino")
    ckpt = tmp_path / "reader-v5.pt"
    torch.save({"format": "reader-v5", "w_volumetric": 0.8, "w_plain": 0.55, "state_dict": model.state_dict()}, ckpt)
    portable.convert(ckpt, tmp_path / "reader-v5.onnx", tile=64)
    reader = portable.PortableReader(ckpt, "openvino:cpu")
    two = torch.cat([tile, tile.flip(-1)])
    (ink, dz), (ink2, dz2) = model(two), reader(two)
    assert ink2.shape == ink.shape and dz2.shape == dz.shape and reader.side(two).shape == (2,)
    assert (torch.sigmoid(ink) - torch.sigmoid(ink2)).abs().max() < 0.05 and (dz - dz2).abs().max() < 0.1          # some processors calculate in 16 bit


def test_the_device_goes_to_the_right_reader(monkeypatch):
    asked = []
    monkeypatch.setattr(portable, "PortableReader", lambda ckpt, device: asked.append(device) or "portable")
    monkeypatch.setattr(cli, "load_reader", lambda ckpt, device: "pytorch")
    assert cli.load("x.pt", "openvino:gpu") == ("portable", "cpu") and cli.load("x.pt", "dml:1") == ("portable", "cpu")
    assert asked == ["openvino:gpu", "dml:1"]
    assert cli.load("x.pt", "cuda:0") == ("pytorch", "cuda:0")


def test_a_graphics_card_that_is_not_there(monkeypatch, capsys):
    ort = pytest.importorskip("onnxruntime")

    class OnTheProcessor:                                                         # what onnxruntime gives back when the card is missing
        def __init__(self, *a, **k):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", OnTheProcessor)
    with pytest.raises(SystemExit, match="no graphics card 1"):
        portable._directml("x.onnx", "1")
    monkeypatch.setattr(portable, "devices", lambda: ["dml:0", "dml:1"])
    monkeypatch.setattr(cli, "load", lambda ckpt, name: portable._directml("x.onnx", name[4:]))
    cli.time_devices(type("Args", (), {"ckpt": "x.pt"}))
    said = capsys.readouterr().out
    assert "--device dml:0: does not work" in said and "dml:1" not in said
