"""Tests for FP32 branch-logit accumulation and mmap checkpoint loading in reader_v5.network."""
from __future__ import annotations

import os
import pickle
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn

from reader_v5 import network
from reader_v5.network import LAYERS, ReaderV5, load_reader

_UNSAFE_CALLED = False


def _unsafe_action() -> None:
    global _UNSAFE_CALLED
    _UNSAFE_CALLED = True


class _UnsafePayload:
    def __reduce__(self):
        return (_unsafe_action, ())


class _StubFocus(nn.Module):
    def __init__(self, out: torch.Tensor, dz: torch.Tensor):
        super().__init__()
        self._out = out
        self._dz = dz

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._out, self._dz, torch.zeros(x.shape[0], dtype=self._dz.dtype)


class _StubBranch(nn.Module):
    def __init__(self, mapping: dict[int, torch.Tensor]):
        super().__init__()
        self._mapping = mapping

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._mapping[id(x)]


class _PlainOrFocusedBranch(nn.Module):
    def __init__(self, focused: torch.Tensor, plain_out: torch.Tensor, focused_out: torch.Tensor):
        super().__init__()
        self._focused_id = id(focused)
        self._plain_out = plain_out
        self._focused_out = focused_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._focused_out if id(x) == self._focused_id else self._plain_out


class _TinyReader(nn.Module):
    def __init__(self, w_volumetric: float = 0.8, w_plain: float = 0.55):
        super().__init__()
        self.w_volumetric = w_volumetric
        self.w_plain = w_plain
        self.proj = nn.Linear(4, 3)


def _make_stub_reader(
    plain: torch.Tensor,
    focused: torch.Tensor,
    planar: torch.Tensor,
    dz_v: torch.Tensor,
    dz_p: torch.Tensor,
    *,
    w_volumetric: float = 0.8,
    w_plain: float = 0.55,
) -> ReaderV5:
    model = object.__new__(ReaderV5)
    nn.Module.__init__(model)
    model.w_volumetric = w_volumetric
    model.w_plain = w_plain
    sentinel_v = torch.zeros(1, 1, 16, 1, 1)
    sentinel_p = torch.zeros(1, 1, 17, 1, 1)
    model.focus_volumetric = _StubFocus(sentinel_v, dz_v)
    model.volumetric = _PlainOrFocusedBranch(sentinel_v, plain, focused)
    model.focus_planar = _StubFocus(sentinel_p, dz_p)
    model.planar = _StubBranch({id(sentinel_p): planar})
    return model


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_weighted_sum_accumulates_in_fp32_for_low_precision_branches(dtype):
    gen = torch.Generator().manual_seed(0)
    shape = (1, 1, 32, 32)
    # Include both moderate and slightly larger magnitudes so 16-bit weighted
    # sums exhibit measurable intermediate rounding relative to FP32.
    plain_f32 = torch.randn(shape, generator=gen, dtype=torch.float32) * 3.0
    focused_f32 = torch.randn(shape, generator=gen, dtype=torch.float32) * 3.0
    planar_f32 = torch.randn(shape, generator=gen, dtype=torch.float32) * 3.0
    dz_v_f32 = torch.randn(shape, generator=gen, dtype=torch.float32) * 2.5
    dz_p_f32 = torch.randn(shape, generator=gen, dtype=torch.float32) * 2.5

    plain_lo, focused_lo, planar_lo = plain_f32.to(dtype), focused_f32.to(dtype), planar_f32.to(dtype)
    dz_v_lo, dz_p_lo = dz_v_f32.to(dtype), dz_p_f32.to(dtype)
    w_volumetric, w_plain = 0.8, 0.55
    model = _make_stub_reader(
        plain_lo, focused_lo, planar_lo, dz_v_lo, dz_p_lo,
        w_volumetric=w_volumetric, w_plain=w_plain,
    )

    x = torch.zeros(1, 1, LAYERS, 32, 32, dtype=torch.float32)
    amp_ctx = torch.amp.autocast("cpu", dtype=torch.bfloat16) if dtype is torch.bfloat16 else nullcontext()
    with amp_ctx:
        ink, dz = model(x)

    assert ink.dtype is torch.float32
    assert dz.dtype is torch.float32

    expected_v = w_plain * plain_lo.float() + (1 - w_plain) * focused_lo.float()
    expected_ink = w_volumetric * expected_v + (1 - w_volumetric) * planar_lo.float()
    expected_dz = 0.5 * (dz_v_lo.float() + dz_p_lo.float())
    assert torch.equal(ink, expected_ink)
    assert torch.equal(dz, expected_dz)

    low_v = w_plain * plain_lo + (1 - w_plain) * focused_lo
    low_ink = (w_volumetric * low_v + (1 - w_volumetric) * planar_lo).float()
    low_dz = (0.5 * (dz_v_lo + dz_p_lo)).float()

    ref_v = w_plain * plain_f32 + (1 - w_plain) * focused_f32
    ref_ink = w_volumetric * ref_v + (1 - w_volumetric) * planar_f32
    ref_dz = 0.5 * (dz_v_f32 + dz_p_f32)

    assert (ink - ref_ink).abs().mean() < (low_ink - ref_ink).abs().mean()
    assert (dz - ref_dz).abs().mean() < (low_dz - ref_dz).abs().mean()


def test_conv_branches_under_cpu_bfloat16_autocast_return_fp32():
    class _ConvBranch(nn.Module):
        def __init__(self, in_layers: int):
            super().__init__()
            self.conv = nn.Conv3d(1, 1, (in_layers, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x).squeeze(2)

    class _FocusPass(nn.Module):
        def __init__(self, d_out: int):
            super().__init__()
            self.d_out = d_out
            self.proj = nn.Conv2d(1, 1, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            focused = x[:, :, : self.d_out]
            dz = self.proj(x[:, :, LAYERS // 2])
            return focused, dz, torch.zeros(x.shape[0], dtype=dz.dtype)

    model = object.__new__(ReaderV5)
    nn.Module.__init__(model)
    model.w_volumetric, model.w_plain = 0.8, 0.55
    model.focus_volumetric = _FocusPass(16)
    model.volumetric = _ConvBranch(16)
    model.focus_planar = _FocusPass(17)
    model.planar = _ConvBranch(17)
    x = torch.randn(1, 1, LAYERS, 32, 32)
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        plain_out = model.volumetric(x[:, :, 2:18])
        assert plain_out.dtype is torch.bfloat16
        ink, dz = model(x)
    assert ink.dtype is torch.float32
    assert dz.dtype is torch.float32
    assert torch.isfinite(ink).all() and torch.isfinite(dz).all()


def test_fp32_forward_is_bit_identical():
    gen = torch.Generator().manual_seed(1)
    shape = (2, 1, 32, 32)
    plain = torch.randn(shape, generator=gen, dtype=torch.float32)
    focused = torch.randn(shape, generator=gen, dtype=torch.float32)
    planar = torch.randn(shape, generator=gen, dtype=torch.float32)
    dz_v = torch.randn(shape, generator=gen, dtype=torch.float32)
    dz_p = torch.randn(shape, generator=gen, dtype=torch.float32)
    w_volumetric, w_plain = 0.8, 0.55

    model = _make_stub_reader(
        plain, focused, planar, dz_v, dz_p,
        w_volumetric=w_volumetric, w_plain=w_plain,
    )
    ink, dz = model(torch.zeros(2, 1, LAYERS, 32, 32, dtype=torch.float32))

    baseline_v = w_plain * plain + (1 - w_plain) * focused
    baseline_ink = w_volumetric * baseline_v + (1 - w_volumetric) * planar
    baseline_dz = 0.5 * (dz_v + dz_p)
    assert torch.equal(ink, baseline_ink)
    assert torch.equal(dz, baseline_dz)


def _spy_torch_load(monkeypatch):
    calls: list[tuple[tuple, dict]] = []
    real_load = torch.load

    def wrapped(*args, **kwargs):
        calls.append((args, dict(kwargs)))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(network.torch, "load", wrapped)
    return calls


@pytest.mark.parametrize("use_zip, expected_mmaps", [(True, [True]), (False, [True, False])])
def test_load_reader_mmap_and_legacy_fallback(tmp_path, monkeypatch, use_zip, expected_mmaps):
    monkeypatch.setattr(network, "ReaderV5", _TinyReader)
    calls = _spy_torch_load(monkeypatch)

    src = _TinyReader(w_volumetric=0.75, w_plain=0.6)
    ckpt_path = tmp_path / f"reader_{'zip' if use_zip else 'legacy'}.pt"
    torch.save(
        {
            "format": "reader-v5",
            "w_volumetric": src.w_volumetric,
            "w_plain": src.w_plain,
            "state_dict": src.state_dict(),
        },
        ckpt_path,
        _use_new_zipfile_serialization=use_zip,
    )

    loaded = load_reader(ckpt_path, device="cpu")
    assert not loaded.training
    assert loaded.w_volumetric == src.w_volumetric
    assert loaded.w_plain == src.w_plain
    for key, tensor in src.state_dict().items():
        assert loaded.state_dict()[key].dtype is torch.float32
        assert torch.equal(loaded.state_dict()[key], tensor)

    assert [args for args, _ in calls] == [(os.fspath(ckpt_path),)] * len(expected_mmaps)
    assert [kw for _, kw in calls] == [
        {"map_location": "cpu", "weights_only": True, "mmap": mmap}
        for mmap in expected_mmaps
    ]


@pytest.mark.parametrize("format_kind", ["zip", "legacy_pickle"])
def test_load_reader_rejects_unsafe_pickle_payload(tmp_path, monkeypatch, format_kind):
    global _UNSAFE_CALLED
    _UNSAFE_CALLED = False
    monkeypatch.setattr(network, "ReaderV5", _TinyReader)
    calls = _spy_torch_load(monkeypatch)

    ckpt_path = tmp_path / f"unsafe_{format_kind}.pt"
    if format_kind == "zip":
        torch.save(_UnsafePayload(), ckpt_path, _use_new_zipfile_serialization=True)
    else:
        with open(ckpt_path, "wb") as f:
            pickle.dump(_UnsafePayload(), f, protocol=2)

    with pytest.raises(pickle.UnpicklingError):
        load_reader(ckpt_path, device="cpu")

    assert not _UNSAFE_CALLED
    assert calls
    assert all(kw["weights_only"] is True for _, kw in calls)
    assert all(kw["map_location"] == "cpu" for _, kw in calls)
