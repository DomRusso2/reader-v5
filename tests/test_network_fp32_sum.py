"""Branch logits are summed in fp32."""
import torch
import torch.nn as nn

from reader_v5.network import LAYERS, ReaderV5


class Fixed(nn.Module):
    def __init__(self, *out):
        super().__init__()
        self.out = out

    def forward(self, x):
        return self.out if len(self.out) > 1 else self.out[0]


def test_16_bit_branches_are_summed_in_fp32():
    g = torch.Generator().manual_seed(0)
    ink_v, ink_p, dz_v, dz_p = (3 * torch.randn(1, 1, 32, 32, generator=g).to(torch.bfloat16) for _ in range(4))
    model = ReaderV5.__new__(ReaderV5)
    nn.Module.__init__(model)
    model.w_volumetric, model.w_plain = 0.8, 0.55
    x = torch.zeros(1, 1, LAYERS, 32, 32)
    model.focus_volumetric, model.volumetric = Fixed(x, dz_v, None), Fixed(ink_v)
    model.focus_planar, model.planar = Fixed(x, dz_p, None), Fixed(ink_p)

    ink, dz = model(x)

    assert ink.dtype == dz.dtype == torch.float32
    v = 0.55 * ink_v.float() + 0.45 * ink_v.float()
    assert torch.equal(ink, 0.8 * v + (1 - 0.8) * ink_p.float())
    assert torch.equal(dz, 0.5 * (dz_v.float() + dz_p.float()))
