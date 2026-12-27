"""The Reader V5 network: a 3D reader (80%) and a planar reader (20%), each behind its own auto-focus.

Input is a stack of 21 layers along the surface normal, with the surface on the middle layer.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LAYERS = 21


def _norm(c: int, groups: int = 16) -> nn.GroupNorm:
    g = min(groups, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


# --------------------------------------------------------------------------- auto-focus


class AutoFocus(nn.Module):
    """Finds how far the sheet lies above or below the mesh and resamples the layers onto it.

    The offset is predicted on a coarse grid (one value per 16 px) and upsampled smoothly, so the
    corrected surface stays smooth. The same features also tell which side of the papyrus faces up.
    """

    def __init__(self, d_out: int, max_shift: float = 5.5):
        super().__init__()
        self.d_out, self.max_shift, self.reach = d_out, max_shift, 6
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, (3, 5, 5), (1, 2, 2), (1, 2, 2), bias=False), nn.GroupNorm(4, 16), nn.SiLU(inplace=True),
            nn.Conv3d(16, 32, 3, (1, 2, 2), 1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(inplace=True),
            nn.Conv3d(32, 48, 3, (1, 2, 2), 1, bias=False), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
            nn.Conv3d(48, 64, 3, (1, 2, 2), 1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(inplace=True),
        )
        c = 64
        self.pos_proj = nn.Conv3d(c + 2, c, 1, bias=False)
        self.block1 = nn.Sequential(
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 1, 1), bias=False), nn.GroupNorm(8, c), nn.SiLU(inplace=True),
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 1, 1), bias=False), nn.GroupNorm(8, c),
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 2, 2), dilation=(1, 2, 2), bias=False), nn.GroupNorm(8, c), nn.SiLU(inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False), nn.GroupNorm(8, c),
        )
        self.act = nn.SiLU(inplace=True)
        self.depth_logits = nn.Conv3d(c, 1, 3, padding=1)
        self.log_prior_sigma = nn.Parameter(torch.tensor(1.5))
        self.dz_refine = nn.Sequential(
            nn.Conv2d(c + 1, 32, 3, padding=1, bias=False), nn.GroupNorm(4, 32), nn.SiLU(inplace=True), nn.Conv2d(32, 1, 3, padding=1)
        )
        self.pol_head = nn.Sequential(
            nn.Conv3d(c, 32, 3, 2, 1, bias=False), nn.GroupNorm(4, 32), nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool3d((5, 1, 1)), nn.Flatten(), nn.Linear(160, 1),
        )
        half = LAYERS // 2
        self.register_buffer("z_in", torch.linspace(-half, half, LAYERS), persistent=False)
        self.register_buffer("z_out", torch.linspace(-0.5 * (d_out - 1), 0.5 * (d_out - 1), d_out), persistent=False)

    def offset_and_side(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Offset map in layers (B, 1, H, W) and the logit for 'the recto faces up' (B,)."""
        f = self.stem(x)
        b, _, d, h, w = f.shape
        z = (self.z_in.to(f.dtype) / (LAYERS // 2)).view(1, 1, d, 1, 1)
        f = self.pos_proj(torch.cat([f, torch.cat([z, z * z], 1).expand(b, 2, d, h, w)], 1))
        f = self.act(f + self.block1(f))
        f = self.act(f + self.block2(f))
        mid, r = d // 2, self.reach
        near = f[:, :, mid - r : mid + r + 1]
        score = self.depth_logits(near).squeeze(1)
        zr = self.z_in[mid - r : mid + r + 1].to(score.dtype).view(1, -1, 1, 1)
        sigma = torch.exp(self.log_prior_sigma).clamp(1.5, 14.0).to(score.dtype)
        p = F.softmax(score - 0.5 * (zr / sigma) ** 2, dim=1)
        soft = (p * zr).sum(1, keepdim=True)
        low = soft + 2.5 * torch.tanh(self.dz_refine(torch.cat([(near * p.unsqueeze(1)).sum(2), soft], 1)))
        low = self.max_shift * torch.tanh(low / self.max_shift)
        dz = F.interpolate(low.float(), size=x.shape[-2:], mode="bicubic", align_corners=False)
        return dz.clamp(-self.max_shift, self.max_shift).to(x.dtype), self.pol_head(f).squeeze(-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dz, side = self.offset_and_side(x)
        b, _, d, h, w = x.shape
        gx = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(b, self.d_out, h, w)
        gy = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(b, self.d_out, h, w)
        gz = ((self.z_out.view(1, -1, 1, 1) + dz.float()) / (0.5 * (d - 1))).clamp(-1, 1)
        y = F.grid_sample(x.float(), torch.stack([gx, gy, gz], -1), mode="bilinear", padding_mode="border", align_corners=True)
        return y.to(x.dtype), dz, side


# --------------------------------------------------------------------------- 3D reader


class _Res3D(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            _norm(c), nn.SiLU(inplace=True), nn.Conv3d(c, c, 3, padding=1, bias=False),
            _norm(c), nn.SiLU(inplace=True), nn.Identity(), nn.Conv3d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.net(x).add_(x)


class _Res2D(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            _norm(c), nn.SiLU(inplace=True), nn.Conv2d(c, c, 3, padding=1, bias=False),
            _norm(c), nn.SiLU(inplace=True), nn.Identity(), nn.Conv2d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.net(x).add_(x)


class _Wide2D(nn.Module):
    """7x7 depthwise block (ConvNeXt style)."""

    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = _norm(c)
        self.pw1 = nn.Conv2d(c, 3 * c, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(3 * c, c, 1)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 1e-2))

    def forward(self, x):
        return x + self.gamma * self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


def depth_stats(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Mean and variance of the chosen depth, its roughness and its slope."""
    r = (m - F.avg_pool2d(m, 5, 1, 2)).abs()
    dx = F.pad(m[..., 1:] - m[..., :-1], (0, 1, 0, 0))
    dy = F.pad(m[:, :, 1:] - m[:, :, :-1], (0, 0, 0, 1))
    return torch.cat([m, v, r, torch.sqrt(dx * dx + dy * dy + 1e-6)], 1)


class DepthPool(nn.Module):
    """Turns a 3D feature map into a 2D one: four attention heads choose the layers, instead of averaging them."""

    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        mid, t = max(16, c // 2), 4 * heads
        self.attn_conv = nn.Sequential(
            nn.Conv3d(c + 2, mid, (3, 1, 1), padding=(1, 0, 0), bias=False), _norm(mid), nn.SiLU(inplace=True), nn.Conv3d(mid, heads, 1)
        )
        self.proj = nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), _norm(c), nn.SiLU(inplace=True))
        self.stats = nn.Sequential(nn.Conv2d(t, t, 3, padding=1, bias=False), _norm(t, 4), nn.SiLU(inplace=True), nn.Conv2d(t, c, 1))

    def forward(self, x):
        b, c, d, h, w = x.shape
        z = torch.linspace(-1, 1, d, device=x.device, dtype=torch.float32).view(1, 1, d, 1, 1)
        zc = z.to(x.dtype).expand(b, 1, d, h, w)
        a = torch.softmax(self.attn_conv(torch.cat([x, zc, zc * zc], 1)).float(), dim=2)
        picked = (x.view(b, self.heads, c // self.heads, d, h, w) * a.to(x.dtype).unsqueeze(2)).sum(3).reshape(b, c, h, w)
        out = self.proj(torch.cat([picked, x.max(2).values], 1))
        m = (a * z).sum(2)
        v = (a * (z - m.unsqueeze(2)) ** 2).sum(2)
        return out + self.stats(depth_stats(m, v).to(x.dtype))


class _Up2D(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int, blocks: int = 2, wide: bool = False):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(c_in + c_skip, c_out, 1, bias=False), _norm(c_out), nn.SiLU(inplace=True))
        self.blocks = nn.Sequential(*[(_Wide2D if wide else _Res2D)(c_out) for _ in range(blocks)])

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.blocks(self.fuse(torch.cat([x, skip], 1)))


class VolumetricReader(nn.Module):
    """3D encoder over 16 layers, depth pooling at every scale, 2D decoder back to full resolution."""

    def __init__(self, widths: tuple[int, ...] = (16, 48, 96, 256, 384, 512)):
        super().__init__()
        c1, c2, c3, c4, c5, c6 = widths
        self.stem3d = nn.Sequential(nn.Conv3d(1, c1, 3, padding=1, bias=False), _norm(c1), nn.SiLU(inplace=True))
        self.down2 = nn.Conv3d(c1, c2, 3, 2, 1, bias=False)
        self.enc2 = nn.Sequential(*[_Res3D(c2) for _ in range(3)])
        self.down3 = nn.Sequential(_norm(c2), nn.SiLU(inplace=True), nn.Conv3d(c2, c3, 3, 2, 1, bias=False))
        self.enc3 = nn.Sequential(*[_Res3D(c3) for _ in range(4)])
        self.down4 = nn.Sequential(_norm(c3), nn.SiLU(inplace=True), nn.Conv3d(c3, c4, 3, 2, 1, bias=False))
        self.enc4 = nn.Sequential(*[_Res3D(c4) for _ in range(4)])
        self.down5 = nn.Sequential(_norm(c4), nn.SiLU(inplace=True), nn.Conv3d(c4, c5, (2, 3, 3), 2, (0, 1, 1), bias=False))
        self.zpool1, self.zpool2, self.zpool3, self.zpool4 = (DepthPool(c) for c in (c1, c2, c3, c4))
        self.enc5_2d = nn.Sequential(_Wide2D(c5), _Wide2D(c5))
        self.down6 = nn.Sequential(nn.Conv2d(c5, c6, 3, 2, 1, bias=False), _norm(c6), nn.SiLU(inplace=True))
        self.dec5 = _Up2D(c6, c5, c5, wide=True)
        self.dec4 = _Up2D(c5, c4, c4)
        self.dec3 = _Up2D(c4, c3, c3)
        self.dec2 = _Up2D(c3, c2, c2)
        out = max(24, c1)
        self.dec1 = _Up2D(c2, c1, out, blocks=1)
        self.head = nn.Sequential(_norm(out), nn.SiLU(inplace=True), nn.Conv2d(out, 1, 1))

    def forward(self, x):
        f1 = self.stem3d(x)
        f2 = self.enc2(self.down2(f1))
        f1 = self.zpool1(f1)        # pooled early, so that the large 3D map does not stay in memory
        f3 = self.enc3(self.down3(f2))
        f4 = self.enc4(self.down4(f3))
        s5 = self.enc5_2d(self.down5(f4).squeeze(2))
        y = self.dec5(self.down6(s5), s5)
        y = self.dec4(y, self.zpool4(f4))
        y = self.dec3(y, self.zpool3(f3))
        y = self.dec2(y, self.zpool2(f2))
        return self.head(self.dec1(y, f1))


# --------------------------------------------------------------------------- planar reader (the Reader V3 architecture)


class _Conv2D(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, bias: bool = True, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride, k // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(c_out, eps=1e-5, affine=True)
        self.nonlin = nn.LeakyReLU(0.01, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.nonlin(self.norm(self.conv(x)))


class _Convs(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.convs = nn.ModuleList([_Conv2D(c_in, c_out)])

    def forward(self, x):
        return self.convs[0](x)


class _Basic2D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = _Conv2D(c_in, c_out, stride=stride)
        self.conv2 = _Conv2D(c_out, c_out, act=False)
        self.nonlin2 = nn.LeakyReLU(0.01, inplace=True)
        skip: list[nn.Module] = [nn.AvgPool2d(stride, stride, count_include_pad=False)] if stride != 1 else []
        if c_in != c_out:
            skip.append(_Conv2D(c_in, c_out, k=1, bias=False, act=False))
        self.skip = nn.Sequential(*skip) if skip else nn.Identity()

    def forward(self, x):
        return self.nonlin2(self.conv2(self.conv1(x)) + self.skip(x))


class _Stage2D(nn.Module):
    def __init__(self, c_in: int, c_out: int, n: int, stride: int):
        super().__init__()
        self.blocks = nn.Sequential(_Basic2D(c_in, c_out, stride), *[_Basic2D(c_out, c_out) for _ in range(n - 1)])

    def forward(self, x):
        return self.blocks(x)


class _Encoder2D(nn.Module):
    def __init__(self, f: tuple[int, ...]):
        super().__init__()
        self.stem = _Convs(32, f[0])
        prev = (f[0],) + f[:-1]
        self.stages = nn.ModuleList([_Stage2D(a, b, n, s) for a, b, n, s in zip(prev, f, (1, 3, 4, 6, 6, 6), (1, 2, 2, 2, 2, 2))])

    def forward(self, x):
        x, skips = self.stem(x), []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class _Decoder2D(nn.Module):
    def __init__(self, f: tuple[int, ...]):
        super().__init__()
        pairs = [(f[-s], f[-s - 1]) for s in range(1, len(f))]
        self.transpconvs = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2) for a, b in pairs])
        self.stages = nn.ModuleList([_Convs(2 * b, b) for _, b in pairs])

    def forward(self, skips):
        x = skips[-1]
        for i, (up, stage) in enumerate(zip(self.transpconvs, self.stages)):
            x = stage(torch.cat([up(x), skips[-i - 2]], 1))
        return x


class _UNet2D(nn.Module):
    def __init__(self):
        super().__init__()
        f = (32, 64, 128, 256, 320, 320)
        self.shared_encoder, self.shared_decoder = _Encoder2D(f), _Decoder2D(f)
        self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(f[0], 1, 1)})

    def forward(self, x):
        return self.task_heads["ink"](self.shared_decoder(self.shared_encoder(x)))


class _DepthFusion(nn.Module):
    def __init__(self, c: int = 16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, eps=1e-5, affine=True), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, eps=1e-5, affine=True), nn.LeakyReLU(0.01, inplace=True),
        )
        self.attention_logits = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        f = self.features(x)
        a = torch.softmax(self.attention_logits(f).float(), dim=2)
        return torch.cat([(f * a.to(f.dtype)).sum(2), f.amax(2)], 1)


class PlanarReader(nn.Module):
    """Shallow 3D stem and a residual 2D U-Net over 17 layers."""

    def __init__(self):
        super().__init__()
        self.depth_fusion = _DepthFusion()
        self.network = _UNet2D()

    def forward(self, x):
        return self.network(self.depth_fusion(x))


# --------------------------------------------------------------------------- Reader V5


class ReaderV5(nn.Module):
    """Mixes the two readers in logit space. The 3D reader reads twice: the plain layers and the auto-focused ones."""

    def __init__(self, w_volumetric: float = 0.8, w_plain: float = 0.55):
        super().__init__()
        self.w_volumetric, self.w_plain = w_volumetric, w_plain
        self.volumetric, self.focus_volumetric = VolumetricReader(), AutoFocus(16)
        self.planar, self.focus_planar = PlanarReader(), AutoFocus(17)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 1, 21, H, W), normalised, H and W multiples of 32. Returns ink logits and the focus offset in layers."""
        if x.shape[2] != LAYERS:
            raise ValueError(f"Reader V5 needs {LAYERS} layers, got {x.shape[2]}")
        focused, dz_p, _ = self.focus_planar(x)
        planar = self.planar(focused)       # first, because its 17 layers need the largest blocks of memory: PyTorch reuses them for the 16 layers below
        focused, dz_v, _ = self.focus_volumetric(x)
        v = self.w_plain * self.volumetric(x[:, :, 2:18]) + (1 - self.w_plain) * self.volumetric(focused)
        ink = self.w_volumetric * v + (1 - self.w_volumetric) * planar
        return ink, 0.5 * (dz_v + dz_p)

    def side(self, x: torch.Tensor) -> torch.Tensor:
        """Logit for 'the recto faces up' for each patch."""
        return 0.5 * (self.focus_volumetric.offset_and_side(x)[1].float() + self.focus_planar.offset_and_side(x)[1].float())


def load_reader(path: str | Path, device: str = "cuda", fast: bool = False) -> ReaderV5:
    """Load a checkpoint. fast=True swaps in the fused CUDA kernels where they run: the same readings sooner, but the model can no longer be trained."""
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if ck.get("format") != "reader-v5":
        raise ValueError(f"{path} is not a Reader V5 checkpoint")

    def build() -> ReaderV5:
        m = ReaderV5(ck["w_volumetric"], ck["w_plain"])
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.float().eval().to(device)

    model = build()
    if (
        fast
        and str(device).startswith("cuda")
        and not torch.version.hip
        and torch.cuda.get_device_properties(device).major >= 7
        and torch.device(device).index in (None, torch.cuda.current_device())
    ):
        from .fast import accelerate

        try:
            accelerate(model)
        except Exception as e:      # an older PyTorch or no NVRTC: the plain network reads the same, only slower
            print(f"reading without the faster kernels ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''})")
            model = build()
    return model
