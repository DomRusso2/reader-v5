"""The same network with the same weights, computed with less memory traffic on an NVIDIA GPU.

More than half of the time of a pass goes into steps between the convolutions: normalisation in float32, activation, casts,
depth pooling. Here each of these groups is one small CUDA kernel, compiled at start-up by the NVRTC that ships with PyTorch.
"""
from __future__ import annotations

import functools
import os
import sys

import torch
import torch.nn as nn

from . import network as net

SOURCE = r"""
typedef unsigned short half_t;
__device__ __forceinline__ float up(half_t h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ half_t down(float f) { half_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }

__device__ __forceinline__ float4 up4(const half_t* p) {
    unsigned long long u = *(const unsigned long long*)p;
    return make_float4(up((half_t)u), up((half_t)(u >> 16)), up((half_t)(u >> 32)), up((half_t)(u >> 48)));
}

// Tensors are (samples, rows, C) and C is a multiple of 4. A thread stays on 4 channels and walks down the rows, `lanes` threads
// share the same channels.
// part: (samples, chunks, C, 2) sums and sums of squares
extern "C" __global__ void moments(const half_t* x, float* part, int rows, int C, int lanes, int steps) {
    __shared__ float4 s[256], q[256];
    int t = threadIdx.x, n = C / 4, c = t % n;
    const half_t* p = x + ((size_t)blockIdx.y * rows) * C + 4 * c;
    float4 a = make_float4(0, 0, 0, 0), b = a;
    int r = blockIdx.x * lanes * steps + t / n;
    for (int k = 0; k < steps && r < rows; ++k, r += lanes) {
        float4 v = up4(p + (size_t)r * C);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        b.x += v.x * v.x; b.y += v.y * v.y; b.z += v.z * v.z; b.w += v.w * v.w;
    }
    s[t] = a; q[t] = b;
    __syncthreads();
    if (t < n) {
        for (int l = 1; l < lanes; ++l) {
            float4 v = s[t + l * n], w = q[t + l * n];
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
            b.x += w.x; b.y += w.y; b.z += w.z; b.w += w.w;
        }
        float* o = part + 2 * (((size_t)blockIdx.y * gridDim.x + blockIdx.x) * C + 4 * c);
        o[0] = a.x; o[1] = b.x; o[2] = a.y; o[3] = b.y; o[4] = a.z; o[5] = b.z; o[6] = a.w; o[7] = b.w;
    }
}

// factor: (samples, C, 2) so that the normalised value is x * factor[0] + factor[1]
extern "C" __global__ void factors(const float* part, const float* weight, const float* bias, float* factor, int chunks, int rows,
                                   int C, int groups, int lanes) {
    __shared__ double s[1024], q[1024];
    int t = threadIdx.x, c = t % C, b = blockIdx.x, size = C / groups;
    double a = 0, d = 0;
    for (int k = t / C; k < chunks; k += lanes) { const float* p = part + 2 * (((size_t)b * chunks + k) * C + c); a += p[0]; d += p[1]; }
    s[t] = a; q[t] = d;
    __syncthreads();
    if (t < C) {
        a = d = 0;
        for (int i = c / size * size, e = i + size; i < e; ++i) for (int l = 0; l < lanes; ++l) { a += s[i + l * C]; d += q[i + l * C]; }
        double n = (double)rows * size, mean = a / n, var = d / n - mean * mean, f = weight[c] / sqrt((var > 0 ? var : 0) + 1e-5);
        factor[2 * (b * C + c)] = (float)f;
        factor[2 * (b * C + c) + 1] = (float)(bias[c] - mean * f);
    }
}

// act: 0 none, 1 SiLU, 2 leaky ReLU (0.01)
__device__ __forceinline__ unsigned long long finish(float v, float f, float g, int act) {
    v = v * f + g;
    if (act == 1) v = v / (1.0f + expf(-v));
    else if (act == 2 && v < 0) v *= 0.01f;
    return down(v);
}

extern "C" __global__ void apply(const half_t* x, half_t* y, const float* factor, int rows, int C, int lanes, int steps, int act) {
    int t = threadIdx.x, n = C / 4, c = 4 * (t % n);
    size_t at = ((size_t)blockIdx.y * rows) * C + c;
    const float* f = factor + 2 * (blockIdx.y * C + c);
    float4 A = *(const float4*)f, B = *(const float4*)(f + 4);
    int r = blockIdx.x * lanes * steps + t / n;
    for (int k = 0; k < steps && r < rows; ++k, r += lanes) {
        float4 v = up4(x + at + (size_t)r * C);
        *(unsigned long long*)(y + at + (size_t)r * C) =
            finish(v.x, A.x, A.y, act) | finish(v.y, A.z, A.w, act) << 16 | finish(v.z, B.x, B.y, act) << 32 | finish(v.w, B.z, B.w, act) << 48;
    }
}

// Convolution over 3 layers. x: (samples, D, pixels, C), w: (M, 3, C), offset: (D, M), y: (samples, D, pixels, M)
// A thread makes one output channel of 4 pixels, so that it reads the weights once for all of them.
extern "C" __global__ void column(const half_t* x, const half_t* w, const float* offset, half_t* y, int pixels, int D, int C, int M) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= pixels / 4 * M) return;
    int m = i % M, p = i / M * 4;
    const half_t* in = x + ((size_t)blockIdx.y * D * pixels + p) * C;
    half_t* o = y + ((size_t)blockIdx.y * D * pixels + p) * M + m;
    const half_t* k = w + (size_t)m * 3 * C;
    size_t dx = (size_t)pixels * C, dy = (size_t)pixels * M;
    float last[4] = {0, 0, 0, 0}, here[4] = {0, 0, 0, 0}, next[4] = {0, 0, 0, 0};       // sums for the layers d - 1, d and d + 1
    for (int d = 0; d <= D; ++d) {
        if (d < D) for (int c = 0; c < C; c += 4) {
            float4 a = up4(k + c), b = up4(k + C + c), e = up4(k + 2 * C + c);
            for (int j = 0; j < 4; ++j) {
                float4 v = up4(in + d * dx + j * C + c);
                next[j] += v.x * a.x + v.y * a.y + v.z * a.z + v.w * a.w;
                here[j] += v.x * b.x + v.y * b.y + v.z * b.z + v.w * b.w;
                last[j] += v.x * e.x + v.y * e.y + v.z * e.z + v.w * e.w;
            }
        }
        for (int j = 0; j < 4; ++j) {
            if (d) o[(d - 1) * dy + j * M] = down(last[j] + offset[(d - 1) * M + m]);
            last[j] = here[j]; here[j] = next[j]; next[j] = 0;
        }
    }
}

// Attention over the layers. x: (samples, D, pixels, C), y: (samples, D, pixels, M), the score of a head is w (heads, M) times y plus bias.
// One thread per pixel and head. out: (samples, pixels, 2 C) weighted sum and maximum; stat: (samples, 2 heads, pixels) mean and variance of the depth
extern "C" __global__ void pool(const half_t* x, const half_t* y, const float* w, const float* bias, half_t* out, float* stat,
                                int pixels, int D, int C, int M, int heads) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= pixels * heads) return;
    int h = i % heads, p = i / heads, b = blockIdx.y, n = C / heads;
    const half_t* ys = y + ((size_t)b * D * pixels + p) * M;
    const half_t* xs = x + ((size_t)b * D * pixels + p) * C + h * n;
    half_t* o = out + ((size_t)b * pixels + p) * 2 * C + h * n;
    size_t dy = (size_t)pixels * M, dx = (size_t)pixels * C;
    float a[32], top = -1e30f, sum = 0, m = 0, v = 0, dz = 2.0f / (D - 1);
    for (int d = 0; d < D; ++d) {
        float s = bias[h];
        for (int c = 0; c < M; c += 4) {
            float4 u = up4(ys + d * dy + c), k = *(const float4*)(w + h * M + c);
            s += u.x * k.x + u.y * k.y + u.z * k.z + u.w * k.w;
        }
        a[d] = s; top = s > top ? s : top;
    }
    for (int d = 0; d < D; ++d) { a[d] = expf(a[d] - top); sum += a[d]; }
    for (int d = 0; d < D; ++d) { a[d] /= sum; m += a[d] * (d * dz - 1); }
    for (int d = 0; d < D; ++d) { float e = d * dz - 1 - m; v += a[d] * e * e; }
    for (int c = 0; c < n; ++c) {
        float s = 0, u = -1e30f;
        for (int d = 0; d < D; ++d) { float k = up(xs[d * dx + c]); s += a[d] * k; u = k > u ? k : u; }
        o[c] = down(s); o[C + c] = down(u);
    }
    stat[((size_t)b * 2 * heads + h) * pixels + p] = m;
    stat[((size_t)b * 2 * heads + heads + h) * pixels + p] = v;
}

// linear interpolation between layers, dz: (samples, pixels)
extern "C" __global__ void refocus(const float* x, const float* dz, half_t* y, int pixels, int D, int out) {
    int p = threadIdx.x + blockIdx.x * blockDim.x, b = blockIdx.y;
    if (p >= pixels) return;
    const float* in = x + (size_t)b * D * pixels + p;
    half_t* o = y + (size_t)b * out * pixels + p;
    float shift = dz[(size_t)b * pixels + p] + 0.5f * (D - 1) - 0.5f * (out - 1);
    for (int k = 0; k < out; ++k) {
        float z = fminf(fmaxf(k + shift, 0.0f), D - 1.0f);
        int i = (int)z, j = i + 1 < D ? i + 1 : i;
        float f = z - i;
        o[(size_t)k * pixels] = down(in[(size_t)i * pixels] * (1 - f) + in[(size_t)j * pixels] * f);
    }
}
"""


def compile_kernels():
    set_home = "torch.utils.cpp_extension" not in sys.modules and "CUDA_HOME" not in os.environ
    if set_home:
        os.environ["CUDA_HOME"] = sys.prefix      # PyTorch asks for it to find headers, none are needed here
    try:
        from torch.cuda._utils import _cuda_load_module, _nvrtc_compile

        return _cuda_load_module(_nvrtc_compile(SOURCE, "moments")[0])
    finally:
        if set_home:
            os.environ.pop("CUDA_HOME", None)


class Norm(nn.Module):
    """Group or instance normalisation together with the activation that follows it."""

    def __init__(self, k, old: nn.Module, act: int, inplace: bool):
        super().__init__()
        self.k, self.act, self.inplace = k, act, inplace
        self.c = old.weight.numel()
        self.groups = getattr(old, "num_groups", self.c)
        self.weight, self.bias = old.weight, old.bias
        self.lanes = max(1, 1024 // self.c)      # 256 threads, 4 channels each

    def forward(self, x):
        b, c, lanes = x.shape[0], self.c, self.lanes
        x = x.to(torch.float16).contiguous(memory_format=torch.channels_last_3d if x.ndim == 5 else torch.channels_last)
        rows = x[0, 0].numel()
        steps = max(16, -(-rows // (lanes * 256)))
        chunks = -(-rows // (lanes * steps))
        part = torch.empty(b, chunks, c, 2, device=x.device)
        factor = torch.empty(b, c, 2, device=x.device)
        block = (lanes * c // 4, 1, 1)
        self.k.moments((chunks, b, 1), block, [x, part, rows, c, lanes, steps])
        self.k.factors((b, 1, 1), (c, 1, 1), [part, self.weight, self.bias, factor, chunks, rows, c, self.groups, 1])
        y = x if self.inplace else torch.empty_like(x)
        self.k.apply((chunks, b, 1), block, [x, y, factor, rows, c, lanes, steps, self.act])
        return y


def _pool(k, x, y, score: nn.Conv3d):
    """Every head scores the layers from y and picks its share of the channels of x."""
    b, c, d, h, w = x.shape
    heads, m = score.weight.shape[:2]
    out = torch.empty(b, 2 * c, h, w, dtype=torch.float16, device=x.device, memory_format=torch.channels_last)
    stat = torch.empty(b, 2 * heads, h, w, device=x.device)
    k.pool((-(-h * w * heads // 256), b, 1), (256, 1, 1), [x, y, score.weight, score.bias, out, stat, h * w, d, c, m, heads])
    return out, stat


class Pool(nn.Module):
    """DepthPool with few kernels: the depth coordinates become a constant per layer instead of two more channels."""

    def __init__(self, k, old: net.DepthPool):
        super().__init__()
        self.k, self.proj, self.stats = k, old.proj, old.stats
        first, self.norm, _, self.score = old.attn_conv
        w = first.weight.float()[..., 0, 0]                                # (M, C + 2, 3)
        self.last = w[:, -2:]
        self.register_buffer("weight", w[:, :-2].transpose(1, 2).half().contiguous(), persistent=False)
        self.score.float().to(memory_format=torch.contiguous_format)
        self.offset = {}

    def forward(self, x):
        b, c, d, h, w = x.shape
        if d not in self.offset:
            z = torch.linspace(-1, 1, d, device=x.device)
            with torch.autocast("cuda", enabled=False):
                self.offset[d] = nn.functional.conv1d(torch.stack([z, z * z])[None], self.last, padding=1)[0].T.contiguous()
        x = x.contiguous(memory_format=torch.channels_last_3d)
        m = len(self.weight)
        assert h * w % 4 == 0
        y = torch.empty(b, m, d, h, w, dtype=torch.float16, device=x.device, memory_format=torch.channels_last_3d)
        self.k.column((-(-h * w // 4 * m // 256), b, 1), (256, 1, 1), [x, self.weight, self.offset[d], y, h * w, d, c, m])
        out, stat = _pool(self.k, x, self.norm(y), self.score)
        return self.proj(out) + self.stats(net.depth_stats(*stat.chunk(2, 1)).to(x.dtype))


class Fusion(nn.Module):
    """The depth fusion of the planar reader, which is a depth pool with one head."""

    def __init__(self, k, old: net._DepthFusion):
        super().__init__()
        self.k, self.features, self.score = k, old.features, old.attention_logits.float().to(memory_format=torch.contiguous_format)

    def forward(self, x):
        f = self.features(x)
        return _pool(self.k, f, f, self.score)[0]


class Focus(nn.Module):
    """AutoFocus that only interpolates along the depth, the one direction in which it moves anything."""

    def __init__(self, k, old: net.AutoFocus):
        super().__init__()
        self.k, self.old = k, old

    def offset_and_side(self, x):
        return self.old.offset_and_side(x)

    def forward(self, x):
        dz, side = self.old.offset_and_side(x)
        b, _, d, h, w = x.shape
        y = torch.empty(b, 1, self.old.d_out, h, w, dtype=torch.float16, device=x.device)
        self.k.refocus((-(-h * w // 256), b, 1), (256, 1, 1), [x.float().contiguous(), dz.float().contiguous(), y, h * w, d, self.old.d_out])
        return y, dz, side


NORMS, CONVS = (nn.GroupNorm, nn.InstanceNorm2d, nn.InstanceNorm3d), (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)


WHOLE = {net.DepthPool: Pool, net._DepthFusion: Fusion, net.AutoFocus: Focus}


def _swap(k, m: nn.Module) -> None:
    names = list(m._modules)
    for i, name in enumerate(names):
        child = m._modules[name]
        if isinstance(child, NORMS):
            after = m._modules[names[i + 1]] if i + 1 < len(names) else None
            act = 1 if isinstance(after, nn.SiLU) else 2 if isinstance(after, nn.LeakyReLU) else 0
            if act:
                m._modules[names[i + 1]] = nn.Identity()
            m._modules[name] = Norm(k, child, act, inplace=i > 0 and isinstance(m._modules[names[i - 1]], CONVS))
        elif isinstance(child, CONVS):
            child.to(dtype=torch.float16, memory_format=torch.channels_last_3d if isinstance(child, nn.Conv3d) else torch.channels_last)
        else:
            _swap(k, child)
            if type(child) in WHOLE:
                m._modules[name] = WHOLE[type(child)](k, child)


def accelerate(model: net.ReaderV5) -> net.ReaderV5:
    """Changes the model in place. It then only reads, cannot be trained, and must stay on the GPU it is on."""
    _swap(compile_kernels(), model)
    for name in ("forward", "side"):
        fn = getattr(model, name)

        @functools.wraps(fn)
        def wrapped(*args, _fn=fn, **kwargs):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                return _fn(*args, **kwargs)

        setattr(model, name, wrapped)
    return model
