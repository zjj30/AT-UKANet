"""Drop-in encoder stage operators that can replace ATConvLayer at stage 3.

These follow recent top-venue inductive biases (large/multi-scale depthwise
kernels, deformable sampling) while keeping the same double-conv width pattern
as ConvLayer / ATConvLayer: in_ch -> out_ch -> out_ch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d


class _DWConvBNAct(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=kernel_size, padding=padding,
            dilation=dilation, groups=channels, bias=False,
        )
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.dw(x)))


class InceptionMixBlock(nn.Module):
    """InceptionNeXt-style (CVPR'24) banded depthwise mixer inside a double block.

    Token mixer: channel split into square DW 3x3 + band 1xk + band kx1 + identity,
    then pointwise fuse. Two stacked mixers with a 1x1 projection when in!=out.
    """

    def __init__(self, in_ch: int, out_ch: int, band_k: int = 11):
        super().__init__()
        self.proj_in = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.mix1 = _InceptionTokenMixer(out_ch, band_k)
        self.mix2 = _InceptionTokenMixer(out_ch, band_k)
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x = self.mix1(x)
        x = self.mix2(x)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class _InceptionTokenMixer(nn.Module):
    def __init__(self, channels: int, band_k: int = 11):
        super().__init__()
        # Split channels into 4 groups (last may absorb remainder).
        g = channels // 4
        self.split = (g, g, g, channels - 3 * g)
        c1, c2, c3, c4 = self.split
        self.dw_square = nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False) if c1 else None
        pad = band_k // 2
        self.dw_h = nn.Conv2d(c2, c2, (1, band_k), padding=(0, pad), groups=c2, bias=False) if c2 else None
        self.dw_v = nn.Conv2d(c3, c3, (band_k, 1), padding=(pad, 0), groups=c3, bias=False) if c3 else None
        # c4 identity
        self.pw = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = torch.split(x, self.split, dim=1)
        outs = []
        if self.dw_square is not None:
            outs.append(self.dw_square(xs[0]))
        if self.dw_h is not None:
            outs.append(self.dw_h(xs[1]))
        if self.dw_v is not None:
            outs.append(self.dw_v(xs[2]))
        outs.append(xs[-1])
        y = torch.cat(outs, dim=1)
        y = self.bn(y)
        return x + self.pw(y)


class LargeKernelDWBlock(nn.Module):
    """ConvNeXt-style large depthwise kernel double block (k=7)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            _DWConvBNAct(out_ch, kernel_size),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            _DWConvBNAct(out_ch, kernel_size),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x + self.block1(x)
        x = x + self.block2(x)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class MultiScaleDilatedDWBlock(nn.Module):
    """Parallel dilated DW branches (rates 1/2/3) + residual fuse.

    Aligns with the CVC finding that dilated local context helped (V_DIL),
    but uses a standard multi-rate design instead of ATConv dynamic kernels.
    """

    def __init__(self, in_ch: int, out_ch: int, rates=(1, 2, 3)):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        branch_ch = max(out_ch // len(rates), 8)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_ch, branch_ch, 1, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_ch, branch_ch, 3, padding=r, dilation=r,
                          groups=branch_ch, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * len(rates), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.zeros(1))
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        y = torch.cat([b(x) for b in self.branches], dim=1)
        x = x + self.alpha * self.fuse(y)
        x = self.refine(x)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class _DeformUnit(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.offset = nn.Conv2d(channels, 2 * 3 * 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.deform = DeformConv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        off = self.offset(x)
        return self.act(self.bn(self.deform(x, off)))


class DeformableConvBlock(nn.Module):
    """DCNv2-style deformable sampling double block for irregular polyp shapes."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.d1 = _DeformUnit(out_ch)
        self.d2 = _DeformUnit(out_ch)
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.d1(x)
        x = self.d2(x)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class _CondConv2d(nn.Module):
    """Lightweight CondConv / dynamic expert mixture (ICLR CondConv / DyConv family).

    Closer than ATConv to classic dynamic convolution: K static kernels mixed by
    an input-conditioned softmax attention over GAP features.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, num_experts: int = 4):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.k = kernel_size
        self.n = num_experts
        self.padding = kernel_size // 2
        self.weight = nn.Parameter(
            torch.randn(num_experts, out_ch, in_ch, kernel_size, kernel_size) * 0.02
        )
        self.bias = nn.Parameter(torch.zeros(num_experts, out_ch))
        self.route = nn.Linear(in_ch, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        logits = self.route(F.adaptive_avg_pool2d(x, 1).flatten(1))
        attn = torch.softmax(logits, dim=1)  # (B, N)
        w = torch.einsum('bn,noidk->boidk', attn, self.weight)
        bias = torch.einsum('bn,no->bo', attn, self.bias)
        outs = [
            F.conv2d(x[i:i + 1], w[i], bias=bias[i], padding=self.padding)
            for i in range(b)
        ]
        return torch.cat(outs, dim=0)


class CondConvBlock(nn.Module):
    """Double CondConv block as an ATConv replacement (dynamic-kernel family)."""

    def __init__(self, in_ch: int, out_ch: int, num_experts: int = 4):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        # First unit maps in->out via proj then CondConv on out channels.
        self.c1 = _CondConv2d(out_ch, out_ch, 3, num_experts)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.c2 = _CondConv2d(out_ch, out_ch, 3, num_experts)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = F.relu(self.bn1(self.c1(x)), inplace=True)
        x = F.relu(self.bn2(self.c2(x)), inplace=True)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class MixKernelDWBlock(nn.Module):
    """MixConv-style grouped multi-kernel depthwise (k=3/5/7)."""

    def __init__(self, in_ch: int, out_ch: int, kernels=(3, 5, 7)):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.kernels = kernels
        n = len(kernels)
        base = out_ch // n
        sizes = [base] * (n - 1) + [out_ch - base * (n - 1)]
        self.sizes = sizes
        self.dws = nn.ModuleList([
            nn.Conv2d(s, s, k, padding=k // 2, groups=s, bias=False)
            for s, k in zip(sizes, kernels)
        ])
        self.bn = nn.BatchNorm2d(out_ch)
        self.pw = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        parts = torch.split(x, self.sizes, dim=1)
        y = torch.cat([dw(p) for dw, p in zip(self.dws, parts)], dim=1)
        y = F.relu(self.bn(y), inplace=True)
        x = x + self.pw(y)
        x = self.refine(x)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class VANStyleBlock(nn.Module):
    """VAN-like large DW then dilated DW (sequential large receptive field)."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 7, dil: int = 3):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.large = _DWConvBNAct(out_ch, k)
        self.dilated = _DWConvBNAct(out_ch, 3, dilation=dil)
        self.pw = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            _DWConvBNAct(out_ch, k),
            _DWConvBNAct(out_ch, 3, dilation=dil),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        y = self.pw(self.dilated(self.large(x)))
        x = x + y
        x = x + self.block2(x)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class AxialStripBlock(nn.Module):
    """Factorized axial / strip convolutions (1xk + kx1) for elongated polyps."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 21):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        pad = k // 2
        self.h = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, (1, k), padding=(0, pad), groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.v = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, (k, 1), padding=(pad, 0), groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.local = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.last_ctx_vec = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x + self.pw(self.v(self.h(x)))
        x = self.local(x)
        self.last_ctx_vec = None
        return x

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


class PartialConvBlock(nn.Module):
    """FasterNet-style partial convolution: cheap spatial mix on a channel subset."""

    def __init__(self, in_ch: int, out_ch: int, n_div: int = 4):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.dim_conv = max(out_ch // n_div, 1)
        self.spatial = nn.Conv2d(
            self.dim_conv, self.dim_conv, 3, padding=1, bias=False
        )
        self.mlp1 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.last_ctx_vec = None

    def _partial(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.dim_conv, x.shape[1] - self.dim_conv], dim=1)
        x1 = self.spatial(x1)
        return torch.cat([x1, x2], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x + self.mlp1(self._partial(x))
        x = x + self.mlp2(self._partial(x))
        self.last_ctx_vec = None
        return F.relu(x, inplace=True)

    def get_last_context(self):
        return self.last_ctx_vec

    def update_epoch(self, epoch):
        self.epoch = epoch


def build_encoder_op(kind: str, in_ch: int, out_ch: int) -> nn.Module:
    kind = (kind or 'atconv').lower()
    if kind in ('incept', 'inception'):
        return InceptionMixBlock(in_ch, out_ch)
    if kind in ('lk7', 'large_kernel'):
        return LargeKernelDWBlock(in_ch, out_ch, kernel_size=7)
    if kind in ('msdil', 'ms_dilated'):
        return MultiScaleDilatedDWBlock(in_ch, out_ch)
    if kind in ('deform', 'dcn'):
        return DeformableConvBlock(in_ch, out_ch)
    if kind in ('cond', 'condconv', 'dyconv'):
        return CondConvBlock(in_ch, out_ch)
    if kind in ('mix', 'mixconv'):
        return MixKernelDWBlock(in_ch, out_ch)
    if kind in ('van', 'van_style'):
        return VANStyleBlock(in_ch, out_ch)
    if kind in ('axial', 'strip'):
        return AxialStripBlock(in_ch, out_ch)
    if kind in ('partial', 'pconv', 'fasternet'):
        return PartialConvBlock(in_ch, out_ch)
    raise KeyError(f'Unknown encoder_op kind: {kind}')
