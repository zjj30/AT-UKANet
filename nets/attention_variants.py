"""
CASA 注意力机制（Channel & Spatial Attention）的改进变体
专门针对 UKAN / AT-UKanNet 的全局特征捕捉弱点设计。

实现上基于 CBAM 风格的通道注意力 + 空间注意力，但在命名与论文描述中统一称为
CASA（Channel and Spatial Attention），其中推荐的主方案为**并行 CASA**。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== 基础组件 ====================

class LightweightChannelAttention(nn.Module):
    """轻量级通道注意力 (CASA / CBAM 风格)"""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x)) #全局平均池化 得到通道重要性权重
        max_out = self.fc(self.max_pool(x)) #全局最大池化 得到通道重要性权重
        return self.sigmoid(avg_out + max_out)


class LightweightSpatialAttention(nn.Module):
    """轻量级空间注意力 (CASA / CBAM 风格)"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))


# ==================== 方案 0: 基线（串联 CASA） ====================

class SerialCASABlock(nn.Module):
    """
    方案0: 串联 CASA (基线)
    CA → SA 串联
    """
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = LightweightChannelAttention(in_channels, reduction)
        self.sa = LightweightSpatialAttention(kernel_size)

    def forward(self, x):
        channel_refined = x * self.ca(x)  # 先通道注意力
        return channel_refined * self.sa(channel_refined)  # 再空间注意力



# ==================== 方案 1: 并行 CASA ====================

class ParallelCASABlock(nn.Module):
    """
    方案2: 并行 CASA
    CA 和 SA 并行计算，避免信息损失
    """
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = LightweightChannelAttention(in_channels, reduction)
        self.sa = LightweightSpatialAttention(kernel_size)

    def forward(self, x):
        # 两个分支都从原始输入计算权重，然后只对输入施加一次调制：
        # y = x * M_c(x) * M_s(x)
        channel_mask = self.ca(x)
        spatial_mask = self.sa(x)
        return x * channel_mask * spatial_mask


class ATConvConditionedGate(nn.Module):
    """Bottleneck gate conditioned on ATConv context (model-search VA / VAB).

    Channel gates come from the encoder-stage ATConv context vector; spatial
    gates remain a light CBAM-style map on the bottleneck feature. A learnable
    residual scale starts at zero so the block is initially near-identity.
    """

    def __init__(self, feature_channels: int, context_channels: int, reduction: int = 16,
                 kernel_size: int = 7):
        super().__init__()
        hidden = max(feature_channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.Linear(context_channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, feature_channels, bias=False),
            nn.Sigmoid(),
        )
        self.spatial = LightweightSpatialAttention(kernel_size)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, ctx_vec: torch.Tensor) -> torch.Tensor:
        if ctx_vec is None:
            raise RuntimeError('ATConvConditionedGate requires an ATConv context vector')
        if ctx_vec.dim() != 2:
            raise RuntimeError(f'ctx_vec must be (B, C), got {tuple(ctx_vec.shape)}')
        gate_c = self.channel_mlp(ctx_vec).unsqueeze(-1).unsqueeze(-1)
        gate_s = self.spatial(x)
        return x + self.alpha * (x * gate_c * gate_s)


class ATConvConditionedGateLite(nn.Module):
    """Channel-only ATConv-conditioned gate (VA-lite).

    Drops the spatial CBAM-style branch that re-introduced PCSA-like capacity.
    Optional detach keeps the gate from fighting ATConv representation learning.
    """

    def __init__(self, feature_channels: int, context_channels: int, reduction: int = 16,
                 detach_context: bool = True):
        super().__init__()
        hidden = max(feature_channels // reduction, 8)
        self.detach_context = detach_context
        self.channel_mlp = nn.Sequential(
            nn.Linear(context_channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, feature_channels, bias=False),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, ctx_vec: torch.Tensor) -> torch.Tensor:
        if ctx_vec is None:
            raise RuntimeError('ATConvConditionedGateLite requires an ATConv context vector')
        if ctx_vec.dim() != 2:
            raise RuntimeError(f'ctx_vec must be (B, C), got {tuple(ctx_vec.shape)}')
        ctx = ctx_vec.detach() if self.detach_context else ctx_vec
        gate_c = self.channel_mlp(ctx).unsqueeze(-1).unsqueeze(-1)
        return x + self.alpha * (x * gate_c)


class LiteASPPBottleneck(nn.Module):
    """Residual multi-dilation bottleneck (CVC screen V_BOT)."""

    def __init__(self, channels: int, rates=(1, 2, 4)):
        super().__init__()
        branch_ch = max(channels // 4, 8)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, branch_ch, kernel_size=3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])
        self.proj = nn.Sequential(
            nn.Conv2d(branch_ch * len(rates), channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([branch(x) for branch in self.branches], dim=1)
        return x + self.alpha * self.proj(y)


class EdgeBottleneck(nn.Module):
    """High-pass residual branch for boundary-sensitive polyps (CVC screen V_EDGE)."""

    def __init__(self, channels: int):
        super().__init__()
        mid = max(channels // 4, 8)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - blur
        return x + self.alpha * self.refine(high)


# ==================== 工厂函数 ====================

def create_attention_block(variant, in_channels, **kwargs):
    """
    创建指定变体的注意力模块（目前主推并行 CASA）
    
    Args:
        variant: 变体名称 ('parallel')
        in_channels: 输入通道数
        **kwargs: 额外参数
    """
    if variant == 'serial':
        return SerialCASABlock(in_channels, **kwargs)
    elif variant == 'parallel':
        # 并行 CASA：Channel Attention 与 Spatial Attention 并行计算后相乘融合
        return ParallelCASABlock(in_channels, **kwargs)
    else:
        raise ValueError(f"Unknown attention variant: {variant!r}; expected 'serial' or 'parallel'")


# ========== 向后兼容别名（旧代码中使用的 CBAM 命名） ==========
SerialCBAMBlock = SerialCASABlock
ParallelCBAMBlock = ParallelCASABlock


# ==================== 测试函数 ====================

def test_attention_variants():
    """测试所有注意力变体"""
    B, C, H, W = 2, 256, 14, 14
    x = torch.randn(B, C, H, W)
    
    variants = {
        'Serial CASA': SerialCASABlock(C),
        'Parallel CASA': ParallelCASABlock(C),
    }
    
    print("="*60)
    print("Testing Attention Variants")
    print("="*60)
    
    for name, module in variants.items():
        module.eval()
        with torch.no_grad():
            out = module(x)
        
        params = sum(p.numel() for p in module.parameters())
        print(f"\n{name}:")
        print(f"  Input:  {x.shape}")
        print(f"  Output: {out.shape}")
        print(f"  Params: {params:,}")
        assert out.shape == x.shape, f"{name} shape mismatch!"
    
    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)


if __name__ == "__main__":
    test_attention_variants()
