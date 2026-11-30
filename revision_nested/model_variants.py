from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.ATConv import ATConv2d
from nets.archs_ukan_pfan import ATConvLayer, AT_UKanNet
from nets.attention_variants import (
    ATConvConditionedGate,
    ATConvConditionedGateLite,
    EdgeBottleneck,
    LiteASPPBottleneck,
    create_attention_block,
)

from revision_nested.matrix import ExperimentSpec


class ChannelMatchedATConvDecoder(nn.Module):
    """ATConv decoder block with the same in->in->out widths as D_ConvLayer."""

    def __init__(self, in_channels: int, out_channels: int, context_mode: str = 'global',
                 hybrid_beta: bool = False, hybrid_dilation: int = 1,
                 hybrid_layers: str = 'second', axial_bins: int = 0,
                 static_skip: bool = False):
        super().__init__()
        # Mirror ATConvLayer: optionally only the second conv uses hybrid context.
        def _mode(layer_idx: int):
            if context_mode != 'hybrid':
                return 'global', False, 1, 0
            use = (
                hybrid_layers == 'both'
                or (hybrid_layers == 'first' and layer_idx == 1)
                or (hybrid_layers == 'second' and layer_idx == 2)
            )
            if use:
                return 'hybrid', hybrid_beta, hybrid_dilation, axial_bins
            return 'global', False, 1, 0

        m1, b1, d1, a1 = _mode(1)
        m2, b2, d2, a2 = _mode(2)
        self.atconv1 = ATConv2d(in_channels, in_channels, kernel_size=3, padding=1,
                                stride=1, bias=True, use_bn=False, activation=None,
                                context_mode=m1, hybrid_beta=b1, hybrid_dilation=d1,
                                axial_bins=a1, static_skip=static_skip)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.atconv2 = ATConv2d(in_channels, out_channels, kernel_size=3, padding=1,
                                stride=1, bias=True, use_bn=False, activation=None,
                                context_mode=m2, hybrid_beta=b2, hybrid_dilation=d2,
                                axial_bins=a2, static_skip=static_skip)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.atconv1(x)), inplace=True)
        return F.relu(self.bn2(self.atconv2(x)), inplace=True)

    def update_epoch(self, epoch):
        self.epoch = epoch


class RevisionATUKANet(AT_UKanNet):
    """AT-UKANet with explicit PCSA / gate insertion and optional hybrid ATConv."""

    def __init__(self, spec: ExperimentSpec, num_classes=1, input_channels=3,
                 img_size=256, embed_dims=None, no_kan=False):
        if embed_dims is None:
            raw = getattr(spec, 'embed_dims_csv', '') or ''
            if raw.strip():
                embed_dims = tuple(int(x.strip()) for x in raw.split(',') if x.strip())
            else:
                embed_dims = (128, 160, 256)
        use_atconv = spec.encoder_atconv != 'none' or spec.matched_decoder1_atconv
        super().__init__(
            num_classes=num_classes,
            input_channels=input_channels,
            deep_supervision=False,
            img_size=img_size,
            patch_size=16,
            in_chans=input_channels,
            embed_dims=list(embed_dims),
            no_kan=no_kan,
            use_atconv=use_atconv,
            hw_range_min=3,
            hw_range_max=7,
            atconv_encoder_layers=spec.encoder_atconv,
            atconv_decoder_layers='none',
            use_attention=False,
            use_hybrid_arch=False,
            attention_variant='parallel',
        )
        self.experiment_spec = spec
        self.attention_position = spec.attention_position
        self.attention_variant = spec.attention_variant
        self.atconv_context_mode = getattr(spec, 'atconv_context_mode', 'global')
        self.atconv_hybrid_beta = getattr(spec, 'atconv_hybrid_beta', False)
        self.atconv_hybrid_layers = getattr(spec, 'atconv_hybrid_layers', 'both')
        self.atconv_hybrid_dilation = getattr(spec, 'atconv_hybrid_dilation', 1)
        rates_raw = getattr(spec, 'atconv_hybrid_rates', '') or ''
        self.atconv_hybrid_rates = (
            tuple(int(x.strip()) for x in rates_raw.split(',') if x.strip())
            if rates_raw.strip() else None
        )
        self.atconv_axial_bins = int(getattr(spec, 'atconv_axial_bins', 0) or 0)
        self.decoder_axial = bool(getattr(spec, 'decoder_axial', False))
        self.atconv_static_skip = bool(getattr(spec, 'atconv_static_skip', False))
        self.bottleneck_kind = getattr(spec, 'bottleneck_kind', 'attention')
        self.use_attention = (
            self.bottleneck_kind == 'attention' and self.attention_position != 'none'
        )
        self.use_gate = self.bottleneck_kind in ('gate', 'gate_lite')
        self.use_gate_lite = self.bottleneck_kind == 'gate_lite'
        self.use_aspp = self.bottleneck_kind == 'aspp'
        self.use_edge = self.bottleneck_kind == 'edge'
        self.encoder_op = getattr(spec, 'encoder_op', 'atconv') or 'atconv'
        self.encoder3_repeat = max(int(getattr(spec, 'encoder3_repeat', 1) or 1), 1)
        mid_raw = getattr(spec, 'mid_atconv', '') or ''
        self.mid_atconv_stages = {
            p.strip() for p in mid_raw.split(',') if p.strip()
        }

        layer_kw = dict(
            context_mode=self.atconv_context_mode,
            hybrid_beta=self.atconv_hybrid_beta,
            hybrid_layers=self.atconv_hybrid_layers,
            hybrid_dilation=self.atconv_hybrid_dilation,
            hybrid_rates=self.atconv_hybrid_rates,
            axial_bins=self.atconv_axial_bins,
            static_skip=self.atconv_static_skip,
        )

        # Drop-in replacement of encoder stage-3 operator (kept for prior R_* runs).
        if self.encoder_op != 'atconv':
            from nets.encoder_ops import build_encoder_op
            kan_input_dim = embed_dims[0]
            self.encoder3 = build_encoder_op(
                self.encoder_op, kan_input_dim // 4, kan_input_dim
            )
        else:
            # Rebuild any listed encoder stage with hybrid / V_DIL-style ATConv settings.
            stages = {
                int(p.strip())
                for p in str(spec.encoder_atconv).split(',')
                if p.strip().isdigit()
            }
            hybridish = (
                self.atconv_context_mode == 'hybrid'
                or self.atconv_hybrid_beta
                or self.atconv_hybrid_layers != 'both'
                or self.atconv_hybrid_dilation != 1
                or self.atconv_hybrid_rates is not None
            )
            if use_atconv and hybridish and stages:
                kan = embed_dims[0]
                if 1 in stages:
                    self.encoder1 = ATConvLayer(3, kan // 8, **layer_kw)
                if 2 in stages:
                    self.encoder2 = ATConvLayer(kan // 8, kan // 4, **layer_kw)
                if 3 in stages:
                    self.encoder3 = ATConvLayer(kan // 4, kan, **layer_kw)

        # Extra same-width ATConv stacks after encoder3 (density at best slot).
        self.encoder3_extra = nn.ModuleList()
        if self.encoder_op == 'atconv' and self.encoder3_repeat > 1:
            kan = embed_dims[0]
            for _ in range(self.encoder3_repeat - 1):
                self.encoder3_extra.append(ATConvLayer(kan, kan, **layer_kw))

        # Mid-network ATConv injection after KAN stages.
        self.stage4_atconv = None
        self.stage5_atconv = None
        if 'stage4' in self.mid_atconv_stages:
            self.stage4_atconv = ATConvLayer(embed_dims[1], embed_dims[1], **layer_kw)
        if 'stage5' in self.mid_atconv_stages:
            self.stage5_atconv = ATConvLayer(embed_dims[2], embed_dims[2], **layer_kw)

        if self.use_attention:
            channels = {
                'stage4': embed_dims[1],
                'stage5': embed_dims[2],
                'decoder1': embed_dims[1],
            }[self.attention_position]
            self.revision_attention = create_attention_block(
                spec.attention_variant, channels, reduction=16
            )

        if self.use_gate:
            # encoder3 ATConv2 (out_ch = embed_dims[0]) uses ctx_ch = max(8, out//4)
            context_channels = max(8, embed_dims[0] // 4)
            gate_cls = ATConvConditionedGateLite if self.use_gate_lite else ATConvConditionedGate
            self.revision_gate = gate_cls(
                feature_channels=embed_dims[2],
                context_channels=context_channels,
                reduction=16,
            )
        elif self.use_aspp:
            self.revision_aspp = LiteASPPBottleneck(embed_dims[2])
        elif self.use_edge:
            self.revision_edge = EdgeBottleneck(embed_dims[2])

        if spec.matched_decoder1_atconv:
            self.decoder1 = ChannelMatchedATConvDecoder(
                embed_dims[2], embed_dims[1],
                context_mode=self.atconv_context_mode,
                hybrid_beta=self.atconv_hybrid_beta,
                hybrid_dilation=self.atconv_hybrid_dilation,
                hybrid_layers=self.atconv_hybrid_layers,
                axial_bins=self.atconv_axial_bins if self.decoder_axial else 0,
                static_skip=self.atconv_static_skip,
            )

    def forward(self, x):
        batch = x.shape[0]
        out = F.relu(F.max_pool2d(self.encoder1(x), 2, 2))
        t1 = out
        out = F.relu(F.max_pool2d(self.encoder2(out), 2, 2))
        t2 = out
        out = self.encoder3(out)
        for extra in self.encoder3_extra:
            out = extra(out)
        out = F.relu(F.max_pool2d(out, 2, 2))
        t3 = out
        atconv_ctx = None
        if self.use_gate:
            if not hasattr(self.encoder3, 'get_last_context'):
                raise RuntimeError('Gate requires ATConv encoder3 with get_last_context()')
            src = self.encoder3_extra[-1] if self.encoder3_extra else self.encoder3
            atconv_ctx = src.get_last_context()

        out, height, width = self.patch_embed3(out)
        for block in self.block1:
            out = block(out, height, width)
        out = self.norm3(out)
        out = out.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
        if self.stage4_atconv is not None:
            out = self.stage4_atconv(out)
        if self.use_attention and self.attention_position == 'stage4':
            out = self.revision_attention(out)
        t4 = out

        out, height, width = self.patch_embed4(out)
        for block in self.block2:
            out = block(out, height, width)
        out = self.norm4(out)
        out = out.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
        if self.stage5_atconv is not None:
            out = self.stage5_atconv(out)
        if self.use_gate:
            out = self.revision_gate(out, atconv_ctx)
        elif self.use_aspp:
            out = self.revision_aspp(out)
        elif self.use_edge:
            out = self.revision_edge(out)
        elif self.use_attention and self.attention_position == 'stage5':
            out = self.revision_attention(out)

        out = F.relu(F.interpolate(self.decoder1(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t4)
        _, _, height, width = out.shape
        out = out.flatten(2).transpose(1, 2)
        for block in self.dblock1:
            out = block(out, height, width)
        out = self.dnorm3(out)
        out = out.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
        if self.use_attention and self.attention_position == 'decoder1':
            out = self.revision_attention(out)

        out = F.relu(F.interpolate(self.decoder2(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t3)
        _, _, height, width = out.shape
        out = out.flatten(2).transpose(1, 2)
        for block in self.dblock2:
            out = block(out, height, width)
        out = self.dnorm4(out)
        out = out.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(F.interpolate(self.decoder3(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t2)
        out = F.relu(F.interpolate(self.decoder4(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t1)
        out = F.relu(F.interpolate(self.decoder5(out), scale_factor=(2, 2), mode='bilinear'))
        return self.final(out)


def create_revision_model(spec: ExperimentSpec):
    if not spec.ready:
        raise RuntimeError(f'{spec.config_id} is not ready: external baseline adapter pending')
    if spec.model_family == 'rolling_unet_l':
        from revision_nested.external_baselines import OfficialRollingUNetL
        return OfficialRollingUNetL()
    return RevisionATUKANet(spec)
