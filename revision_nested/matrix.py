from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentSpec:
    config_id: str
    purpose: str
    encoder_atconv: str
    matched_decoder1_atconv: bool
    attention_position: str
    attention_variant: str
    bce_weight: float
    dice_weight: float
    model_family: str = 'at_ukanet'
    ready: bool = True
    # Model-search extensions (defaults preserve the frozen 70/60 matrices).
    atconv_context_mode: str = 'global'       # global | hybrid
    bottleneck_kind: str = 'attention'        # attention | gate | gate_lite | aspp | edge | none
    atconv_hybrid_beta: bool = False          # VB-stable: scale local branch by β~0
    atconv_hybrid_layers: str = 'both'        # both | second | first
    atconv_hybrid_dilation: int = 1           # >1 enlarges local RF (V_DIL)
    atconv_hybrid_rates: str = ''             # e.g. '1,2' multi-rate local branches (V_DMR)
    encoder_op: str = 'atconv'  # atconv|incept|lk7|msdil|deform|cond|mix|van|axial|partial
    embed_dims_csv: str = ''                  # e.g. '192,256,384'; empty -> 128,160,256
    encoder3_repeat: int = 1                  # >1 stacks extra same-width ATConv after stage3
    mid_atconv: str = ''                      # 'stage4' | 'stage5' | 'stage4,stage5'
    atconv_axial_bins: int = 0                # >0: coarse row/col bins in kernel context
    decoder_axial: bool = False               # also apply axial bins on matched decoder1
    atconv_static_skip: bool = False          # static 3x3 + β*dynamic ATConv residual
    # Generalization / anti-overfit knobs (defaults preserve prior runs).
    weight_decay: float = 1e-4
    kan_weight_decay: float = 1e-4
    lr: float = 1e-4
    kan_lr: float = 1e-2
    aug_level: str = 'base'                   # base | strong
    ckpt_rule: str = 'max_inner'              # max_inner | gap_penalized
    gap_lambda: float = 0.5                   # score = inner - λ*max(0, train-inner)
    ema_decay: float = 0.0                    # 0=off; e.g. 0.999
    train_epochs: int = 0                     # 0 -> use CLI --epochs
    # Extra RNG offset for multi-seed repeats. Splits stay fixed; only init/aug/shuffle change.
    # fold_seed = protocol['outer_seed'] + fold + run_seed_id * 10007  (id=0 matches frozen runs).
    run_seed_id: int = 0


SPECS = {
    'UKAN_AUG': ExperimentSpec(**{'config_id': 'UKAN_AUG', 'purpose': 'Matched U-KAN backbone with the same strong aug as S_STATIC', 'encoder_atconv': 'none', 'matched_decoder1_atconv': False, 'attention_position': 'none', 'attention_variant': 'none', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'at_ukanet', 'ready': True, 'atconv_context_mode': 'global', 'bottleneck_kind': 'none', 'atconv_hybrid_beta': False, 'atconv_hybrid_layers': 'both', 'atconv_hybrid_dilation': 1, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': False, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
    'ROLL_AUG': ExperimentSpec(**{'config_id': 'ROLL_AUG', 'purpose': 'Rolling-Unet-L with the same strong aug as G23_AUG (fair control)', 'encoder_atconv': 'none', 'matched_decoder1_atconv': False, 'attention_position': 'none', 'attention_variant': 'none', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'rolling_unet_l', 'ready': True, 'atconv_context_mode': 'global', 'bottleneck_kind': 'none', 'atconv_hybrid_beta': False, 'atconv_hybrid_layers': 'both', 'atconv_hybrid_dilation': 1, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': False, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
    'S_STATIC': ExperimentSpec(**{'config_id': 'S_STATIC', 'purpose': 'G23_AUG + static 3x3 skip; dynamic ATConv enters via β~0 residual', 'encoder_atconv': '2,3', 'matched_decoder1_atconv': True, 'attention_position': 'none', 'attention_variant': 'none', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'at_ukanet', 'ready': True, 'atconv_context_mode': 'hybrid', 'bottleneck_kind': 'none', 'atconv_hybrid_beta': True, 'atconv_hybrid_layers': 'second', 'atconv_hybrid_dilation': 2, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': True, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
    'G23_AUG': ExperimentSpec(**{'config_id': 'G23_AUG', 'purpose': 'P_DIL23D + stronger photometric/geometric aug', 'encoder_atconv': '2,3', 'matched_decoder1_atconv': True, 'attention_position': 'none', 'attention_variant': 'none', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'at_ukanet', 'ready': True, 'atconv_context_mode': 'hybrid', 'bottleneck_kind': 'none', 'atconv_hybrid_beta': True, 'atconv_hybrid_layers': 'second', 'atconv_hybrid_dilation': 2, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': False, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
    'S_STATIC3': ExperimentSpec(**{'config_id': 'S_STATIC3', 'purpose': 'Static skip only at encoder stage3 (no stage2/decoder ATConv)', 'encoder_atconv': '3', 'matched_decoder1_atconv': False, 'attention_position': 'none', 'attention_variant': 'none', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'at_ukanet', 'ready': True, 'atconv_context_mode': 'hybrid', 'bottleneck_kind': 'none', 'atconv_hybrid_beta': True, 'atconv_hybrid_layers': 'second', 'atconv_hybrid_dilation': 2, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': True, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
    'S_STATIC_NOD': ExperimentSpec(**{'config_id': 'S_STATIC_NOD', 'purpose': 'S_STATIC without matched decoder1 ATConv', 'encoder_atconv': '2,3', 'matched_decoder1_atconv': False, 'attention_position': 'none', 'attention_variant': 'none', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'at_ukanet', 'ready': True, 'atconv_context_mode': 'hybrid', 'bottleneck_kind': 'none', 'atconv_hybrid_beta': True, 'atconv_hybrid_layers': 'second', 'atconv_hybrid_dilation': 2, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': True, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
    'S_STATIC_PCSA': ExperimentSpec(**{'config_id': 'S_STATIC_PCSA', 'purpose': 'S_STATIC + PCSA at stage5 (tests whether PCSA still helps)', 'encoder_atconv': '2,3', 'matched_decoder1_atconv': True, 'attention_position': 'stage5', 'attention_variant': 'parallel', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'at_ukanet', 'ready': True, 'atconv_context_mode': 'hybrid', 'bottleneck_kind': 'attention', 'atconv_hybrid_beta': True, 'atconv_hybrid_layers': 'second', 'atconv_hybrid_dilation': 2, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': True, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
    'S_STATIC_GH': ExperimentSpec(**{'config_id': 'S_STATIC_GH', 'purpose': 'S_STATIC placement+static_skip but global ATConv (ablate hybrid/dil)', 'encoder_atconv': '2,3', 'matched_decoder1_atconv': True, 'attention_position': 'none', 'attention_variant': 'none', 'bce_weight': 0.5, 'dice_weight': 1.0, 'model_family': 'at_ukanet', 'ready': True, 'atconv_context_mode': 'global', 'bottleneck_kind': 'none', 'atconv_hybrid_beta': False, 'atconv_hybrid_layers': 'both', 'atconv_hybrid_dilation': 1, 'atconv_hybrid_rates': '', 'encoder_op': 'atconv', 'embed_dims_csv': '', 'encoder3_repeat': 1, 'mid_atconv': '', 'atconv_axial_bins': 0, 'decoder_axial': False, 'atconv_static_skip': True, 'weight_decay': 0.0001, 'kan_weight_decay': 0.0001, 'lr': 0.0001, 'kan_lr': 0.01, 'aug_level': 'strong', 'ckpt_rule': 'max_inner', 'gap_lambda': 0.5, 'ema_decay': 0.0, 'train_epochs': 0, 'run_seed_id': 0}),
}

def get_spec(config_id):
    return SPECS[config_id]
