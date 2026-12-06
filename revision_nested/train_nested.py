from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.dataset import Dataset
from metrics2 import segmentation_metrics
from nets.optimizer import setup_optimizer
from nets.scheduler import create_scheduler
from revision_nested.matrix import get_spec
from revision_nested.model_variants import create_revision_model
from revision_nested.reproducibility import seed_everything


METRICS = ('iou', 'dice', 'recall', 'precision', 'specificity', 'f1')


class WeightedBCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float, dice_weight: float):
        super().__init__()
        if bce_weight <= 0 or dice_weight <= 0:
            raise ValueError('Both loss weights must be positive')
        if not math.isclose(bce_weight + dice_weight, 1.5, abs_tol=1e-12):
            raise ValueError('The protocol fixes total BCE+Dice weight at 1.5')
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probability = torch.sigmoid(logits).reshape(target.shape[0], -1)
        flat_target = target.reshape(target.shape[0], -1)
        intersection = (probability * flat_target).sum(dim=1)
        dice_loss = 1.0 - ((2.0 * intersection + 1e-5) /
                           (probability.sum(dim=1) + flat_target.sum(dim=1) + 1e-5)).mean()
        return self.bce_weight * bce + self.dice_weight * dice_loss


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(value, path: Path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json(value, path: Path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


def read_split(protocol_dir: Path, fold: int):
    protocol_path = protocol_dir / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    split_path = protocol_dir / f'fold{fold}_split.csv'
    expected = protocol['split_sha256'][split_path.name]
    if sha256_file(split_path) != expected:
        raise RuntimeError(f'Split checksum mismatch: {split_path}')
    roles = defaultdict(list)
    with split_path.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            roles[row['role']].append(row['sample_id'])
    expected_counts = {role: protocol['role_counts'][role][fold] for role in protocol['role_counts']}
    actual_counts = {role: len(roles[role]) for role in expected_counts}
    if actual_counts != expected_counts:
        raise RuntimeError(f'Split role counts differ: {actual_counts} != {expected_counts}')
    sets = [set(roles[name]) for name in ('train', 'inner_val', 'outer_test')]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError('Split roles overlap')
    return protocol, roles


def limit_ids(ids, maximum):
    return ids if maximum is None else ids[:maximum]


# Public protocol files specify their data layout explicitly.
DEFAULT_LAYOUT = {
    'image_subdir': 'images',
    'mask_subdir': 'masks',
    'img_ext': '.png',
    'mask_ext': '.png',
}


def make_loaders(data_dir: Path, roles, batch_size: int, workers: int, seed: int,
                 layout=None, max_train=None, max_val=None, max_test=None,
                 aug_level: str = 'base'):
    layout = layout or DEFAULT_LAYOUT
    image_dir = data_dir / layout['image_subdir']
    mask_dir = data_dir / layout['mask_subdir']
    base_ops = [
        A.RandomRotate90(p=0.5), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
    ]
    if aug_level == 'strong':
        base_ops.extend([
            A.Affine(
                scale=(0.85, 1.15), translate_percent=(-0.1, 0.1), rotate=(-30, 30),
                shear=(-5, 5), fill=0, fill_mask=0, p=0.5,
            ),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
            A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
            A.CoarseDropout(
                num_holes_range=(4, 8),
                hole_height_range=(8, 32),
                hole_width_range=(8, 32),
                fill=0, fill_mask=0, p=0.3,
            ),
        ])
    elif aug_level != 'base':
        raise ValueError(f'Unknown aug_level: {aug_level}')
    train_transform = A.Compose(base_ops + [A.Resize(256, 256)], seed=seed)
    eval_transform = A.Compose([A.Resize(256, 256)], seed=seed)

    def dataset(ids, transform):
        return Dataset(ids, str(image_dir), str(mask_dir), layout['img_ext'],
                       layout['mask_ext'], 1, transform)

    train_ids = limit_ids(roles['train'], max_train)
    val_ids = limit_ids(roles['inner_val'], max_val)
    test_ids = limit_ids(roles['outer_test'], max_test)
    generator = torch.Generator().manual_seed(seed)
    common = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    return (
        DataLoader(dataset(train_ids, train_transform), batch_size=batch_size, shuffle=True,
                   drop_last=True, generator=generator, **common),
        DataLoader(dataset(val_ids, eval_transform), batch_size=batch_size, shuffle=False,
                   drop_last=False, **common),
        DataLoader(dataset(test_ids, eval_transform), batch_size=batch_size, shuffle=False,
                   drop_last=False, **common),
        {'train': train_ids, 'inner_val': val_ids, 'outer_test': test_ids},
    )


class ModelEMA:
    """Exponential moving average of model parameters (eval/ckpt only)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.state_dict().items()
            if param.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, param in model.state_dict().items():
            if name not in self.shadow:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def state_dict(self):
        # Non-float buffers (e.g. BatchNorm num_batches_tracked) stay from the live model;
        # caller should merge with model.state_dict() when saving.
        return {k: v.clone() for k, v in self.shadow.items()}

    def copy_to(self, model: nn.Module):
        current = model.state_dict()
        current.update(self.shadow)
        model.load_state_dict(current)


def train_epoch(model, loader, criterion, optimizer, device, epoch, ema: ModelEMA | None = None):
    model.train()
    model.update_epoch(epoch)
    sums = defaultdict(float)
    count = 0
    for inputs, targets, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        if ema is not None:
            ema.update(model)
        batch = inputs.shape[0]
        sums['loss'] += loss.item() * batch
        sums['iou'] += segmentation_metrics(outputs, targets)['iou'] * batch
        count += batch
    if count == 0:
        raise RuntimeError('Training loader produced no batches')
    return {name: value / count for name, value in sums.items()}


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    sums = defaultdict(float)
    count = 0
    for inputs, targets, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        batch = inputs.shape[0]
        sums['loss'] += criterion(outputs, targets).item() * batch
        values = segmentation_metrics(outputs, targets)
        for name in METRICS:
            sums[name] += values[name] * batch
        count += batch
    return {name: value / count for name, value in sums.items()}


@torch.inference_mode()
def evaluate_outer_test(model, loader, criterion, device, output_dir: Path, fold: int,
                        dataset_name: str = 'ours'):
    prediction_dir = output_dir / 'predictions'
    prediction_dir.mkdir(exist_ok=True)
    rows = []
    losses = []
    model.eval()
    for inputs, targets, metadata in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        probability = torch.sigmoid(logits)
        losses.append((criterion(logits, targets).item(), inputs.shape[0]))
        predictions = probability > 0.5
        references = targets > 0.5
        for index, sample_id in enumerate(metadata['img_id']):
            pred = predictions[index, 0]
            ref = references[index, 0]
            tp = int((pred & ref).sum().item())
            fp = int((pred & ~ref).sum().item())
            fn = int((~pred & ref).sum().item())
            tn = int((~pred & ~ref).sum().item())
            eps = 1e-7
            dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
            safe_name = hashlib.sha1(sample_id.encode()).hexdigest()[:12]
            prediction_path = prediction_dir / f'{safe_name}.npz'
            np.savez_compressed(
                prediction_path,
                probability=probability[index, 0].cpu().numpy().astype(np.float16),
                prediction=pred.cpu().numpy().astype(np.uint8),
            )
            rows.append({
                'dataset': dataset_name, 'sample_id': sample_id, 'patient_id': '', 'center_id': '',
                'outer_fold': fold, 'threshold': 0.5, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                'iou': (tp + eps) / (tp + fp + fn + eps), 'dice': dice,
                'recall': (tp + eps) / (tp + fn + eps),
                'precision': (tp + eps) / (tp + fp + eps),
                'specificity': (tn + eps) / (tn + fp + eps), 'f1': dice,
                'prediction_file': str(prediction_path.relative_to(output_dir)),
            })
    with (output_dir / 'outer_test_per_sample.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {name: float(np.mean([row[name] for row in rows])) for name in METRICS}
    summary['loss'] = sum(loss * n for loss, n in losses) / sum(n for _, n in losses)
    summary['n'] = len(rows)
    return summary


def source_hashes():
    paths = [
        PROJECT / 'revision_nested/train_nested.py', PROJECT / 'revision_nested/model_variants.py',
        PROJECT / 'revision_nested/matrix.py', PROJECT / 'revision_nested/protocol.py',
        PROJECT / 'revision_nested/reproducibility.py',
        PROJECT / 'revision_nested/external_baselines.py',
        PROJECT / 'nets/archs_ukan_pfan.py', PROJECT / 'nets/ATConv.py',
        PROJECT / 'nets/attention_variants.py', PROJECT / 'data/dataset.py',
        PROJECT / 'third_party/Rolling-Unet/archs.py',
        PROJECT / 'third_party/Rolling-Unet/utils.py',
        PROJECT / 'third_party/Rolling-Unet/LICENSE',
        PROJECT / 'third_party/Rolling-Unet/ORIGIN.json',
    ]
    return {str(path.relative_to(PROJECT)): sha256_file(path) for path in paths}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-id', required=True)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--run-seed-id', type=int, help='Training seed ID without changing the dataset splits.')
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--protocol-dir', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--max-train-samples', type=int)
    parser.add_argument('--max-val-samples', type=int)
    parser.add_argument('--max-test-samples', type=int)
    args = parser.parse_args()

    spec = get_spec(args.config_id)
    if args.run_seed_id is not None:
        if args.run_seed_id < 0:
            parser.error('--run-seed-id must be nonnegative')
        spec = replace(spec, run_seed_id=args.run_seed_id)
    if not spec.ready:
        raise RuntimeError(f'{spec.config_id} is blocked: external adapter is not ready')
    protocol, roles = read_split(args.protocol_dir, args.fold)
    # run_seed_id>0 repeats training with a different RNG while keeping the same splits.
    run_seed_id = int(getattr(spec, 'run_seed_id', 0) or 0)
    fold_seed = protocol['outer_seed'] + args.fold + run_seed_id * 10007
    seed_everything(fold_seed, deterministic=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one CUDA device must be exposed to each run')
    device = torch.device('cuda:0')

    suffix = '' if args.epochs == 400 and args.max_train_samples is None else '_smoke'
    run_dir = args.output_root / f'{spec.config_id}{suffix}' / f'fold{args.fold}'
    run_dir.mkdir(parents=True, exist_ok=True)
    complete_path = run_dir / 'complete.json'
    if complete_path.exists():
        print(f'Already complete: {complete_path}')
        return

    layout = protocol.get('data_layout', DEFAULT_LAYOUT)
    aug_level = getattr(spec, 'aug_level', 'base') or 'base'
    loaders = make_loaders(args.data_dir, roles, args.batch_size, args.num_workers, fold_seed,
                           layout, args.max_train_samples, args.max_val_samples,
                           args.max_test_samples, aug_level=aug_level)
    train_loader, val_loader, test_loader, effective_ids = loaders
    model = create_revision_model(spec).to(device)
    criterion = WeightedBCEDiceLoss(spec.bce_weight, spec.dice_weight).to(device)
    epochs = int(getattr(spec, 'train_epochs', 0) or 0) or args.epochs
    weight_decay = float(getattr(spec, 'weight_decay', 1e-4))
    kan_weight_decay = float(getattr(spec, 'kan_weight_decay', 1e-4))
    lr = float(getattr(spec, 'lr', 1e-4))
    kan_lr = float(getattr(spec, 'kan_lr', 1e-2))
    ckpt_rule = getattr(spec, 'ckpt_rule', 'max_inner') or 'max_inner'
    gap_lambda = float(getattr(spec, 'gap_lambda', 0.5))
    ema_decay = float(getattr(spec, 'ema_decay', 0.0) or 0.0)
    optimizer_config = {
        'kan_lr': kan_lr, 'kan_weight_decay': kan_weight_decay, 'lr': lr, 'weight_decay': weight_decay,
        'optimizer': 'Adam', 'momentum': 0.9, 'nesterov': False,
        'scheduler': 'CosineAnnealingLR', 'epochs': epochs, 'min_lr': 1e-5,
        'factor': 0.1, 'patience': 2, 'milestones': '1,2', 'gamma': 2 / 3,
    }
    optimizer = setup_optimizer(model, optimizer_config)
    scheduler = create_scheduler(optimizer, optimizer_config)
    ema = ModelEMA(model, ema_decay) if ema_decay > 0 else None

    manifest = {
        'config_id': spec.config_id, 'spec': spec.__dict__, 'fold': args.fold,
        'fold_seed': fold_seed, 'run_seed_id': run_seed_id,
        'epochs': epochs, 'batch_size': args.batch_size,
        'num_workers': args.num_workers, 'effective_counts': {k: len(v) for k, v in effective_ids.items()},
        'aug_level': aug_level, 'ckpt_rule': ckpt_rule, 'gap_lambda': gap_lambda, 'ema_decay': ema_decay,
        'protocol': protocol, 'protocol_json_sha256': sha256_file(args.protocol_dir / 'protocol.json'),
        'source_sha256': source_hashes(), 'python': sys.version, 'platform': platform.platform(),
        'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    atomic_json(manifest, run_dir / 'run_manifest.json')
    rows = []
    best_iou = -1.0
    best_score = float('-inf')
    best_epoch = None
    for epoch in range(epochs):
        started = time.time()
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch, ema=ema)
        # Validate EMA weights when enabled (matches what we may checkpoint).
        if ema is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            val_metrics = evaluate(model, val_loader, criterion, device)
            model.load_state_dict(backup)
        else:
            val_metrics = evaluate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        row = {'epoch': epoch, 'lr': optimizer.param_groups[-1]['lr'],
               'kan_lr': optimizer.param_groups[0]['lr'], 'seconds': time.time() - started}
        row.update({f'train_{k}': v for k, v in train_metrics.items()})
        row.update({f'inner_val_{k}': v for k, v in val_metrics.items()})
        train_iou = float(train_metrics['iou'])
        val_iou = float(val_metrics['iou'])
        if ckpt_rule == 'gap_penalized':
            score = val_iou - gap_lambda * max(0.0, train_iou - val_iou)
        elif ckpt_rule == 'max_inner':
            score = val_iou
        else:
            raise ValueError(f'Unknown ckpt_rule: {ckpt_rule}')
        row['ckpt_score'] = score
        rows.append(row)
        pd.DataFrame(rows).to_csv(run_dir / 'log.csv', index=False)
        if score > best_score:
            best_score = score
            best_iou = val_iou
            best_epoch = epoch
            if ema is not None:
                state = model.state_dict()
                state.update(ema.state_dict())
            else:
                state = model.state_dict()
            atomic_torch_save({'model': state, 'epoch': epoch, 'inner_val': val_metrics,
                               'ckpt_score': score, 'ckpt_rule': ckpt_rule,
                               'manifest_sha256': sha256_file(run_dir / 'run_manifest.json')},
                              run_dir / 'model_best_inner_iou.pth')
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'scheduler': scheduler.state_dict() if scheduler else None, 'epoch': epoch,
                      'best_iou': best_iou, 'best_epoch': best_epoch, 'best_score': best_score,
                      'rng_torch': torch.get_rng_state(),
                      'rng_cuda': torch.cuda.get_rng_state_all(), 'rng_numpy': np.random.get_state(),
                      'rng_python': random.getstate()}
        atomic_torch_save(checkpoint, run_dir / 'checkpoint_last.pth')
        print(json.dumps({'config_id': spec.config_id, 'fold': args.fold, **row,
                          'best_inner_val_iou': best_iou, 'best_ckpt_score': best_score}), flush=True)

    selected = torch.load(run_dir / 'model_best_inner_iou.pth', map_location=device, weights_only=False)
    model.load_state_dict(selected['model'])
    outer_summary = evaluate_outer_test(model, test_loader, criterion, device, run_dir, args.fold,
                                        protocol.get('dataset', 'ours'))
    result = {'status': 'complete', 'config_id': spec.config_id, 'fold': args.fold,
              'best_epoch_zero_based': best_epoch, 'best_inner_val_iou': best_iou,
              'best_ckpt_score': best_score, 'ckpt_rule': ckpt_rule,
              'outer_test': outer_summary, 'checkpoint_sha256': sha256_file(run_dir / 'model_best_inner_iou.pth'),
              'per_sample_sha256': sha256_file(run_dir / 'outer_test_per_sample.csv'),
              'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    atomic_json(result, complete_path)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
