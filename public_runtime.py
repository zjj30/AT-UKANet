"""Portable inference helpers for the released S_STATIC checkpoints."""
from pathlib import Path
import hashlib
import json
import contextlib
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATASETS = ('busi', 'cvc', 'glas', 'busi_whu', 'bus_bra', 'tn3k')


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def released_checkpoint(dataset):
    obj = json.loads((ROOT / 'checkpoints/fold0_manifest.json').read_text(encoding='utf-8'))
    return next(r for r in obj['checkpoints'] if r['dataset'] == dataset)


def resize_evaluation(*, image, mask):
    image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    if mask.ndim == 2:
        mask = mask[..., None]
    return {'image': image, 'mask': mask}


def load_model(checkpoint, device='cpu', expected_sha256=None, expected_manifest_sha256=None):
    from revision_nested.matrix import get_spec
    from revision_nested.model_variants import create_revision_model
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}. Extract the separate weight asset into the repository root.')
    actual = sha256_file(checkpoint)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError('Checkpoint SHA256 does not match the fixed released checkpoint')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if expected_manifest_sha256 and payload.get('manifest_sha256') != expected_manifest_sha256:
        raise ValueError('Embedded original training-manifest hash mismatch')
    # Legacy architecture diagnostics belong on stderr; CLI stdout stays JSON.
    with contextlib.redirect_stdout(sys.stderr):
        model = create_revision_model(get_spec('S_STATIC'))
    model.load_state_dict(payload['model'], strict=True)
    model.update_epoch(payload['epoch'])
    model.to(torch.device(device)).eval()
    return model, {'checkpoint_sha256': actual, 'epoch_zero_based': payload['epoch'],
                   'original_manifest_sha256': payload.get('manifest_sha256'),
                   'strict_state_dict_load': True}


def confusion_counts(prediction, reference):
    return {'tp': int((prediction & reference).sum().item()),
            'fp': int((prediction & ~reference).sum().item()),
            'fn': int((~prediction & reference).sum().item()),
            'tn': int((~prediction & ~reference).sum().item())}


def metrics_from_counts(counts):
    tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
    eps = 1e-7
    return {'iou': (tp + eps) / (tp + fp + fn + eps),
            'dice': (2 * tp + eps) / (2 * tp + fp + fn + eps)}
