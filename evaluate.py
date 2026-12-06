"""Evaluate a released public-dataset fold0 without modifying archived records."""
from pathlib import Path
import argparse
import csv
import json
import os
import platform
import time

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import Dataset
from public_runtime import (ROOT, DATASETS, confusion_counts, metrics_from_counts,
                            load_model, released_checkpoint, resize_evaluation, sha256_file)
from revision_nested.reproducibility import seed_everything


def evaluate_dataset(dataset, data_root, checkpoint, output_dir, device='cpu', batch_size=8,
                     workers=0, max_samples=None, verify_input_hashes=False, verify_checkpoint=True):
    started = time.time()
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Output directory must be new or empty; archived records are never overwritten')
    protocol_dir = ROOT / 'protocols' / dataset
    protocol = json.loads((protocol_dir / 'protocol.json').read_text(encoding='utf-8'))
    split = protocol_dir / 'fold0_split.csv'
    if sha256_file(split) != protocol['split_sha256']['fold0_split.csv']:
        raise ValueError('Split checksum mismatch')
    with split.open(encoding='utf-8-sig', newline='') as f:
        ids = [r['sample_id'] for r in csv.DictReader(f) if r['role'] == 'outer_test']
    if len(ids) != protocol['role_counts']['outer_test'][0]:
        raise ValueError('Outer-test sample count differs from protocol')
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError('--max-samples must be positive')
        ids = ids[:max_samples]
    mf = protocol_dir / 'dataset_manifest.csv'
    if sha256_file(mf) != protocol['dataset_manifest_sha256']:
        raise ValueError('Portable dataset-manifest checksum mismatch')
    if verify_input_hashes:
        with mf.open(encoding='utf-8-sig', newline='') as f:
            manifest = {r['sample_id']: r for r in csv.DictReader(f)}
        for sid in ids:
            for kind in ('image', 'mask'):
                p = Path(data_root) / manifest[sid][kind + '_path']
                if sha256_file(p) != manifest[sid][kind + '_sha256']:
                    raise ValueError(f'Input file differs from audited local release: {dataset}/{sid}/{kind}')
    seed_everything(protocol['outer_seed'], deterministic=True)
    release = released_checkpoint(dataset)
    model, checkpoint_meta = load_model(checkpoint, device,
        release['sha256'] if verify_checkpoint else None,
        release['original_manifest_sha256'] if verify_checkpoint else None)
    layout = protocol['data_layout']
    ds = Dataset(ids, str(Path(data_root) / layout['image_subdir']),
                 str(Path(data_root) / layout['mask_subdir']), layout['img_ext'],
                 layout['mask_ext'], 1, resize_evaluation)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=workers, pin_memory=str(device).startswith('cuda'))
    records = []
    with torch.inference_mode():
        for inputs, targets, metadata in loader:
            logits = model(inputs.to(device))
            pred = torch.sigmoid(logits) > 0.5
            ref = targets.to(device) > 0.5
            for i, sid in enumerate(metadata['img_id']):
                counts = confusion_counts(pred[i, 0], ref[i, 0])
                records.append({'dataset': dataset, 'sample_id': sid, 'outer_fold': 0,
                                **counts, **metrics_from_counts(counts)})
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'per_image.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    with (ROOT / f'reproducibility/records/{dataset}/S_STATIC/fold0/outer_test_per_sample.csv').open(encoding='utf-8-sig', newline='') as f:
        archived = {r['sample_id']: r for r in csv.DictReader(f)}
    count_mismatches = sum(any(r[k] != int(archived[r['sample_id']][k]) for k in ('tp', 'fp', 'fn', 'tn')) for r in records)
    summary = {'dataset': dataset, 'config_id': 'S_STATIC', 'fold': 0, 'n': len(records),
               'run_seed_id': release.get('run_seed_id') if verify_checkpoint else None,
               'iou': float(np.mean([r['iou'] for r in records])),
               'dice': float(np.mean([r['dice'] for r in records])),
               'count_mismatches_from_archived_per_image': count_mismatches,
               'full_fold_evaluated': len(records) == protocol['role_counts']['outer_test'][0],
               'input_hashes_checked': verify_input_hashes,
               'batch_size': batch_size, 'device_type': torch.device(device).type,
               'device_name': torch.cuda.get_device_name(torch.device(device)) if str(device).startswith('cuda') else 'CPU',
               'torch': torch.__version__, 'python': platform.python_version(),
               'numpy': np.__version__, 'TF32_enabled': torch.backends.cuda.matmul.allow_tf32,
               'seconds': time.time() - started, **checkpoint_meta,
               'scope': 'Single fixed outer fold only; this does not reproduce five-fold mean or SD.'}
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--max-samples', type=int)
    p.add_argument('--verify-input-hashes', action='store_true')
    p.add_argument('--skip-checkpoint-hash', action='store_true', help='Only for your separately trained checkpoints; not verification of the released model')
    a = p.parse_args()
    torch.set_num_threads(a.cpu_threads)
    checkpoint = a.checkpoint or ROOT / released_checkpoint(a.dataset)['file']
    result = evaluate_dataset(a.dataset, a.data_root, checkpoint, a.output, a.device,
                              a.batch_size, a.workers, a.max_samples,
                              a.verify_input_hashes, not a.skip_checkpoint_hash)
    print(json.dumps(result, indent=2))
    return int(result['count_mismatches_from_archived_per_image'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
