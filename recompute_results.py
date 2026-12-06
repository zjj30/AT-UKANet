"""Recompute public-data summaries from archived per-image confusion counts.

This does not load checkpoints, perform inference, or reproduce private-dataset
results. Both sample and population fold SDs are explicitly reported.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readcsv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def writecsv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def recompute(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fold_rows = []; groups = defaultdict(list); errors = []; all_images = 0
    for complete_file in sorted((ROOT / 'reproducibility' / 'records').glob('*/*/fold*/complete.json')):
        folder = complete_file.parent
        dataset, config, fold = folder.parts[-3], folder.parts[-2], int(folder.name[4:])
        complete = json.loads(complete_file.read_text(encoding='utf-8'))
        metadata = json.loads((folder / 'run_metadata.json').read_text(encoding='utf-8'))
        seed_id = metadata.get('run_seed_id', metadata['spec'].get('run_seed_id', 0))
        records_path = folder / 'outer_test_per_sample.csv'
        if sha(records_path) != complete['per_sample_sha256']:
            errors.append(f'{dataset}/{config}/{fold}: original per-image file hash differs')
        images = readcsv(records_path); all_images += len(images)
        logs = readcsv(folder / 'log.csv')
        if len(logs) != 400 or [int(r['epoch']) for r in logs] != list(range(400)):
            errors.append(f'{dataset}/{config}/{fold}: epoch sequence differs')
        for r in images:
            tp, fp, fn, tn = (int(r[k]) for k in ('tp', 'fp', 'fn', 'tn'))
            if min(tp, fp, fn, tn) < 0 or tp + fp + fn + tn != 256 * 256:
                errors.append(f'{dataset}/{config}/{fold}: invalid confusion counts')
            eps = 1e-7
            expected = {'iou': (tp + eps) / (tp + fp + fn + eps),
                        'dice': (2 * tp + eps) / (2 * tp + fp + fn + eps)}
            for metric in expected:
                if abs(expected[metric] - float(r[metric])) > 1e-12:
                    errors.append(f'{dataset}/{config}/{fold}: {metric} differs from confusion counts')
        if len(images) != complete['outer_test']['n']:
            errors.append(f'{dataset}/{config}/{fold}: sample count differs')
        for metric in ('iou', 'dice'):
            value = float(np.mean([float(r[metric]) for r in images]))
            if abs(value - complete['outer_test'][metric]) > 1e-12:
                errors.append(f'{dataset}/{config}/{fold}: complete.json mean differs')
            fold_rows.append({'dataset': dataset, 'config_id': config, 'run_seed_id': seed_id, 'fold': fold,
                              'metric': metric, 'n': len(images), 'mean': value})
            groups[(dataset, config, seed_id, metric)].append(value)
    summary = []
    for (d, c, seed_id, m), values in sorted(groups.items()):
        if len(values) != 5:
            errors.append(f'{d}/{c}/{m}: expected five folds')
        summary.append({'dataset': d, 'config_id': c, 'run_seed_id': seed_id, 'metric': m, 'n_folds': len(values),
                        'mean_percent': float(np.mean(values) * 100),
                        'sample_SD_percent_ddof1': float(np.std(values, ddof=1) * 100),
                        'population_SD_percent_ddof0': float(np.std(values, ddof=0) * 100),
                        'source': 'archived outer-test per-image CSVs; unweighted average of fold means'})
    writecsv(output / 'fold_metrics.csv', fold_rows)
    writecsv(output / 'public_fivefold_summary.csv', summary)
    result = {'verification': 'PASS' if not errors else 'FAIL', 'folds': len(fold_rows) // 2,
              'per_image_rows': all_images, 'model_dataset_combinations': len(summary) // 2,
              'errors': errors, 'inference_performed': False,
              'scope': 'Archived public-data count/metric consistency and five-fold reaggregation. Six released fold0 checkpoints cannot independently regenerate these five-fold scores.'}
    (output / 'recalculation_report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/recomputed')
    a = p.parse_args(); result = recompute(a.output)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['errors']))
