"""Verify the source snapshot and optionally all six demonstration checkpoints."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', action='store_true', help='Require and hash all six weight files as well')
    a = p.parse_args(); errors = []; checked = 0
    with (ROOT / 'SOURCE_SHA256.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            path = ROOT / row['file']
            if not path.is_file():
                errors.append({'file': row['file'], 'problem': 'missing'}); continue
            if path.stat().st_size != int(row['bytes']) or sha(path) != row['sha256']:
                errors.append({'file': row['file'], 'problem': 'size/hash mismatch'})
            checked += 1
    weights_checked = 0
    if a.weights:
        manifest = json.loads((ROOT / 'checkpoints/fold0_manifest.json').read_text(encoding='utf-8'))
        for row in manifest['checkpoints']:
            path = ROOT / row['file']
            if not path.is_file():
                errors.append({'file': row['file'], 'problem': 'missing released weight'}); continue
            if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                errors.append({'file': row['file'], 'problem': 'weight size/hash mismatch'})
            weights_checked += 1
    print(json.dumps({'source_files_checked': checked, 'weights_checked': weights_checked,
                      'status': 'FAIL' if errors else 'PASS', 'errors': errors}, indent=2))
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
