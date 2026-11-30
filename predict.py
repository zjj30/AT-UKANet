"""Run a fixed released checkpoint on a user-provided image."""
from pathlib import Path
import argparse
import json
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import cv2
import numpy as np
import torch

from public_runtime import ROOT, DATASETS, load_model, released_checkpoint
from revision_nested.reproducibility import seed_everything


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=DATASETS, required=True, help='Select the dataset-specific fixed fold0 checkpoint')
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='256x256 binary PNG; original-size resampling is not used for evaluation')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.output.suffix.lower() != '.png':
        p.error('--output must be a PNG file')
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(4)
    seed_everything(0)
    row = released_checkpoint(a.dataset)
    model, meta = load_model(a.checkpoint or ROOT / row['file'], a.device,
                              row['sha256'], row['original_manifest_sha256'])
    image = cv2.imread(str(a.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'Cannot decode image: {a.image}')
    image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LINEAR)
    inputs = torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1) / 255).unsqueeze(0)
    with torch.inference_mode():
        probability = torch.sigmoid(model(inputs.to(a.device)))[0, 0].cpu().numpy()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(a.output), (probability > 0.5).astype(np.uint8) * 255):
        raise OSError('Failed to save PNG')
    print(json.dumps({'dataset': a.dataset, 'output_grid': [256, 256],
                      'threshold': 0.5, 'preprocessing': 'OpenCV BGR, linear resize, float32/255',
                      **meta}, indent=2))


if __name__ == '__main__':
    main()
