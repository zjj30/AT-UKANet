"""Profile S_STATIC parameters/FLOPs and optional GPU batch-1 latency."""
from pathlib import Path
import argparse
import json
import os
import time
import contextlib
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from revision_nested.matrix import get_spec
from revision_nested.model_variants import create_revision_model
from revision_nested.reproducibility import seed_everything


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--iterations', type=int, default=100)
    a = p.parse_args()
    torch.set_num_threads(4); seed_everything(0)
    with contextlib.redirect_stdout(sys.stderr):
        model = create_revision_model(get_spec('S_STATIC')).to(a.device).eval()
    x = torch.zeros(1, 3, 256, 256, device=a.device)
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        model(x)
    flops = counter.get_total_flops()
    result = {'config_id': 'S_STATIC', 'input_shape': [1, 3, 256, 256],
              'params_total': sum(p.numel() for p in model.parameters()),
              'flops_total': flops, 'gflops': flops / 1e9, 'MAC_convention': '1 MAC = 2 FLOPs',
              'torch': torch.__version__, 'precision': 'FP32; TF32 disabled',
              'note': 'Architecture measurement. Historical latency belongs to its recorded RTX 5090 environment and is not guaranteed on another device.'}
    if str(a.device).startswith('cuda'):
        if a.warmup < 1 or a.iterations < 1:
            p.error('warmup and iterations must be positive')
        with torch.inference_mode():
            for _ in range(a.warmup):model(x)
            torch.cuda.synchronize(a.device)
            torch.cuda.reset_peak_memory_stats(a.device)
            samples=[]
            for _ in range(a.iterations):
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                begin.record();model(x);end.record();torch.cuda.synchronize(a.device)
                samples.append(begin.elapsed_time(end))
        result.update(gpu=torch.cuda.get_device_name(torch.device(a.device)),
                      latency_ms_median=float(np.median(samples)),
                      latency_ms_mean=float(np.mean(samples)),
                      peak_memory_allocated_mib=torch.cuda.max_memory_allocated(a.device)/2**20,
                      warmup=a.warmup,iterations=a.iterations,
                      timing_method='CUDA events; actual timings depend on device/environment/load')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
