from __future__ import annotations
import os
from sweep import run

JOBS: list[list[str]] = []
for d_v in [1, 2, 4, 8]:
    for N in [16, 24, 48, 96, 192, 384]:
        for seed in [0, 1, 2]:
            out = f'results/e2_shared/dv{d_v}_N{N}_s{seed}.json'
            if os.path.exists(out):
                continue
            JOBS.append([
                'python', 'train.py',
                '--family', 'retrieval_clean',
                '--N', str(N),
                '--seed', str(seed),
                '--out', out,
                '--quiet',
                '--T', '48',
                '--d', '24',
                '--d_v', str(d_v),
                '--K_mem', '24',
                '--steps', '30000',
                '--lr', '1e-3',
                '--model', 'shared_state',
            ])

if __name__ == '__main__':
    run(JOBS, gpus=[0, 1, 2, 3], log_dir='logs/e2_shared')
