from __future__ import annotations
import os
from sweep import run

JOBS: list[list[str]] = []
for (lr, init_scale) in [(1e-3, 0.1), (3e-3, 0.1)]:
    for N in [16, 24, 96, 192, 384, 768]:
        for seed in [0, 1, 2]:
            tag = f"lr{lr}_is{init_scale}".replace('.', 'p')
            out = f"results/e2_shared_dv16/{tag}_N{N}_s{seed}.json"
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
                '--d_v', '16',
                '--K_mem', '24',
                '--steps', '30000',
                '--lr', str(lr),
                '--init_scale', str(init_scale),
                '--model', 'shared_state',
            ])

if __name__ == '__main__':
    run(JOBS, gpus=[1], log_dir='logs/e2_shared_dv16')
