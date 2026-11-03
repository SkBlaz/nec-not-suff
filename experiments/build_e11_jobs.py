from __future__ import annotations
import json
import os

TARGETS = ['multiplicative_copy', 'v_keyed_retrieve', 'v_gate']
NS = [8, 16, 32, 64, 128]
MODELS = ['value_linear', 'mamba1', 'mamba2']
SEEDS = [0, 1, 2]

with open('e11_jobs.jsonl', 'w') as out:
    n = 0
    for tgt in TARGETS:
        for N in NS:
            for model in MODELS:
                for s in SEEDS:
                    out_path = f'results/e11_adversarial/{tgt}_{model}_N{N}_s{s}.json'
                    log_path = f'logs/e11_{tgt}_{model}_N{N}_s{s}.log'
                    if os.path.exists(out_path):
                        continue
                    cmd = [
                        'python', '-u', 'train_adversarial.py',
                        '--target', tgt, '--model', model,
                        '--N', str(N), '--seed', str(s),
                        '--T', '256', '--d_v', '4', '--d_qk', '4',
                        '--steps', '8000', '--batch', '32', '--lr', '3e-3',
                        '--out', out_path, '--quiet',
                    ]
                    out.write(json.dumps({'cmd': cmd, 'log': log_path, 'out': out_path}) + '\n')
                    n += 1
print(f'wrote {n} jobs to e11_jobs.jsonl')
