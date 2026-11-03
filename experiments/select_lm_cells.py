from __future__ import annotations
import json
import os
import sys

import numpy as np


def main():
    inputs = {
        'gpt2': 'results/e3_lm/gpt2.json',
        'EleutherAI/pythia-160m': 'results/e3_lm/EleutherAI_pythia-160m.json',
        'gpt2-medium': 'results/e3_lm_large/gpt2-medium.json',
        'EleutherAI/pythia-410m': 'results/e3_lm_large/EleutherAI_pythia-410m.json',
    }
    tasks = []
    rng = np.random.default_rng(0)
    for model_name, path in inputs.items():
        if not os.path.exists(path):
            print(f'[skip] {path}', file=sys.stderr)
            continue
        d = json.load(open(path))
        recs = d['records']
        for r in recs:
            s = np.array(r['spectrum'])
            r['j_10pct'] = (
                int(np.argmax(s / s[0] <= 0.1) + 1)
                if (s[0] > 0 and (s / s[0] <= 0.1).any())
                else int(s.size)
            )
        selection_recs = [r for r in recs if int(r.get('prompt_idx', 0)) % 2 == 0]
        heldout_by_lh: dict[tuple[int, int], list[dict]] = {}
        for r in recs:
            if int(r.get('prompt_idx', 0)) % 2 == 1:
                heldout_by_lh.setdefault((int(r['layer']), int(r['head'])), []).append(r)
        buckets = {
            'tight_lowcoh':   [r for r in selection_recs if r['j_10pct'] <= 4 and r['coherence_median'] < 0.005],
            'tight_medcoh':   [r for r in selection_recs if r['j_10pct'] <= 4 and 0.005 <= r['coherence_median'] < 0.05],
            'mid_lowcoh':     [r for r in selection_recs if 5 <= r['j_10pct'] <= 12 and r['coherence_median'] < 0.005],
            'mid_medcoh':     [r for r in selection_recs if 5 <= r['j_10pct'] <= 12 and 0.005 <= r['coherence_median'] < 0.05],
            'loose_highcoh':  [r for r in selection_recs if r['j_10pct'] > 16 and r['coherence_median'] >= 0.05],
        }
        for bname, brecs in buckets.items():
            if not brecs:
                continue
            n_pick = min(2, len(brecs))
            picks = rng.choice(brecs, size=n_pick, replace=False)
            for r in picks:
                heldout = heldout_by_lh.get((int(r['layer']), int(r['head'])), [])
                if not heldout:
                    continue
                train_rec = heldout[int(rng.integers(len(heldout)))]
                N_low = max(2, r['j_10pct'] // 2)
                N_at = max(2, r['j_10pct'])
                for N in sorted({N_low, N_at}):
                    tasks.append(dict(
                        model_name=model_name,
                        layer=int(r['layer']),
                        head=int(r['head']),
                        prompt_idx=int(train_rec['prompt_idx']),
                        selection_prompt_idx=int(r['prompt_idx']),
                        N=int(N),
                        T=int(train_rec['T']) if train_rec['T'] <= 256 else 256,
                        bucket=bname,
                        j_10pct=int(r['j_10pct']),
                        coherence_median=float(r['coherence_median']),
                        sigma1=float(r['sigma1']),
                        selection_split='even_prompt',
                        train_split='odd_prompt',
                    ))
    json.dump(tasks, open('results/lm_train_tasks.json', 'w'), indent=2)
    print(f'wrote {len(tasks)} tasks')
    by_bucket = {}
    for t in tasks:
        by_bucket.setdefault(t['bucket'], 0)
        by_bucket[t['bucket']] += 1
    for b, n in by_bucket.items():
        print(f'  {b}: {n}')


if __name__ == '__main__':
    main()
