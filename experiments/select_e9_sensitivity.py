from __future__ import annotations
import glob
import json

import numpy as np


def main():
    rows = []
    for f in glob.glob('results/lm_train/*.json'):
        d = json.load(open(f))
        rows.append(d)
    if not rows:
        print('no E9 data')
        return
    rows = sorted(rows, key=lambda r: r['ratio'])
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r['model_name'], []).append(r)
    tasks = []
    for m, rs in by_model.items():
        rs = sorted(rs, key=lambda r: r['ratio'])
        for r in rs[:2]:
            tasks.append(dict(
                model_name=r['model_name'],
                layer=r['layer'], head=r['head'],
                prompt_idx=r['prompt_idx'], N=r['N'], T=r['T'],
                bucket='tight',
            ))
        if len(rs) >= 6:
            mid = rs[len(rs) // 2]
            tasks.append(dict(
                model_name=mid['model_name'],
                layer=mid['layer'], head=mid['head'],
                prompt_idx=mid['prompt_idx'], N=mid['N'], T=mid['T'],
                bucket='median',
            ))
    json.dump(tasks, open('results/lm_train_sensitivity_tasks.json', 'w'), indent=2)
    print(f'wrote {len(tasks)} tasks')
    for t in tasks:
        print(f"  {t['bucket']:7s} {t['model_name']:25s} L{t['layer']:2d} H{t['head']:2d} p{t['prompt_idx']:2d} N{t['N']}")


if __name__ == '__main__':
    main()
