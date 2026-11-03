from __future__ import annotations
import glob
import json
import re

import numpy as np


def parse_filename(fn: str) -> dict:
    m = re.match(r'N(\d+)_lr([0-9e-]+)_init([0-9.]+)_steps(\d+)_s(\d+)\.json', fn)
    if not m:
        return {}
    return dict(N=int(m.group(1)), lr=m.group(2), init=m.group(3),
                steps=int(m.group(4)), seed=int(m.group(5)))


def main():
    files = sorted(glob.glob('results/e2_dv8_retry/*.json'))
    rows = []
    for f in files:
        cfg = parse_filename(f.split('/')[-1])
        if not cfg:
            continue
        d = json.load(open(f))
        rows.append({**cfg, **d})
    print(f'Loaded {len(rows)} cells')
    if not rows:
        return

    by_cfg: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r['lr'], r['init'])
        by_cfg.setdefault(key, []).append(r)

    summary = []
    print(f'\n{"lr":>6}  {"init":>5}  {"n":>3}  {"loss_p25":>10}  {"loss_med":>10}  {"loss_p75":>10}  {"err_p25":>9}  {"err_med":>9}  {"converged":>9}')
    for key, rs in sorted(by_cfg.items()):
        lr, init = key
        losses = np.array([r.get('final_loss', float('nan')) for r in rs])
        errs = np.array([r.get('achieved_error', float('nan')) for r in rs])
        loss_p25 = float(np.percentile(losses, 25))
        loss_med = float(np.median(losses))
        loss_p75 = float(np.percentile(losses, 75))
        err_p25 = float(np.percentile(errs, 25))
        err_med = float(np.median(errs))
        converged = int(np.sum(losses < 0.01))
        print(f'  {lr:>6}  {init:>5}  {len(rs):>3}  '
              f'{loss_p25:>10.3e}  {loss_med:>10.3e}  {loss_p75:>10.3e}  '
              f'{err_p25:>9.3e}  {err_med:>9.3e}  {converged:>3}/{len(rs):>3}')
        summary.append(dict(
            lr=lr, init=init, n=len(rs),
            final_loss_median=loss_med,
            final_loss_p25=loss_p25,
            final_loss_p75=loss_p75,
            achieved_error_median=err_med,
            achieved_error_p25=err_p25,
            converged=converged,
        ))

    overall_min_err = min(r.get('achieved_error', float('inf')) for r in rows)
    overall_min_loss = min(r.get('final_loss', float('inf')) for r in rows)
    n_converged = sum(1 for r in rows if r.get('final_loss', float('inf')) < 0.01)

    out = dict(
        n=len(rows),
        n_converged=n_converged,
        configs=summary,
        overall_min_error=overall_min_err,
        overall_min_loss=overall_min_loss,
    )
    json.dump(out, open('results/e2_dv8_retry/summary.json', 'w'), indent=2)
    print(f'\n{n_converged}/{len(rows)} converged below loss 0.01')
    print(f'Overall min error: {overall_min_err:.3e}')
    print(f'Overall min loss : {overall_min_loss:.3e}')


if __name__ == '__main__':
    main()
