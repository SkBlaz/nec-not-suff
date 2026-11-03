from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from repro_utils import json_ready, safe_gap_close
from model_names import pretty_model

HASH_EXCLUDE = {"plan_hash", "jobs_hash", "job_hash"}


def _canonical(obj: Any) -> bytes:
    def scrub(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: scrub(v) for k, v in sorted(x.items()) if k not in HASH_EXCLUDE}
        if isinstance(x, list):
            out = []
            skip = False
            for v in x:
                if skip:
                    skip = False
                    continue
                if v in ("--plan_hash", "--job_hash"):
                    skip = True
                    continue
                out.append(scrub(v))
            return out
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x
    return json.dumps(scrub(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return None
    x = x[ok]
    y = y[ok]
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def load_json(path: str | Path) -> dict[str, Any] | None:
    try:
        return json.load(open(path))
    except Exception:
        return None


def expected_outputs(job: dict[str, Any]) -> list[tuple[str, int | None]]:
    safe = job['model_name'].replace('/', '_')
    layer = int(job['layer'])
    out_dir = job['out_dir']
    if job['runner'] == 'p1_llama.py':
        N = int(job['uniform_N'])
        return [(os.path.join(out_dir, f'{safe}_L{layer}_N{N}.json'), N)]
    if job['runner'] == 'p1_budget_sweep.py':
        return [(os.path.join(out_dir, f'{safe}_L{layer}_budget.json'), None)]
    return []


def row_features(plan: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (r['model_name'], int(r['layer'])): r
        for r in plan.get('selected_cells', [])
    }


def collect(plan_path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = Path(plan_path).parent
    plan = json.load(open(plan_path))
    jobs_path = root / 'jobs.jsonl'
    jobs = [json.loads(line) for line in jobs_path.read_text().splitlines() if line.strip()]
    expected_plan_hash = plan.get('plan_hash')
    if expected_plan_hash and sha256_json(plan) != expected_plan_hash:
        raise ValueError(f'plan hash mismatch for {plan_path}')
    if plan.get('jobs_hash') and sha256_json(jobs) != plan['jobs_hash']:
        raise ValueError(f'jobs hash mismatch for {jobs_path}')
    for job in jobs:
        if expected_plan_hash and job.get('plan_hash') != expected_plan_hash:
            raise ValueError(f"job plan_hash mismatch: {job}")
        if job.get('job_hash') and sha256_json(job) != job['job_hash']:
            raise ValueError(f"job_hash mismatch: {job}")
    feats = row_features(plan)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, int]] = set()
    for job in jobs:
        for path, uniform_N in expected_outputs(job):
            d = load_json(path)
            key_base = (job['model_name'], int(job['layer']), int(job['seed']))
            f = feats.get((job['model_name'], int(job['layer'])), {})
            if d is None:
                rows.append(dict(
                    model_name=job['model_name'], layer=int(job['layer']),
                    seed=int(job['seed']), uniform_N=uniform_N,
                    group=job['group'], status='missing', path=path,
                    **{k: f.get(k) for k in ['selection_score', 'j_cv', 'tail_mass', 'j_std', 'j_median', 'j_max']},
                ))
                continue
            if expected_plan_hash and d.get('plan_hash') not in (None, expected_plan_hash):
                raise ValueError(f'result plan_hash mismatch: {path}')
            if job.get('job_hash') and d.get('job_hash') not in (None, job.get('job_hash')):
                raise ValueError(f'result job_hash mismatch: {path}')
            if job['runner'] == 'p1_llama.py':
                N = int(job['uniform_N'])
                total_unif = int(d.get('total_state_uniform', N * 32))
                total_prop = int(d.get('total_state_prop', total_unif))
                key = (*key_base, N)
                if key in seen:
                    continue
                seen.add(key)
                gap, gap_status = safe_gap_close(d['ppl_unif'], d['ppl_prop'], d['ppl_full'])
                rows.append(dict(
                    model_name=job['model_name'], layer=int(job['layer']),
                    seed=int(job['seed']), uniform_N=N, group=job['group'],
                    status='completed', path=path,
                    total_unif=total_unif,
                    total_prop=total_prop,
                    budget_matched=(total_unif == total_prop),
                    ppl_full=float(d['ppl_full']),
                    ppl_unif=float(d['ppl_unif']),
                    ppl_prop=float(d['ppl_prop']),
                    gap_close=gap,
                    gap_close_status=gap_status,
                    delta_ppl=float(d['ppl_unif'] - d['ppl_prop']),
                    **{k: f.get(k) for k in ['selection_score', 'j_cv', 'tail_mass', 'j_std', 'j_median', 'j_max']},
                ))
            elif job['runner'] == 'p1_budget_sweep.py':
                for rec in d.get('records', []):
                    N = int(rec['N_unif_per_head'])
                    total_unif = int(rec.get('total_unif', N * int(d.get('n_head', 0))))
                    total_prop = int(rec.get('total_prop', total_unif))
                    key = (*key_base, N)
                    if key in seen:
                        continue
                    seen.add(key)
                    gap, gap_status = safe_gap_close(rec['ppl_unif'], rec['ppl_prop'], rec['ppl_full'])
                    rows.append(dict(
                        model_name=job['model_name'], layer=int(job['layer']),
                        seed=int(job['seed']), uniform_N=N, group=job['group'],
                        status='completed', path=path,
                        total_unif=total_unif,
                        total_prop=total_prop,
                        budget_matched=(total_unif == total_prop),
                        ppl_full=float(rec['ppl_full']),
                        ppl_unif=float(rec['ppl_unif']),
                        ppl_prop=float(rec['ppl_prop']),
                        gap_close=gap,
                        gap_close_status=gap_status,
                        delta_ppl=float(rec['ppl_unif'] - rec['ppl_prop']),
                        **{k: f.get(k) for k in ['selection_score', 'j_cv', 'tail_mass', 'j_std', 'j_median', 'j_max']},
                    ))
    return plan, rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed_all = [r for r in rows if r.get('status') == 'completed']
    completed = [r for r in completed_all if r.get('budget_matched', True)]
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in completed:
        by_group.setdefault(f"{r['model_name']}|N={r['uniform_N']}|{r['group']}", []).append(r)
    groups = []
    for key, vals in sorted(by_group.items()):
        gaps = np.asarray([v['gap_close'] for v in vals], dtype=float)
        deltas = np.asarray([v['delta_ppl'] for v in vals], dtype=float)
        finite_delta = deltas[np.isfinite(deltas)]
        groups.append(dict(
            key=key,
            n=int(len(vals)),
            gap_close_mean=float(np.nanmean(gaps)),
            gap_close_std=float(np.nanstd(gaps, ddof=1)) if len(vals) > 1 else 0.0,
            gap_close_sem=float(np.nanstd(gaps, ddof=1) / math.sqrt(np.isfinite(gaps).sum()))
            if np.isfinite(gaps).sum() > 1 else 0.0,
            delta_ppl_mean=float(np.nanmean(deltas)),
            delta_ppl_sem=float(np.nanstd(deltas, ddof=1) / math.sqrt(np.isfinite(deltas).sum()))
            if np.isfinite(deltas).sum() > 1 else 0.0,
            win_rate=float(np.mean(finite_delta > 0.0)) if finite_delta.size else float('nan'),
        ))
    layer_cells: dict[tuple[str, int, int], dict[str, Any]] = {}
    for r in completed:
        key = (r['model_name'], int(r['layer']), int(r['uniform_N']))
        cell = layer_cells.setdefault(key, {**r, 'gap_values': []})
        if np.isfinite(r.get('gap_close', float('nan'))):
            cell['gap_values'].append(float(r['gap_close']))
    corr_rows = []
    for cell in layer_cells.values():
        if cell['gap_values']:
            c = dict(cell)
            c['gap_close'] = float(np.mean(cell['gap_values']))
            corr_rows.append(c)
    corr = dict(
        selection_score_vs_gap=pearson([r['selection_score'] for r in corr_rows],
                                       [r['gap_close'] for r in corr_rows]),
        j_cv_vs_gap=pearson([r['j_cv'] for r in corr_rows],
                            [r['gap_close'] for r in corr_rows]),
        tail_mass_vs_gap=pearson([r['tail_mass'] for r in corr_rows],
                                 [r['gap_close'] for r in corr_rows]),
        n_layer_budget_cells=len(corr_rows),
    )
    return dict(
        n_planned=len(rows),
        n_completed=len(completed_all),
        n_budget_matched=len(completed),
        n_unequal_budget=len(completed_all) - len(completed),
        n_missing=sum(1 for r in rows if r.get('status') != 'completed'),
        groups=groups,
        correlations=corr,
    )


def write_table(summary: dict[str, Any], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r'\begin{tabular}{lrrrr}',
        r'\toprule',
        r'Budget-matched cell group & $n$ & mean gap-close & mean PPL gain & win rate \\',
        r'\midrule',
    ]
    for g in summary['groups']:
        model, budget, group = g['key'].split('|')
        label = f"{pretty_model(model)} / ${budget}$ / {group.replace('_', ' ')}"
        lines.append(
            f"{label} & {g['n']} & ${g['gap_close_mean']:+.2f}\\pm{g['gap_close_sem']:.2f}$ "
            f"& ${g['delta_ppl_mean']:+.2f}$ & ${100*g['win_rate']:.0f}\\%$ \\\\"
        )
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    with open(out_tex, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--plan', default='results/p1_preregister/plan.json')
    p.add_argument('--out_json', default='results/p1_preregister/summary.json')
    p.add_argument('--out_tex', default='tables/p1_preregister.tex')
    args = p.parse_args()

    plan, rows = collect(args.plan)
    summary = summarize(rows)
    out = dict(plan={k: plan[k] for k in ['protocol', 'hypotheses', 'models', 'uniform_Ns', 'seeds'] if k in plan},
               rows=rows, summary=summary)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, 'w') as f:
        json.dump(json_ready(out), f, indent=2, allow_nan=False)
    write_table(summary, args.out_tex)
    root_table = os.path.join('..', 'tables', os.path.basename(args.out_tex))
    if os.path.isdir(os.path.dirname(root_table)):
        write_table(summary, root_table)
    print(f"completed {summary['n_completed']}/{summary['n_planned']} planned cells")
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_tex}")
    print(json.dumps(json_ready(summary['correlations']), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
