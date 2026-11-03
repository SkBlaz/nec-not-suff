from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any

import numpy as np

from p1_predict_verify import per_head_diagnostic
from p1_llama import per_head_diagnostic_llama
from repro_utils import json_ready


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
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    return json.dumps(scrub(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


def file_hashes(paths: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for path in paths:
        try:
            with open(path, "rb") as f:
                out[path] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            out[path] = None
    return out


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


@dataclass
class LayerDiag:
    model_name: str
    layer: int
    j: list[int]
    coh: list[float]
    source: str

    def features(self) -> dict[str, Any]:
        arr = np.asarray(self.j, dtype=float)
        coh = np.asarray(self.coh, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std())
        med = float(np.median(arr))
        q25, q75 = np.percentile(arr, [25, 75])
        iqr = float(q75 - q25)
        cv = float(std / max(mean, 1e-9))
        top_gap = float(arr.max() - med)
        tail_mass = float(np.maximum(arr - med, 0).sum() / max(arr.sum(), 1e-9))
        return dict(
            model_name=self.model_name,
            layer=self.layer,
            source=self.source,
            n_head=int(arr.size),
            j_mean=mean,
            j_median=med,
            j_std=std,
            j_iqr=iqr,
            j_cv=cv,
            j_max=int(arr.max()),
            j_min=int(arr.min()),
            tail_mass=tail_mass,
            top_gap=top_gap,
            coh_median=float(np.nanmedian(coh)) if np.isfinite(coh).any() else None,
            j=self.j,
            coh=self.coh,
            selection_score=float(cv + 0.05 * top_gap + tail_mass),
        )


def _load_from_p1_jsons(model_name: str, n_layer_hint: int | None = None,
                        root: str = 'results/p1_predict_verify') -> list[LayerDiag]:
    safe = model_name.replace('/', '_')
    out: dict[int, LayerDiag] = {}
    for fn in sorted(os.listdir(root)) if os.path.exists(root) else []:
        if not fn.startswith(safe + '_L') or not fn.endswith('.json'):
            continue
        path = os.path.join(root, fn)
        try:
            d = json.load(open(path))
        except Exception:
            continue
        if 'j_thr_layer' not in d or 'layer' not in d:
            continue
        layer = int(d['layer'])
        if n_layer_hint is not None and not (0 <= layer < n_layer_hint):
            continue
        if layer in out:
            continue
        j = [int(x) for x in d['j_thr_layer']]
        coh = [float(x) if x is not None and x == x else float('nan')
               for x in d.get('coh_layer', [float('nan')] * len(j))]
        out[layer] = LayerDiag(model_name, layer, j, coh, source='p1_diagnostic_cache')
    return [out[k] for k in sorted(out)]


def load_layer_diagnostics(model_name: str) -> list[LayerDiag]:
    if 'llama' in model_name.lower():
        try:
            j, coh = per_head_diagnostic_llama(model_name)
            rows = []
            for layer in range(j.shape[0]):
                if (j[layer] >= 0).all():
                    rows.append(LayerDiag(
                        model_name, layer,
                        [int(x) for x in j[layer].tolist()],
                        [float(x) for x in coh[layer].tolist()],
                        source='e16_llama_gqa',
                    ))
            if len(rows) >= 8:
                return rows
        except Exception:
            pass
        rows = _load_from_p1_jsons(model_name, n_layer_hint=16)
        if rows:
            return rows
        raise FileNotFoundError(f'No diagnostic cache found for {model_name}')

    j, coh = per_head_diagnostic(model_name)
    rows = []
    for layer in range(j.shape[0]):
        if (j[layer] >= 0).all():
            rows.append(LayerDiag(
                model_name, layer,
                [int(x) for x in j[layer].tolist()],
                [float(x) for x in coh[layer].tolist()],
                source='lm_spectrum_cache',
            ))
    return rows


def select_layers(features: list[dict[str, Any]], n_high: int, n_control: int
                  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ranked = sorted(features, key=lambda x: x['selection_score'], reverse=True)
    high = ranked[:n_high]
    high_layers = {x['layer'] for x in high}
    controls_pool = [x for x in ranked if x['layer'] not in high_layers]
    controls = sorted(controls_pool, key=lambda x: (x['j_cv'], x['tail_mass'], x['j_std']))[:n_control]
    return high, controls


def make_job(model_name: str, layer: int, group: str, seed: int,
             uniform_ns: list[int], eval_texts_file: str | None,
             calibration_texts_file: str | None, max_T: int, steps: int,
             d_qk_proj: int, out_dir: str) -> dict[str, Any]:
    safe_group = f'{group}_seed{seed}'
    run_dir = os.path.join(out_dir, 'runs', safe_group)
    common = [
        '--model_name', model_name,
        '--layer', str(layer),
        '--max_T', str(max_T),
        '--steps', str(steps),
        '--d_qk_proj', str(d_qk_proj),
        '--seed', str(seed),
        '--out_dir', run_dir,
    ]
    if eval_texts_file:
        common += ['--eval_texts_file', eval_texts_file]
    if calibration_texts_file:
        common += ['--calibration_texts_file', calibration_texts_file]
    else:
        common += ['--calibration_texts_file', '']

    if 'llama' in model_name.lower():
        jobs = []
        for N in uniform_ns:
            cmd = ['python', '-u', 'p1_llama.py'] + common + [
                '--uniform_N', str(N),
                '--N_floor', str(max(1, N - 1) if N <= 2 else max(2, N // 2)),
                '--lr', '1e-3',
            ]
            jobs.append(dict(
                model_name=model_name, layer=layer, group=group, seed=seed,
                uniform_N=N, runner='p1_llama.py', out_dir=run_dir, cmd=cmd,
            ))
        return dict(kind='expanded', jobs=jobs)

    budgets = ','.join(str(N * 12) for N in uniform_ns)
    cmd = ['python', '-u', 'p1_budget_sweep.py'] + common + [
        '--budgets', budgets,
        '--N_floor', '2',
        '--lr', '1e-3',
    ]
    return dict(kind='single', jobs=[dict(
        model_name=model_name, layer=layer, group=group, seed=seed,
        uniform_Ns=uniform_ns, budgets=[N * 12 for N in uniform_ns],
        runner='p1_budget_sweep.py', out_dir=run_dir, cmd=cmd,
    )])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--models', default='unsloth/Llama-3.2-1B,EleutherAI/pythia-160m')
    p.add_argument('--n-high', type=int, default=3)
    p.add_argument('--n-control', type=int, default=3)
    p.add_argument('--uniform-Ns', default='2,4')
    p.add_argument('--seeds', default='0,1,2')
    p.add_argument('--max_T', type=int, default=256)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--d_qk_proj', type=int, default=16)
    p.add_argument('--eval_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--calibration_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--out_dir', default='results/p1_preregister')
    args = p.parse_args()

    models = [m.strip() for m in args.models.split(',') if m.strip()]
    uniform_ns = [int(x) for x in args.uniform_Ns.split(',') if x.strip()]
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    all_features: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    for model_name in models:
        diags = load_layer_diagnostics(model_name)
        feats = [d.features() for d in diags]
        high, controls = select_layers(feats, args.n_high, args.n_control)
        for group, rows in [('high_heterogeneity', high), ('homogeneous_control', controls)]:
            for row in rows:
                row = dict(row)
                row['group'] = group
                selections.append(row)
                for seed in seeds:
                    expanded = make_job(
                        model_name, int(row['layer']), group, seed, uniform_ns,
                        args.eval_texts_file if args.eval_texts_file else None,
                        args.calibration_texts_file,
                        args.max_T, args.steps, args.d_qk_proj, args.out_dir,
                    )
                    jobs.extend(expanded['jobs'])
        all_features.extend(feats)

    plan = dict(
        protocol='p1_preregistered_predictive_validation',
        hypotheses=[
            'H1: high-heterogeneity diagnostic layers have larger prop-vs-uniform gap-close than homogeneous controls.',
            'H2: diagnostic heterogeneity (j_cv / tail_mass) predicts prop-vs-uniform gap-close across completed cells.',
            'H3: held-out PPL signs are reported for every planned cell; missing/failed cells are counted explicitly.',
        ],
        selection_rule='Select top n_high layers per model by selection_score=j_cv+0.05*top_gap+tail_mass; select n_control lowest-heterogeneity remaining layers as controls.',
        models=models,
        uniform_Ns=uniform_ns,
        seeds=seeds,
        max_T=args.max_T,
        steps=args.steps,
        d_qk_proj=args.d_qk_proj,
        eval_texts_file=args.eval_texts_file,
        calibration_texts_file=args.calibration_texts_file,
        source_commit=git_commit(),
        source_hashes=file_hashes([
            'p1_preregister.py',
            'p1_predict_verify.py',
            'p1_llama.py',
            'p1_budget_sweep.py',
        ]),
        all_layer_features=all_features,
        selected_cells=selections,
        n_jobs=len(jobs),
    )
    plan['plan_hash'] = sha256_json(plan)
    for job in jobs:
        job['plan_hash'] = plan['plan_hash']
        job['job_hash'] = sha256_json(job)
        job['cmd'] += ['--plan_hash', job['plan_hash'], '--job_hash', job['job_hash']]
    plan['jobs_hash'] = sha256_json(jobs)
    with open(os.path.join(args.out_dir, 'plan.json'), 'w') as f:
        json.dump(json_ready(plan), f, indent=2, allow_nan=False)
    with open(os.path.join(args.out_dir, 'jobs.jsonl'), 'w') as f:
        for job in jobs:
            f.write(json.dumps(json_ready(job), allow_nan=False) + '\n')
    print(f'wrote {args.out_dir}/plan.json')
    print(f'wrote {args.out_dir}/jobs.jsonl ({len(jobs)} jobs)')
    for row in selections:
        print(f"{row['model_name']} L{row['layer']:02d} {row['group']}: "
              f"score={row['selection_score']:.3f} cv={row['j_cv']:.3f} "
              f"max={row['j_max']} med={row['j_median']:.1f}")


if __name__ == '__main__':
    main()
