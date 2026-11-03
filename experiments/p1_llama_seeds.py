import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from p1_predict_verify import (
    CALIBRATION_TEXTS, EVAL_TEXTS,
    select_calibration_eval_texts,
    proportional_widths, uniform_widths, train_per_head_surrogate,
    compute_perplexity,
)
from p1_llama import (
    _LlamaCapture, LlamaSurrogateAttention, diagnostic_from_capture,
)
from repro_utils import json_ready, safe_gap_close, set_reproducible


def run_one_seed(model, tokenizer, layer_idx: int, Ns, seed: int,
                 max_T: int, steps: int, lr: float,
                 d_qk_proj: int, N_cap: int, device: str,
                 calibration_texts: list[str], eval_texts: list[str]):
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q
    cap = _LlamaCapture(head_dim=head_dim, n_q_head=n_q, n_kv_head=n_kv)
    original_attn = model.model.layers[layer_idx].self_attn
    orig_forward = cap.hook_attention(original_attn)
    for text in calibration_texts:
        enc = tokenizer(text, return_tensors='pt',
                        truncation=True, max_length=max_T)
        with torch.no_grad():
            _ = model(input_ids=enc['input_ids'].to(device),
                       attention_mask=enc['attention_mask'].to(device),
                       use_cache=False)
    original_attn.forward = orig_forward
    j_thr_layer = diagnostic_from_capture(cap.A, threshold=0.1)
    ppl_full, _ = compute_perplexity(model, tokenizer, eval_texts,
                                       max_T=max_T, device=device)
    records = []
    for N in Ns:
        floor = max(1, N - 1) if N <= 2 else max(2, N // 2)
        target_total = N * n_q
        N_unif = uniform_widths(N, n_q)
        N_prop = proportional_widths(j_thr_layer, target_total,
                                       N_floor=floor, N_cap=N_cap)

        def train_layer(N_per_head: np.ndarray):
            ssms, q_projs, k_projs = [], [], []
            for h in range(n_q):
                Qs = [q[h] for q in cap.q]
                Ks = [k[h] for k in cap.k]
                Vs = [v[h] for v in cap.v]
                Ys = [y[h] for y in cap.y]
                ssm, info = train_per_head_surrogate(
                    Qs, Ks, Vs, Ys, N=int(N_per_head[h]),
                    d_qk_proj=d_qk_proj, steps=steps, lr=lr,
                    device=device, seed=seed,
                )
                ssms.append(ssm)
                q_projs.append(info['Qproj_W'].to(device))
                k_projs.append(info['Kproj_W'].to(device))
            return ssms, q_projs, k_projs

        def swap_in(ssms, q_projs, k_projs):
            sa = LlamaSurrogateAttention(original_attn, ssms=ssms,
                                          q_projs=q_projs, k_projs=k_projs,
                                          head_dim=head_dim, n_q_head=n_q,
                                          n_kv_head=n_kv)
            sa = sa.to(device).eval()
            model.model.layers[layer_idx].self_attn = sa

        s_prop = train_layer(N_prop)
        s_unif = train_layer(N_unif)
        swap_in(*s_prop)
        ppl_prop, _ = compute_perplexity(model, tokenizer, eval_texts,
                                           max_T=max_T, device=device)
        swap_in(*s_unif)
        ppl_unif, _ = compute_perplexity(model, tokenizer, eval_texts,
                                           max_T=max_T, device=device)
        model.model.layers[layer_idx].self_attn = original_attn
        gap, gap_status = safe_gap_close(ppl_unif, ppl_prop, ppl_full)
        records.append(dict(
            uniform_N=N, N_floor=floor, seed=seed,
            total=int(N_unif.sum()),
            ppl_full=float(ppl_full),
            ppl_prop=float(ppl_prop),
            ppl_unif=float(ppl_unif),
            gap_close=gap,
            gap_close_status=gap_status,
        ))
        print(f'  seed={seed} N={N} full={ppl_full:.3f} '
              f'prop={ppl_prop:.3f} unif={ppl_unif:.3f} gap={gap:+.3f}',
              flush=True)
    return records, j_thr_layer.tolist()


def aggregate(per_seed_records, Ns, seeds):
    out = []
    for N in Ns:
        rows = [r for seed_rows in per_seed_records for r in seed_rows
                if r['uniform_N'] == N]
        if not rows:
            continue
        ppl_prop = np.array([r['ppl_prop'] for r in rows])
        ppl_unif = np.array([r['ppl_unif'] for r in rows])
        ppl_full = np.array([r['ppl_full'] for r in rows])
        gap_close = np.array([r['gap_close'] for r in rows])
        out.append(dict(
            uniform_N=N,
            n_seeds=len(rows),
            ppl_full_mean=float(ppl_full.mean()),
            ppl_full_std=float(ppl_full.std(ddof=1)) if len(ppl_full) > 1 else 0.0,
            ppl_prop_mean=float(ppl_prop.mean()),
            ppl_prop_std=float(ppl_prop.std(ddof=1)) if len(ppl_prop) > 1 else 0.0,
            ppl_unif_mean=float(ppl_unif.mean()),
            ppl_unif_std=float(ppl_unif.std(ddof=1)) if len(ppl_unif) > 1 else 0.0,
            gap_close_mean=float(gap_close.mean()),
            gap_close_std=float(gap_close.std(ddof=1)) if len(gap_close) > 1 else 0.0,
            ppl_prop_per_seed=ppl_prop.tolist(),
            ppl_unif_per_seed=ppl_unif.tolist(),
            gap_close_per_seed=gap_close.tolist(),
            seeds=[r['seed'] for r in rows],
        ))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', default='unsloth/Llama-3.2-1B')
    p.add_argument('--layer', type=int, default=0)
    p.add_argument('--Ns', default='2,3,4,6')
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--max_T', type=int, default=256)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--N_cap', type=int, default=64)
    p.add_argument('--d_qk_proj', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out_dir', default='results/p1_predict_verify')
    p.add_argument('--calibration_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--eval_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--calibration_max_texts', type=int, default=0)
    p.add_argument('--eval_max_texts', type=int, default=0)
    p.add_argument('--nondeterministic', action='store_true',
                   help='Permit nondeterministic CUDA kernels and TF32 for exploratory speed runs.')
    args = p.parse_args()

    device = args.device
    calibration_texts, eval_texts = select_calibration_eval_texts(
        args.calibration_texts_file, args.eval_texts_file,
        args.calibration_max_texts, args.eval_max_texts,
    )
    print(f'Using {len(calibration_texts)} calibration texts and {len(eval_texts)} eval texts')
    print(f'Loading {args.model_name}...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, dtype=torch.float32, attn_implementation='eager',
    ).to(device).eval()

    Ns = [int(x) for x in args.Ns.split(',')]
    seeds = [int(s) for s in args.seeds.split(',')]
    per_seed = []
    j_thr = None
    t0 = time.time()
    for seed in seeds:
        repro = set_reproducible(seed, deterministic=not args.nondeterministic)
        print(f'=== seed {seed} ===', flush=True)
        recs, jt = run_one_seed(model, tokenizer, args.layer, Ns, seed,
                                  args.max_T, args.steps, args.lr,
                                  args.d_qk_proj, args.N_cap, device,
                                  calibration_texts, eval_texts)
        per_seed.append(recs)
        j_thr = jt
        print(f'  cumulative wall: {time.time() - t0:.0f}s', flush=True)

    summary = aggregate(per_seed, Ns, seeds)
    out = dict(
        model_name=args.model_name,
        layer=args.layer,
        seeds=seeds,
        Ns=Ns,
        calibration_texts_file=args.calibration_texts_file,
        eval_texts_file=args.eval_texts_file,
        n_calibration_texts=len(calibration_texts),
        n_eval_texts=len(eval_texts),
        j_thr_layer=j_thr,
        reproducibility=repro,
        per_seed_records=per_seed,
        summary=summary,
    )
    safe = args.model_name.replace('/', '_')
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir,
                              f'{safe}_L{args.layer}_curve_seeds.json')
    with open(out_path, 'w') as f:
        json.dump(json_ready(out), f, indent=2, allow_nan=False)
    print(f'Saved {out_path}')
    print()
    print('=== summary ===')
    for s in summary:
        print(
            f"N={s['uniform_N']:>2} (n={s['n_seeds']}): "
            f"full={s['ppl_full_mean']:.3f}, "
            f"prop={s['ppl_prop_mean']:.3f}\u00b1{s['ppl_prop_std']:.3f}, "
            f"unif={s['ppl_unif_mean']:.3f}\u00b1{s['ppl_unif_std']:.3f}, "
            f"gap={s['gap_close_mean']:+.3f}\u00b1{s['gap_close_std']:.3f}"
        )


if __name__ == '__main__':
    main()
