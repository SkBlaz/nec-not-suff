from __future__ import annotations
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from p1_predict_verify import (
    CALIBRATION_TEXTS, EVAL_TEXTS,
    select_calibration_eval_texts,
    per_head_diagnostic, proportional_widths, uniform_widths,
    train_per_head_surrogate, _Capture, SurrogateAttention,
    compute_perplexity,
)
from repro_utils import json_ready, safe_gap_close, set_reproducible


def run_layer(args):
    repro = set_reproducible(args.seed, deterministic=not args.nondeterministic)
    device = args.device
    calibration_texts, eval_texts = select_calibration_eval_texts(
        args.calibration_texts_file, args.eval_texts_file,
        args.calibration_max_texts, args.eval_max_texts,
    )
    print(f'Using {len(calibration_texts)} calibration texts and {len(eval_texts)} eval texts')
    print(f'Loading {args.model_name}...')
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, dtype=torch.float32, attn_implementation='eager'
    ).to(device).eval()
    n_head = model.config.num_attention_heads
    head_dim = model.config.hidden_size // n_head

    j_thr, _ = per_head_diagnostic(args.model_name)
    layer_idx = args.layer
    j_thr_layer = j_thr[layer_idx]

    cap = _Capture(head_dim=head_dim, n_head=n_head,
                    scaling=1.0 / math.sqrt(head_dim))
    original_attn = model.gpt_neox.layers[layer_idx].attention
    orig_forward = cap.hook_attention(original_attn)
    print('Capturing calibration...')
    for text in calibration_texts:
        enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_T)
        input_ids = enc['input_ids'].to(device)
        attn_mask = enc['attention_mask'].to(device)
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    original_attn.forward = orig_forward

    ppl_full, _ = compute_perplexity(model, tokenizer, eval_texts,
                                      max_T=args.max_T, device=device)
    print(f'PPL full={ppl_full:.4f}')

    def train_layer(N_per_head: np.ndarray, tag: str) -> dict:
        ssms = []
        q_projs = []
        k_projs = []
        for h in range(n_head):
            Qs = [q[h] for q in cap.q]
            Ks = [k[h] for k in cap.k]
            Vs = [v[h] for v in cap.v]
            Ys = [y[h] for y in cap.y]
            ssm, info = train_per_head_surrogate(
                Qs, Ks, Vs, Ys, N=int(N_per_head[h]),
                d_qk_proj=args.d_qk_proj, steps=args.steps, lr=args.lr,
                device=device, seed=args.seed,
            )
            ssms.append(ssm)
            q_projs.append(info['Qproj_W'].to(device))
            k_projs.append(info['Kproj_W'].to(device))
        return dict(ssms=ssms, q_projs=q_projs, k_projs=k_projs)

    def swap_in(s):
        sa = SurrogateAttention(original_attn, ssms=s['ssms'],
                                q_projs=s['q_projs'], k_projs=s['k_projs'],
                                head_dim=head_dim, n_head=n_head,
                                scaling=1.0 / math.sqrt(head_dim))
        sa = sa.to(device).eval()
        model.gpt_neox.layers[layer_idx].attention = sa

    out_records = []
    budgets = [int(b) for b in args.budgets.split(',')]
    print(f'Sweeping budgets: {budgets}')
    for B in budgets:
        N_per_head_unif = max(args.N_floor, int(round(B / n_head)))
        N_unif = uniform_widths(N_per_head_unif, n_head)
        N_prop = proportional_widths(j_thr_layer, total_budget=int(N_unif.sum()),
                                      N_floor=args.N_floor, N_cap=args.N_cap)
        print(f'B={B}  N_unif={N_per_head_unif} (total {int(N_unif.sum())})  '
              f'N_prop={N_prop.tolist()} (total {int(N_prop.sum())})')
        t0 = time.time()
        s_prop = train_layer(N_prop, f'prop-B{B}')
        s_unif = train_layer(N_unif, f'unif-B{B}')
        swap_in(s_prop)
        ppl_prop, _ = compute_perplexity(model, tokenizer, eval_texts,
                                          max_T=args.max_T, device=device)
        swap_in(s_unif)
        ppl_unif, _ = compute_perplexity(model, tokenizer, eval_texts,
                                          max_T=args.max_T, device=device)
        model.gpt_neox.layers[layer_idx].attention = original_attn
        gap_close, gap_status = safe_gap_close(ppl_unif, ppl_prop, ppl_full)
        out_records.append(dict(
            budget=B,
            total_unif=int(N_unif.sum()),
            total_prop=int(N_prop.sum()),
            N_unif_per_head=int(N_per_head_unif),
            N_prop=N_prop.tolist(),
            ppl_full=float(ppl_full),
            ppl_unif=float(ppl_unif),
            ppl_prop=float(ppl_prop),
            gap_close_prop_vs_unif=gap_close,
            gap_close_status=gap_status,
            wall=time.time() - t0,
        ))
        print(f'  ppl_full={ppl_full:.3f} ppl_unif={ppl_unif:.3f} '
              f'ppl_prop={ppl_prop:.3f}  gap-close={gap_close:+.3f}')

    out = dict(
        model_name=args.model_name, layer=layer_idx, j_thr_layer=j_thr_layer.tolist(),
        calibration_texts_file=args.calibration_texts_file,
        eval_texts_file=args.eval_texts_file,
        plan_hash=args.plan_hash,
        job_hash=args.job_hash,
        reproducibility=repro,
        n_calibration_texts=len(calibration_texts),
        n_eval_texts=len(eval_texts),
        n_head=n_head, head_dim=head_dim, max_T=args.max_T, steps=args.steps,
        records=out_records,
    )
    safe = args.model_name.replace('/', '_')
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f'{safe}_L{layer_idx}_budget.json')
    with open(out_path, 'w') as f:
        json.dump(json_ready(out), f, indent=2, allow_nan=False)
    print(f'Saved {out_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', default='EleutherAI/pythia-160m')
    p.add_argument('--layer', type=int, required=True)
    p.add_argument('--budgets', default='48,72,96,120,168')
    p.add_argument('--max_T', type=int, default=256)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--N_floor', type=int, default=2)
    p.add_argument('--N_cap', type=int, default=64)
    p.add_argument('--d_qk_proj', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out_dir', default='results/p1_predict_verify')
    p.add_argument('--calibration_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--eval_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--calibration_max_texts', type=int, default=0)
    p.add_argument('--eval_max_texts', type=int, default=0)
    p.add_argument('--plan_hash', default=None)
    p.add_argument('--job_hash', default=None)
    p.add_argument('--nondeterministic', action='store_true',
                   help='Permit nondeterministic CUDA kernels and TF32 for exploratory speed runs.')
    args = p.parse_args()
    run_layer(args)


if __name__ == '__main__':
    main()
