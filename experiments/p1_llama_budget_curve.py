import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from p1_predict_verify import (
    CALIBRATION_TEXTS, EVAL_TEXTS,
    select_texts,
    proportional_widths, uniform_widths, train_per_head_surrogate,
    compute_perplexity,
)
from p1_llama import (
    _LlamaCapture, LlamaSurrogateAttention, diagnostic_from_capture,
)
from repro_utils import json_ready


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', default='unsloth/Llama-3.2-1B')
    p.add_argument('--layer', type=int, default=0)
    p.add_argument('--Ns', default='1,2,3,4,6,8')
    p.add_argument('--max_T', type=int, default=256)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--N_cap', type=int, default=64)
    p.add_argument('--d_qk_proj', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out_dir', default='results/p1_predict_verify')
    p.add_argument('--calibration_texts_file', default=None)
    p.add_argument('--eval_texts_file', default=None)
    p.add_argument('--calibration_max_texts', type=int, default=0)
    p.add_argument('--eval_max_texts', type=int, default=0)
    args = p.parse_args()

    device = args.device
    calibration_texts = select_texts(CALIBRATION_TEXTS, args.calibration_texts_file,
                                     max_texts=args.calibration_max_texts)
    eval_texts = select_texts(EVAL_TEXTS, args.eval_texts_file,
                              max_texts=args.eval_max_texts)
    print(f'Using {len(calibration_texts)} calibration texts and {len(eval_texts)} eval texts')
    print(f'Loading {args.model_name}...')
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, dtype=torch.float32, attn_implementation='eager'
    ).to(device).eval()
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q

    cap = _LlamaCapture(head_dim=head_dim, n_q_head=n_q, n_kv_head=n_kv)
    original_attn = model.model.layers[args.layer].self_attn
    orig_forward = cap.hook_attention(original_attn)
    print('Capturing calibration...')
    for text in calibration_texts:
        enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_T)
        with torch.no_grad():
            _ = model(input_ids=enc['input_ids'].to(device),
                       attention_mask=enc['attention_mask'].to(device),
                       use_cache=False)
    original_attn.forward = orig_forward
    j_thr_layer = diagnostic_from_capture(cap.A, threshold=0.1)

    ppl_full, _ = compute_perplexity(model, tokenizer, eval_texts,
                                       max_T=args.max_T, device=device)
    print(f'L{args.layer}: j_thr={j_thr_layer.tolist()}')
    print(f'PPL full = {ppl_full:.4f}')

    Ns = [int(x) for x in args.Ns.split(',')]
    records = []

    def train_layer(N_per_head: np.ndarray, tag: str):
        ssms = []
        q_projs = []
        k_projs = []
        for h in range(n_q):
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
        return ssms, q_projs, k_projs

    def swap_in(ssms, q_projs, k_projs):
        sa = LlamaSurrogateAttention(original_attn, ssms=ssms,
                                       q_projs=q_projs, k_projs=k_projs,
                                       head_dim=head_dim, n_q_head=n_q,
                                       n_kv_head=n_kv)
        sa = sa.to(device).eval()
        model.model.layers[args.layer].self_attn = sa

    for N in Ns:
        floor = max(1, N - 1) if N <= 2 else max(2, N // 2)
        target_total = N * n_q
        N_unif = uniform_widths(N, n_q)
        N_prop = proportional_widths(j_thr_layer, target_total,
                                       N_floor=floor, N_cap=args.N_cap)
        t0 = time.time()
        s_prop = train_layer(N_prop, f'prop-N{N}')
        s_unif = train_layer(N_unif, f'unif-N{N}')
        swap_in(*s_prop)
        ppl_prop, _ = compute_perplexity(model, tokenizer, eval_texts,
                                           max_T=args.max_T, device=device)
        swap_in(*s_unif)
        ppl_unif, _ = compute_perplexity(model, tokenizer, eval_texts,
                                           max_T=args.max_T, device=device)
        model.model.layers[args.layer].self_attn = original_attn
        gap = float((ppl_unif - ppl_prop) / max(ppl_unif - ppl_full, 1e-9))
        records.append(dict(
            uniform_N=N, N_floor=floor,
            total=int(N_unif.sum()),
            N_prop=N_prop.tolist(),
            ppl_full=float(ppl_full),
            ppl_prop=float(ppl_prop),
            ppl_unif=float(ppl_unif),
            gap_close=gap,
            wall=time.time() - t0,
        ))
        print(f'N={N} floor={floor}: full={ppl_full:.3f} prop={ppl_prop:.3f} '
              f'unif={ppl_unif:.3f} gap={gap:+.3f}')

    out = dict(model_name=args.model_name, layer=args.layer,
                calibration_texts_file=args.calibration_texts_file,
                eval_texts_file=args.eval_texts_file,
                n_calibration_texts=len(calibration_texts),
                n_eval_texts=len(eval_texts),
                j_thr_layer=j_thr_layer.tolist(),
                records=records)
    safe = args.model_name.replace('/', '_')
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f'{safe}_L{args.layer}_curve.json')
    with open(out_path, 'w') as f:
        json.dump(json_ready(out), f, indent=2, allow_nan=False)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
