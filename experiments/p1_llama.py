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
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from model import ValueLinearSSM
from p1_predict_verify import (
    CALIBRATION_TEXTS, EVAL_TEXTS,
    select_calibration_eval_texts,
    proportional_widths, uniform_widths,
    train_per_head_surrogate,
    compute_perplexity,
)
from repro_utils import json_ready, safe_gap_close, set_reproducible


def diagnostic_from_capture(A_list: list[torch.Tensor], threshold: float = 0.1
                              ) -> np.ndarray:
    from spectrum import semiseparable_spectrum
    n_head = A_list[0].shape[0]
    js = np.zeros((n_head, len(A_list)), dtype=np.int32)
    for pi, A in enumerate(A_list):
        for h in range(n_head):
            Ah = A[h].numpy().astype(np.float32)
            T = Ah.shape[0]
            spec = semiseparable_spectrum(Ah, n_top=min(64, T - 2))
            sigma1 = max(spec[0], 1e-12)
            ratio = spec / sigma1
            mask = ratio <= threshold
            js[h, pi] = int(np.argmax(mask) + 1) if mask.any() else int(spec.shape[0])
    return np.median(js, axis=1).astype(np.int32)


def per_head_diagnostic_llama(model_name: str, threshold: float = 0.1
                               ) -> tuple[np.ndarray, np.ndarray]:
    safe = model_name.replace('/', '_')
    candidates = [
        f'results/e16_llama_gqa/{safe}.json',
        f'results/e16/{safe}.json',
    ]
    rec_path = None
    for c in candidates:
        if os.path.exists(c):
            rec_path = c
            break
    if rec_path is None:
        raise FileNotFoundError(f'No spectrum cache for {model_name}')
    data = json.load(open(rec_path))
    n_layer = data['n_layer']
    n_head = data['n_head']
    by_lh: dict[tuple[int, int], list[dict]] = {}
    for r in data['records']:
        by_lh.setdefault((r['layer'], r['head']), []).append(r)
    j_thr = np.full((n_layer, n_head), -1, dtype=np.int32)
    coh = np.full((n_layer, n_head), np.nan, dtype=np.float32)
    for (li, hi), recs in by_lh.items():
        js = []
        cohs = []
        for r in recs:
            spec = np.asarray(r['spectrum'], dtype=np.float64)
            sigma1 = max(spec[0], 1e-12)
            ratio = spec / sigma1
            mask = ratio <= threshold
            if mask.any():
                js.append(int(np.argmax(mask) + 1))
            else:
                js.append(int(spec.shape[0]))
            cohs.append(float(r.get('coherence_median', np.nan)))
        if js:
            j_thr[li, hi] = int(np.median(js))
            coh[li, hi] = float(np.nanmedian(cohs))
    return j_thr, coh


class _LlamaCapture:
    def __init__(self, head_dim: int, n_q_head: int, n_kv_head: int):
        self.head_dim = head_dim
        self.n_q_head = n_q_head
        self.n_kv_head = n_kv_head
        self.heads_per_kv = n_q_head // n_kv_head
        self.q: list[torch.Tensor] = []
        self.k: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        self.y: list[torch.Tensor] = []
        self.A: list[torch.Tensor] = []

    def hook_attention(self, attn_module: nn.Module):
        orig_forward = attn_module.forward
        n_q = self.n_q_head
        n_kv = self.n_kv_head
        head_dim = self.head_dim
        cap = self

        def patched(hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, **kwargs):
            input_shape = hidden_states.shape[:-1]
            B, T = input_shape
            q = attn_module.q_proj(hidden_states).view(B, T, n_q, head_dim).transpose(1, 2)
            k = attn_module.k_proj(hidden_states).view(B, T, n_kv, head_dim).transpose(1, 2)
            v = attn_module.v_proj(hidden_states).view(B, T, n_kv, head_dim).transpose(1, 2)
            cos, sin = position_embeddings
            q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
            heads_per_kv = n_q // n_kv
            k_exp = k_rot.repeat_interleave(heads_per_kv, dim=1)
            v_exp = v.repeat_interleave(heads_per_kv, dim=1)
            scale = 1.0 / math.sqrt(head_dim)
            scores = torch.matmul(q_rot, k_exp.transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones(T, T, device=hidden_states.device,
                                         dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float('-inf'))
            A = F.softmax(scores, dim=-1)
            ctx = torch.matmul(A, v_exp)
            cap.q.append(q_rot[0].detach().cpu())
            cap.k.append(k_exp[0].detach().cpu())
            cap.v.append(v_exp[0].detach().cpu())
            cap.y.append(ctx[0].detach().cpu())
            cap.A.append(A[0].detach().cpu())
            attn_output = ctx.transpose(1, 2).reshape(B, T, n_q * head_dim).contiguous()
            attn_output = attn_module.o_proj(attn_output)
            return attn_output, A

        attn_module.forward = patched
        return orig_forward


class LlamaSurrogateAttention(nn.Module):
    def __init__(self, original_attn: nn.Module,
                 ssms: list[ValueLinearSSM],
                 q_projs: list[torch.Tensor],
                 k_projs: list[torch.Tensor],
                 head_dim: int, n_q_head: int, n_kv_head: int,
                 output_clip: float = 32.0):
        super().__init__()
        self.q_proj = original_attn.q_proj
        self.k_proj = original_attn.k_proj
        self.v_proj = original_attn.v_proj
        self.o_proj = original_attn.o_proj
        self.ssms = nn.ModuleList(ssms)
        self.register_buffer('q_proj_stack', torch.stack(q_projs))
        self.register_buffer('k_proj_stack', torch.stack(k_projs))
        self.head_dim = head_dim
        self.n_q_head = n_q_head
        self.n_kv_head = n_kv_head
        self.heads_per_kv = n_q_head // n_kv_head
        self.output_clip = output_clip

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        B, T = input_shape
        q = self.q_proj(hidden_states).view(B, T, self.n_q_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        k_exp = k_rot.repeat_interleave(self.heads_per_kv, dim=1)
        v_exp = v.repeat_interleave(self.heads_per_kv, dim=1)
        per_head_outputs = []
        for h in range(self.n_q_head):
            qh = q_rot[:, h, :, :]
            kh = k_exp[:, h, :, :]
            vh = v_exp[:, h, :, :]
            qh_proj = qh @ self.q_proj_stack[h]
            kh_proj = kh @ self.k_proj_stack[h]
            qh_proj = qh_proj / (qh_proj.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
            kh_proj = kh_proj / (kh_proj.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
            yh = self.ssms[h](qh_proj, kh_proj, vh)
            yh = torch.nan_to_num(yh, nan=0.0, posinf=0.0, neginf=0.0)
            yh = torch.clamp(yh, -self.output_clip, self.output_clip)
            per_head_outputs.append(yh)
        y = torch.stack(per_head_outputs, dim=1)
        y = y.transpose(1, 2).reshape(B, T, self.n_q_head * self.head_dim).contiguous()
        out = self.o_proj(y)
        return out, None


def run_one(args):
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
    dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, dtype=dtype, attn_implementation='eager'
    ).to(device).eval()
    n_q_head = model.config.num_attention_heads
    n_kv_head = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q_head
    print(f'  n_layer={model.config.num_hidden_layers}  n_q={n_q_head}  '
          f'n_kv={n_kv_head}  head_dim={head_dim}')

    layer_idx = args.layer
    try:
        j_thr_cached, coh = per_head_diagnostic_llama(args.model_name)
        j_thr_layer_cached = j_thr_cached[layer_idx]
        if (j_thr_layer_cached < 0).any():
            print(f'Layer {layer_idx} not fully in cache; will compute on-the-fly')
            j_thr_layer_cached = None
            coh_layer = np.full(n_q_head, np.nan, dtype=np.float32)
        else:
            coh_layer = coh[layer_idx]
    except Exception as e:
        print(f'Cache miss ({e}); will compute on-the-fly')
        j_thr_layer_cached = None
        coh_layer = np.full(n_q_head, np.nan, dtype=np.float32)

    cap = _LlamaCapture(head_dim=head_dim, n_q_head=n_q_head, n_kv_head=n_kv_head)
    original_attn = model.model.layers[layer_idx].self_attn
    orig_forward = cap.hook_attention(original_attn)
    print('Capturing calibration...')
    for text in calibration_texts:
        enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_T)
        input_ids = enc['input_ids'].to(device)
        attn_mask = enc['attention_mask'].to(device)
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    original_attn.forward = orig_forward

    if j_thr_layer_cached is None:
        print('Computing diagnostic from captured attention matrices...')
        j_thr_layer = diagnostic_from_capture(cap.A, threshold=0.1)
    else:
        j_thr_layer = j_thr_layer_cached.astype(np.int32)
    print(f'Layer {layer_idx}: j_thr={j_thr_layer.tolist()}')

    avg_per_head = args.uniform_N
    target_total = avg_per_head * n_q_head
    N_unif = uniform_widths(avg_per_head, n_q_head)
    N_prop = proportional_widths(j_thr_layer, target_total,
                                  N_floor=args.N_floor, N_cap=args.N_cap)
    print(f'  N_unif={avg_per_head} (total {int(N_unif.sum())})')
    print(f'  N_prop={N_prop.tolist()} (total {int(N_prop.sum())})')

    ppl_full, _ = compute_perplexity(model, tokenizer, eval_texts,
                                      max_T=args.max_T, device=device)
    print(f'PPL full = {ppl_full:.4f}')

    def train_layer(N_per_head: np.ndarray, tag: str) -> dict:
        ssms = []
        q_projs = []
        k_projs = []
        per_head_info = []
        for h in range(n_q_head):
            Qs = [q[h] for q in cap.q]
            Ks = [k[h] for k in cap.k]
            Vs = [v[h] for v in cap.v]
            Ys = [y[h] for y in cap.y]
            t0 = time.time()
            ssm, info = train_per_head_surrogate(
                Qs, Ks, Vs, Ys, N=int(N_per_head[h]),
                d_qk_proj=args.d_qk_proj, steps=args.steps, lr=args.lr,
                device=device, seed=args.seed,
            )
            ssms.append(ssm)
            q_projs.append(info['Qproj_W'].to(device))
            k_projs.append(info['Kproj_W'].to(device))
            per_head_info.append(dict(N=int(N_per_head[h]),
                                       j_thr=int(j_thr_layer[h]),
                                       final_loss=info['final_loss'],
                                       wall=time.time() - t0))
            if h % 8 == 0:
                print(f'  [{tag}] head {h}/{n_q_head} N={int(N_per_head[h])} '
                      f'loss={info["final_loss"]:.4e}')
        return dict(ssms=ssms, q_projs=q_projs, k_projs=k_projs,
                    per_head_info=per_head_info)

    print('Training PROP surrogates...')
    surr_prop = train_layer(N_prop, 'prop')
    print('Training UNIF surrogates...')
    surr_unif = train_layer(N_unif, 'unif')

    def swap_in(s):
        sa = LlamaSurrogateAttention(original_attn, ssms=s['ssms'],
                                      q_projs=s['q_projs'], k_projs=s['k_projs'],
                                      head_dim=head_dim, n_q_head=n_q_head,
                                      n_kv_head=n_kv_head)
        sa = sa.to(device).eval()
        model.model.layers[layer_idx].self_attn = sa

    swap_in(surr_prop)
    ppl_prop, _ = compute_perplexity(model, tokenizer, eval_texts,
                                       max_T=args.max_T, device=device)
    swap_in(surr_unif)
    ppl_unif, _ = compute_perplexity(model, tokenizer, eval_texts,
                                       max_T=args.max_T, device=device)
    model.model.layers[layer_idx].self_attn = original_attn

    gap_close, gap_status = safe_gap_close(ppl_unif, ppl_prop, ppl_full)
    out = dict(
        model_name=args.model_name,
        layer=layer_idx,
        n_q_head=n_q_head, n_kv_head=n_kv_head, head_dim=head_dim,
        max_T=args.max_T, steps=args.steps, lr=args.lr,
        calibration_texts_file=args.calibration_texts_file,
        eval_texts_file=args.eval_texts_file,
        plan_hash=args.plan_hash,
        job_hash=args.job_hash,
        reproducibility=repro,
        n_calibration_texts=len(calibration_texts),
        n_eval_texts=len(eval_texts),
        N_floor=args.N_floor, N_cap=args.N_cap,
        d_qk_proj=args.d_qk_proj, uniform_N=avg_per_head,
        j_thr_layer=j_thr_layer.tolist(),
        coh_layer=coh_layer.tolist(),
        N_uniform=N_unif.tolist(), N_prop=N_prop.tolist(),
        total_state_uniform=int(N_unif.sum()),
        total_state_prop=int(N_prop.sum()),
        ppl_full=float(ppl_full),
        ppl_prop=float(ppl_prop),
        ppl_unif=float(ppl_unif),
        gap_close_prop_vs_unif=gap_close,
        gap_close_status=gap_status,
        per_head_prop=surr_prop['per_head_info'],
        per_head_unif=surr_unif['per_head_info'],
    )
    safe = args.model_name.replace('/', '_')
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f'{safe}_L{layer_idx}_N{avg_per_head}.json')
    with open(out_path, 'w') as f:
        json.dump(json_ready(out), f, indent=2, allow_nan=False)
    print(f'Saved {out_path}')
    print(f'  ppl_full={ppl_full:.3f}  ppl_prop={ppl_prop:.3f}  ppl_unif={ppl_unif:.3f}')
    print(f'  gap_close (prop vs unif at equal total): {gap_close:+.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', default='unsloth/Llama-3.2-1B')
    p.add_argument('--layer', type=int, required=True)
    p.add_argument('--uniform_N', type=int, default=4)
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
    run_one(args)


if __name__ == '__main__':
    main()
