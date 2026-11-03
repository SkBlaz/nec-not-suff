from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fast_spectrum_gpu import fast_spectrum_and_coherence_gpu
from lm_spectrum import PROMPTS
from repro_utils import set_reproducible


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def normalized_attention_entropy(A: torch.Tensor) -> float:
    vals = []
    for t in range(A.shape[0]):
        row = A[t, :t + 1].float()
        row = row.clamp_min(1e-30)
        entropy = float(-(row * row.log()).sum().item())
        if t > 0:
            vals.append(entropy / math.log(t + 1.0))
    return float(sum(vals) / max(len(vals), 1))


def run_model(args: argparse.Namespace) -> str:
    repro = set_reproducible(args.seed)
    name = args.model
    os.makedirs(args.out_dir, exist_ok=True)
    safe = name.replace("/", "_")
    out_path = os.path.join(args.out_dir, f"{safe}.json")
    if os.path.exists(out_path) and not args.overwrite:
        print(f"[skip] {out_path}")
        return out_path

    print(f"=== full-grid HF attention {name} (T={args.T}) ===")
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=dtype_from_name(args.dtype),
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()

    inputs = tokenizer(
        PROMPTS,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=args.T,
    )
    input_ids = inputs["input_ids"].to(args.device)
    attention_mask = inputs["attention_mask"].to(args.device)
    min_T = max(args.min_tokens, args.T // 2)
    keep = attention_mask.sum(dim=1) >= min_T
    input_ids = input_ids[keep]
    attention_mask = attention_mask[keep]
    if args.max_prompts is not None:
        input_ids = input_ids[:args.max_prompts]
        attention_mask = attention_mask[:args.max_prompts]
    n_prompts = int(input_ids.shape[0])
    print(f"  retained_prompts={n_prompts}/{len(PROMPTS)} min_T={min_T}")

    records: list[dict[str, Any]] = []
    n_layer = None
    n_head = None
    t0 = time.time()
    with torch.no_grad():
        for p_idx in range(n_prompts):
            ids = input_ids[p_idx:p_idx + 1]
            am = attention_mask[p_idx:p_idx + 1]
            eff_T = int(am.sum().item())
            out = model(input_ids=ids, attention_mask=am, output_attentions=True, use_cache=False)
            attns = tuple(a for a in (out.attentions or ()) if a is not None)
            if not attns:
                raise RuntimeError(f"{name} did not return attention tensors")
            if n_layer is None:
                n_layer = len(attns)
                n_head = int(attns[0].shape[1])
                print(f"  attention_layers={n_layer} heads={n_head}")
            for layer, A_layer_raw in enumerate(attns):
                A_layer = A_layer_raw.float()[0]
                for head in range(A_layer.shape[0]):
                    A = A_layer[head, :eff_T, :eff_T].contiguous()
                    spectrum, coh = fast_spectrum_and_coherence_gpu(
                        A, n_top=args.n_top, k_coh=args.k_coh, n_splits=args.n_splits)
                    records.append(dict(
                        model=name,
                        layer=layer,
                        head=head,
                        prompt_idx=p_idx,
                        T=eff_T,
                        spectrum=[float(x) for x in spectrum.tolist()],
                        sigma1=float(spectrum[0]),
                        entropy_norm=normalized_attention_entropy(A),
                        coherence_median=float(coh.get("median_principal_cos", float("nan"))),
                        coherence_min=float(coh.get("min_principal_cos", float("nan"))),
                        operator_overlap_max=float(coh.get("max_operator_overlap", float("nan"))),
                        operator_overlap_median=float(coh.get("median_operator_overlap", float("nan"))),
                    ))
            print(f"  prompt {p_idx}: records={len(records)} wall={time.time() - t0:.1f}s")

    expected = int(n_layer or 0) * int(n_head or 0) * n_prompts
    with open(out_path, "w") as f:
        json.dump(dict(
            records=records,
            model=name,
            n_layer=n_layer,
            n_head=n_head,
            n_prompts=n_prompts,
            complete_layer_head_prompt_grid=(len(records) == expected),
            expected_records=expected,
            prompt_source="lm_spectrum.PROMPTS",
            prompt_retention_rule=f"token_count >= {min_T}",
            n_splits=args.n_splits,
            reproducibility=repro,
        ), f)
    print(f"  -> {out_path} ({len(records)}/{expected} records)")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--n_top", type=int, default=64)
    p.add_argument("--k_coh", type=int, default=6)
    p.add_argument("--n_splits", type=int, default=12)
    p.add_argument("--min_tokens", type=int, default=64)
    p.add_argument("--max_prompts", type=int, default=None)
    p.add_argument("--out_dir", default="results/full_grid_attention")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    run_model(args)


if __name__ == "__main__":
    main()
