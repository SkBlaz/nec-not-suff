from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lm_spectrum import fast_spectrum_and_coherence
from run_long_context_spectrum import dtype_from_name, task_tokens
from validate_split_sampling import exhaustive_spectrum, j_threshold, summarize, write_table


def choose_indices(n_layer: int, n_head: int, max_layers: int, heads_per_layer: int) -> list[tuple[int, int]]:
    layers = sorted(set(np.linspace(0, n_layer - 1, max_layers, dtype=int).tolist()))
    heads = sorted(set(np.linspace(0, n_head - 1, heads_per_layer, dtype=int).tolist()))
    return [(int(l), int(h)) for l in layers for h in heads]


def selected_prompts(plan: dict[str, Any], max_T: int, max_examples_per_task_length: int) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, int], int] = {}
    out = []
    for spec in plan["prompt_specs"]:
        T = int(spec["target_T"])
        if T > max_T:
            continue
        key = (spec["task"], T)
        if buckets.get(key, 0) >= max_examples_per_task_length:
            continue
        buckets[key] = buckets.get(key, 0) + 1
        out.append(spec)
    return out


def run_model(args: argparse.Namespace, plan: dict[str, Any], model_name: str) -> list[dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype_from_name(args.dtype),
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    specs = selected_prompts(plan, args.max_T, args.max_examples_per_task_length)
    rows: list[dict[str, Any]] = []
    selected: list[tuple[int, int]] | None = None
    with torch.no_grad():
        for p_idx, spec in enumerate(specs):
            ids, _ = task_tokens(tokenizer, spec["task"], int(spec["target_T"]), int(spec["example_idx"]))
            input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)
            attention_mask = torch.ones_like(input_ids)
            out = model(input_ids=input_ids, attention_mask=attention_mask,
                        output_attentions=True, use_cache=False)
            attns = tuple(a for a in (out.attentions or ()) if a is not None)
            if not attns:
                raise RuntimeError(f"{model_name} did not return attentions")
            if selected is None:
                selected = choose_indices(len(attns), int(attns[0].shape[1]), args.max_layers, args.heads_per_layer)
                print(f"{model_name}: selected={selected}")
            T = int(spec["target_T"])
            for layer, head in selected:
                A = attns[layer].float()[0, head, :T, :T].cpu().numpy()
                exact = exhaustive_spectrum(A, args.n_top)
                rec: dict[str, Any] = dict(
                    model=model_name,
                    prompt_id=spec["prompt_id"],
                    task=spec["task"],
                    target_T=T,
                    example_idx=int(spec["example_idx"]),
                    layer=layer,
                    head=head,
                    T=T,
                    exact_j01=j_threshold(exact),
                    exact_sigma1=float(exact[0]),
                )
                for n_splits in args.sample_splits:
                    sampled, coh = fast_spectrum_and_coherence(A, n_top=args.n_top, k_coh=6, n_splits=n_splits)
                    rec[f"j01_s{n_splits}"] = j_threshold(sampled)
                    rec[f"sigma1_s{n_splits}"] = float(sampled[0])
                    rec[f"rel_linf_s{n_splits}"] = float(np.max(np.abs(sampled - exact)) / max(float(exact[0]), 1e-12))
                    rec[f"n_splits_used_s{n_splits}"] = int(coh.get("n_splits_used", 0))
                rows.append(rec)
            print(f"  {model_name} {spec['prompt_id']}: rows={len(rows)}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="results/long_context/plan.json")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--max_T", type=int, default=512)
    p.add_argument("--max_examples_per_task_length", type=int, default=1)
    p.add_argument("--max_layers", type=int, default=3)
    p.add_argument("--heads_per_layer", type=int, default=2)
    p.add_argument("--n_top", type=int, default=64)
    p.add_argument("--sample_splits", type=int, nargs="+", default=[8, 12, 16])
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--out_json", default="results/long_context/split_sampling_audit.json")
    p.add_argument("--out_tex", default="tables/long_context_split_sampling.tex")
    args = p.parse_args()
    plan = json.load(open(args.plan))
    models = args.models or plan["models"]
    rows: list[dict[str, Any]] = []
    for model_name in models:
        rows.extend(run_model(args, plan, model_name))
    summary = summarize(rows, args.sample_splits)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(dict(rows=rows, summary=summary), f, indent=2)
    write_table(summary, args.out_tex)
    root_table = os.path.join("..", "tables", os.path.basename(args.out_tex))
    if os.path.isdir(os.path.dirname(root_table)):
        write_table(summary, root_table)
    print(json.dumps(summary["by_split"], indent=2))


if __name__ == "__main__":
    main()
