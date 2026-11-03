from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

import paper_style
from paper_style import N_COLORS_4
from fast_spectrum_gpu import fast_spectrum_and_coherence_gpu
from run_long_context_spectrum import dtype_from_name, task_tokens


paper_style.apply_style()


def parse_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_strings(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def j_threshold(spectrum: list[float] | np.ndarray, threshold: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    sigma1 = max(float(s[0]), 1e-12)
    mask = (s / sigma1) <= threshold
    return int(np.argmax(mask) + 1) if mask.any() else int(s.size)


def selected_head_attention(model: Any, hidden: torch.Tensor, layer_idx: int,
                            head_idx: int, position_ids: torch.Tensor) -> torch.Tensor:
    layer = model.model.layers[layer_idx]
    attn = layer.self_attn
    bsz, seq_len, _ = hidden.shape
    num_heads = int(getattr(attn, "num_heads", model.config.num_attention_heads))
    num_kv_heads = int(getattr(attn, "num_key_value_heads", model.config.num_key_value_heads))
    head_dim = int(getattr(attn, "head_dim", model.config.hidden_size // num_heads))
    groups = num_heads // num_kv_heads
    kv_head = head_idx // groups

    normed = layer.input_layernorm(hidden)
    q = attn.q_proj(normed).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    k = attn.k_proj(normed).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    cos, sin = model.model.rotary_emb(hidden, position_ids)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

    qh = q[0, head_idx].float()
    kh = k[0, kv_head].float()
    scores = (qh @ kh.transpose(0, 1)) / math.sqrt(head_dim)
    causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=scores.device).triu(1)
    scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
    return torch.softmax(scores, dim=-1)


def run(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype_from_name(args.dtype),
        attn_implementation=args.attn_implementation,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    torch.manual_seed(args.lowrank_seed)

    tasks = parse_strings(args.tasks)
    lengths = parse_ints(args.lengths)
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    layers = list(range(n_layers)) if args.layers.strip().lower() == "all" else parse_ints(args.layers)
    heads = list(range(n_heads)) if args.heads.strip().lower() == "all" else parse_ints(args.heads)
    is_full_grid = (layers == list(range(n_layers)) and heads == list(range(n_heads)))
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    t0 = time.time()

    for task in tasks:
        for T in lengths:
            try:
                ids, task_meta = task_tokens(tokenizer, task, T, 0)
                input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)
                attention_mask = torch.ones_like(input_ids)
                position_ids = torch.arange(T, dtype=torch.long, device=args.device).unsqueeze(0)
                with torch.no_grad():
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        output_attentions=False,
                        use_cache=False,
                    )
                hidden_states = out.hidden_states
                if hidden_states is None:
                    raise RuntimeError("model did not return hidden states")
                for layer_idx in layers:
                    hidden = hidden_states[layer_idx]
                    for head_idx in heads:
                        with torch.no_grad():
                            A = selected_head_attention(model, hidden, layer_idx, head_idx, position_ids)
                            spectrum, coh = fast_spectrum_and_coherence_gpu(
                                A,
                                n_top=args.n_top,
                                k_coh=args.k_coh,
                                n_splits=args.n_splits,
                                svd_mode=args.svd_mode,
                                lowrank_oversample=args.lowrank_oversample,
                                lowrank_niter=args.lowrank_niter,
                            )
                        records.append(dict(
                            model=args.model,
                            task=task,
                            target_T=T,
                            example_idx=0,
                            layer=layer_idx,
                            head=head_idx,
                            T=T,
                            spectrum=[float(x) for x in np.asarray(spectrum).tolist()],
                            sigma1=float(np.asarray(spectrum)[0]),
                            j01=j_threshold(np.asarray(spectrum), 0.1),
                            coherence_median=float(coh.get("median_principal_cos", float("nan"))),
                            coherence_min=float(coh.get("min_principal_cos", float("nan"))),
                            operator_overlap_max=float(coh.get("max_operator_overlap", float("nan"))),
                            operator_overlap_median=float(coh.get("median_operator_overlap", float("nan"))),
                            n_splits_used=int(coh.get("n_splits_used", 0)),
                            task_meta=task_meta,
                        ))
                        del A, spectrum
                    torch.cuda.empty_cache() if args.device.startswith("cuda") else None
                print(f"{task} T={T}: records={len(records)} wall={time.time() - t0:.1f}s")
                del out, hidden_states
                torch.cuda.empty_cache() if args.device.startswith("cuda") else None
            except Exception as exc:
                failures.append(dict(task=task, target_T=T, error=str(exc)))
                print(f"[failure] {task} T={T}: {exc}")

    result = dict(
        protocol="full_long_context_hiddenstate_reconstruction" if is_full_grid else "selected_long_context_hiddenstate_reconstruction",
        model=args.model,
        records=records,
        failures=failures,
        layers=layers,
        heads=heads,
        n_layer=n_layers,
        n_head=n_heads,
        full_layer_head_grid=is_full_grid,
        tasks=tasks,
        lengths=lengths,
        expected_records=len(tasks) * len(lengths) * len(layers) * len(heads),
        complete_grid=(len(records) == len(tasks) * len(lengths) * len(layers) * len(heads) and not failures),
        n_splits=args.n_splits,
        n_top=args.n_top,
        k_coh=args.k_coh,
        svd_mode=args.svd_mode,
        lowrank_oversample=args.lowrank_oversample,
        lowrank_niter=args.lowrank_niter,
        lowrank_seed=args.lowrank_seed,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f)
    return result


def summarize_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for task in sorted({r["task"] for r in records}):
        for T in sorted({int(r["target_T"]) for r in records if r["task"] == task}):
            vals = [r for r in records if r["task"] == task and int(r["target_T"]) == T]
            js = np.asarray([int(r["j01"]) for r in vals], dtype=float)
            rows.append(dict(
                task=task,
                target_T=T,
                n=len(vals),
                median_j01=float(np.median(js)),
                p95_j01=float(np.percentile(js, 95, method="inverted_cdf")),
                pct_j01_le8=float(np.mean(js <= 8) * 100),
                max_j01=int(np.max(js)),
            ))
    return rows


def write_table(summary: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Task & $T$ & $n$ & med. $\widehat j_{0.1}$ & p95 $\widehat j_{0.1}$ & $\Pr(\widehat j_{0.1}\le8)$ \\",
        r"\midrule",
    ]
    for r in summary:
        lines.append(
            f"{r['task']} & {r['target_T']} & {r['n']} & {r['median_j01']:.0f} & "
            f"{r['p95_j01']:.1f} & {r['pct_j01_le8']:.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_figure(summary: list[dict[str, Any]], out_pdf: str, title: str) -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 2.7))
    tasks = sorted({r["task"] for r in summary})
    colors = N_COLORS_4
    for idx, task in enumerate(tasks):
        rows = sorted([r for r in summary if r["task"] == task], key=lambda x: x["target_T"])
        ax.plot([r["target_T"] for r in rows], [r["p95_j01"] for r in rows],
                marker="o", color=colors[idx % len(colors)], label=task)
    ax.axhline(8, color="black", ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({r["target_T"] for r in summary}))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("context length $T$")
    ax.set_ylabel(r"p95 $\widehat j_{0.1}$")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_pdf)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="NousResearch/Meta-Llama-3-8B")
    p.add_argument("--tasks", default="needle,kv,narrative")
    p.add_argument("--lengths", default="1024,2048,4096")
    p.add_argument("--layers", default="0,15,31")
    p.add_argument("--heads", default="0,7,15,23,31")
    p.add_argument("--n_top", type=int, default=64)
    p.add_argument("--k_coh", type=int, default=6)
    p.add_argument("--n_splits", type=int, default=12)
    p.add_argument("--svd_mode", default="exact", choices=["exact", "lowrank"])
    p.add_argument("--lowrank_oversample", type=int, default=8)
    p.add_argument("--lowrank_niter", type=int, default=2)
    p.add_argument("--lowrank_seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--out_json", default="results/selected_long_context_8b/records.json")
    p.add_argument("--out_tex", default="tables/selected_long_context_8b_summary.tex")
    p.add_argument("--figure", default="figures/selected_long_context_8b_scaling.pdf")
    args = p.parse_args()

    result = run(args)
    summary = summarize_records(result["records"])
    with open(args.out_json, "w") as f:
        json.dump({**result, "summary": summary}, f, indent=2)
    write_table(summary, args.out_tex)
    title = "Full-grid 8B heads through 4096 tokens" if result.get("full_layer_head_grid") else "Selected 8B heads through 4096 tokens"
    write_figure(summary, args.figure, title)
    root_table = os.path.join("..", "tables", os.path.basename(args.out_tex))
    root_fig = os.path.join("..", "figures", os.path.basename(args.figure))
    if os.path.isdir(os.path.dirname(root_table)):
        write_table(summary, root_table)
    if os.path.isdir(os.path.dirname(root_fig)):
        write_figure(summary, root_fig, title)
    print(json.dumps({"summary": summary, "failures": result["failures"]}, indent=2))


if __name__ == "__main__":
    main()
