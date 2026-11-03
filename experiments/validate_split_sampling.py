from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lm_spectrum import PROMPTS, fast_spectrum_and_coherence


def j_threshold(spectrum: np.ndarray, threshold: float = 0.1) -> int:
    sigma1 = max(float(spectrum[0]), 1e-12)
    mask = (spectrum / sigma1) <= threshold
    return int(np.argmax(mask) + 1) if mask.any() else int(len(spectrum))


def exhaustive_spectrum(A: np.ndarray, n_top: int) -> np.ndarray:
    T = A.shape[0]
    out = np.zeros(n_top, dtype=np.float64)
    for m in range(0, T - 1):
        block = A[m + 1:, :m + 1]
        if min(block.shape) <= 0:
            continue
        s = np.linalg.svd(block, compute_uv=False)
        k = min(n_top, len(s))
        out[:k] = np.maximum(out[:k], s[:k])
    return out


def choose_indices(n_layer: int, n_head: int, max_layers: int, heads_per_layer: int) -> list[tuple[int, int]]:
    layer_candidates = sorted(set(np.linspace(0, n_layer - 1, max_layers, dtype=int).tolist()))
    head_candidates = sorted(set(np.linspace(0, n_head - 1, heads_per_layer, dtype=int).tolist()))
    return [(li, hi) for li in layer_candidates for hi in head_candidates]


def run_model(args: argparse.Namespace, model_name: str) -> list[dict[str, Any]]:
    print(f"loading {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    model_kwargs: dict[str, Any] = dict(
        dtype=dtype_map[args.dtype],
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
    )
    if args.low_cpu_mem_usage:
        model_kwargs["low_cpu_mem_usage"] = True
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **model_kwargs,
    ).to(args.device).eval()

    prompts = PROMPTS
    if args.repeat_prompts:
        prompts = [((p + "\n") * args.repeat_factor) for p in PROMPTS]
    inputs = tokenizer(prompts, return_tensors="pt", padding="max_length",
                       truncation=True, max_length=args.T)
    input_ids = inputs["input_ids"].to(args.device)
    attention_mask = inputs["attention_mask"].to(args.device)
    keep = attention_mask.sum(dim=1) >= max(64, args.T // 2)
    input_ids = input_ids[keep][:args.max_prompts]
    attention_mask = attention_mask[keep][:args.max_prompts]

    rows: list[dict[str, Any]] = []
    selected: list[tuple[int, int]] | None = None
    with torch.no_grad():
        for p_idx in range(input_ids.shape[0]):
            out = model(
                input_ids=input_ids[p_idx:p_idx + 1],
                attention_mask=attention_mask[p_idx:p_idx + 1],
                output_attentions=True,
                use_cache=False,
            )
            attns = tuple(a for a in (out.attentions or ()) if a is not None)
            if not attns:
                raise RuntimeError(f"{model_name} did not return attention tensors")
            if selected is None:
                n_layer = len(attns)
                n_head = int(attns[0].shape[1])
                selected = choose_indices(n_layer, n_head, args.max_layers, args.heads_per_layer)
                print(f"  attention tensors={n_layer}, heads={n_head}, selected={selected}")
            eff_T = int(attention_mask[p_idx].sum().item())
            for layer, head in selected:
                A = attns[layer].float()[0, head, :eff_T, :eff_T].cpu().numpy()
                exact = exhaustive_spectrum(A, args.n_top)
                rec: dict[str, Any] = dict(
                    model=model_name,
                    layer=layer,
                    head=head,
                    prompt_idx=int(p_idx),
                    T=eff_T,
                    exact_j01=j_threshold(exact),
                    exact_sigma1=float(exact[0]),
                )
                for n_splits in args.sample_splits:
                    sampled, coh = fast_spectrum_and_coherence(
                        A, n_top=args.n_top, k_coh=6, n_splits=n_splits)
                    rec[f"j01_s{n_splits}"] = j_threshold(sampled)
                    rec[f"sigma1_s{n_splits}"] = float(sampled[0])
                    rec[f"rel_linf_s{n_splits}"] = float(
                        np.max(np.abs(sampled - exact)) / max(float(exact[0]), 1e-12)
                    )
                    rec[f"n_splits_used_s{n_splits}"] = int(coh.get("n_splits_used", 0))
                rows.append(rec)
            print(f"  prompt {p_idx}: {len(rows)} records so far")
    return rows


def summarize(rows: list[dict[str, Any]], sample_splits: list[int]) -> dict[str, Any]:
    by_split = {}
    for n_splits in sample_splits:
        j_key = f"j01_s{n_splits}"
        rel_key = f"rel_linf_s{n_splits}"
        agree = [int(r[j_key] == r["exact_j01"]) for r in rows]
        abs_err = [abs(int(r[j_key]) - int(r["exact_j01"])) for r in rows]
        rel = [float(r[rel_key]) for r in rows]
        by_split[str(n_splits)] = dict(
            n=len(rows),
            exact_match=float(np.mean(agree)) if agree else float("nan"),
            within_one=float(np.mean([x <= 1 for x in abs_err])) if abs_err else float("nan"),
            max_abs_j_error=int(max(abs_err)) if abs_err else 0,
            median_abs_j_error=float(np.median(abs_err)) if abs_err else float("nan"),
            median_rel_linf=float(np.median(rel)) if rel else float("nan"),
            p95_rel_linf=float(np.percentile(rel, 95)) if rel else float("nan"),
        )
    by_model = {}
    for model in sorted({r["model"] for r in rows}):
        subset = [r for r in rows if r["model"] == model]
        by_model[model] = summarize(subset, sample_splits)["by_split"] if len(subset) != len(rows) else {}
    return dict(n_records=len(rows), by_split=by_split, by_model=by_model)


def write_table(summary: dict[str, Any], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"sampled splits & $n$ & exact $j_{0.1}$ match & within $\pm1$ & max $|{\Delta}j|$ & median rel. spectrum error \\",
        r"\midrule",
    ]
    for split, s in summary["by_split"].items():
        lines.append(
            f"{split} & {s['n']} & {100*s['exact_match']:.1f}\\% & "
            f"{100*s['within_one']:.1f}\\% & {s['max_abs_j_error']} & "
            f"{100*s['median_rel_linf']:.2f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["gpt2", "EleutherAI/pythia-160m"])
    p.add_argument("--T", type=int, default=128)
    p.add_argument("--n_top", type=int, default=32)
    p.add_argument("--max-prompts", type=int, default=2)
    p.add_argument("--max-layers", type=int, default=3)
    p.add_argument("--heads-per-layer", type=int, default=2)
    p.add_argument("--sample-splits", type=int, nargs="+", default=[8, 12, 16])
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--low-cpu-mem-usage", action="store_true")
    p.add_argument("--repeat-prompts", action="store_true")
    p.add_argument("--repeat-factor", type=int, default=8)
    p.add_argument("--out_json", default="results/split_sampling_validation.json")
    p.add_argument("--out_tex", default="tables/split_sampling_validation.tex")
    p.add_argument("--from_json", nargs="+", default=None,
                   help="Regenerate the table from an existing validation JSON without loading models.")
    args = p.parse_args()

    if args.from_json:
        rows: list[dict[str, Any]] = []
        for path in args.from_json:
            data = json.load(open(path))
            rows.extend(data.get("rows", []))
        if rows:
            sample_splits = sorted(
                int(k.removeprefix("j01_s"))
                for k in rows[0]
                if k.startswith("j01_s")
            )
            summary = summarize(rows, sample_splits)
        else:
            summary = json.load(open(args.from_json[0]))["summary"]
        if args.out_json:
            os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
            with open(args.out_json, "w") as f:
                json.dump(dict(rows=rows, summary=summary), f, indent=2)
    else:
        rows: list[dict[str, Any]] = []
        for model_name in args.models:
            rows.extend(run_model(args, model_name))
        summary = summarize(rows, args.sample_splits)
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(dict(rows=rows, summary=summary), f, indent=2)
    write_table(summary, args.out_tex)
    root_table = os.path.join("..", "tables", os.path.basename(args.out_tex))
    if os.path.isdir(os.path.dirname(root_table)):
        write_table(summary, root_table)
    print(json.dumps(summary["by_split"], indent=2))
    if not args.from_json:
        print(f"wrote {args.out_json}")
    print(f"wrote {args.out_tex}")


if __name__ == "__main__":
    main()
