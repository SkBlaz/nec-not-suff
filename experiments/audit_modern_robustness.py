from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from typing import Any

import numpy as np

from lm_spectrum import PROMPTS, fast_spectrum_and_coherence


def j_threshold(spectrum: list[float] | np.ndarray, threshold: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    sigma1 = max(float(s[0]), 1e-12)
    mask = (s / sigma1) <= threshold
    return int(np.argmax(mask) + 1) if mask.any() else int(s.size)


def load_records(patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            data = json.load(open(path))
            model = data.get("model")
            for row in data.get("records", []):
                rr = dict(row)
                rr["model"] = model or rr.get("model", "unknown")
                rr["j01"] = j_threshold(rr["spectrum"], 0.1)
                rows.append(rr)
    return rows


def nice_model(name: str) -> str:
    return (name.replace("unsloth/", "")
            .replace("allenai/", "")
            .replace("EleutherAI/", "")
            .replace("Zyphra/", "")
            .replace("-hf", "")
            .replace("pythia-1.4b", "Pythia-1.4B"))


def stored_outlier_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, dict[str, Any]] = {}
    for model in sorted({r["model"] for r in rows}):
        vals = [r for r in rows if r["model"] == model]
        max_layer = max(int(r["layer"]) for r in vals)
        outliers = [r for r in vals if int(r["j01"]) > 8]
        thirds = {"early": 0, "middle": 0, "late": 0}
        for r in outliers:
            frac = int(r["layer"]) / max(max_layer, 1)
            bucket = "early" if frac < 1 / 3 else "middle" if frac < 2 / 3 else "late"
            thirds[bucket] += 1

        grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
        for r in vals:
            grouped[(int(r["layer"]), int(r["head"]))].append(int(r["j01"]))
        supports = [float(np.mean(np.asarray(js) > 8)) for js in grouped.values() if np.max(js) > 8]
        stable = [s for s in supports if s >= 0.25]
        by_model[model] = dict(
            n=len(vals),
            outlier_records=len(outliers),
            outlier_pct=100.0 * len(outliers) / max(len(vals), 1),
            median_j01=float(np.median([r["j01"] for r in vals])),
            p95_j01=float(np.percentile([r["j01"] for r in vals], 95, method="inverted_cdf")),
            high_head_count=len(supports),
            stable_high_head_count=len(stable),
            median_prompt_support=float(np.median(supports)) if supports else 0.0,
            layer_bucket_pct={k: 100.0 * v / max(len(outliers), 1) for k, v in thirds.items()},
        )
    return by_model


def attention_shape_metrics(A: np.ndarray) -> dict[str, float]:
    T = A.shape[0]
    eps = 1e-12
    rows = A / np.maximum(A.sum(axis=1, keepdims=True), eps)
    ent = -np.sum(rows * np.log(np.maximum(rows, eps)), axis=1)
    denom = np.log(np.arange(1, T + 1, dtype=float))
    denom[0] = 1.0
    diag = float(np.mean(np.diag(rows)))
    prev = float(np.mean([rows[t, t - 1] for t in range(1, T)])) if T > 1 else 0.0
    stripe_scores = []
    max_lag = min(64, T - 1)
    for lag in range(2, max_lag + 1):
        stripe_scores.append(float(np.mean([rows[t, t - lag] for t in range(lag, T)])))
    return dict(
        entropy_norm=float(np.mean(ent / denom)),
        diagonal_mass=diag,
        previous_token_mass=prev,
        induction_stripe_mass=max(stripe_scores) if stripe_scores else 0.0,
    )


def causal_control(kind: str, T: int, rng: np.random.Generator) -> np.ndarray:
    A = np.zeros((T, T), dtype=np.float64)
    if kind == "uniform_causal":
        for t in range(T):
            A[t, : t + 1] = 1.0 / (t + 1)
    elif kind == "local_window":
        window = 16
        for t in range(T):
            lo = max(0, t - window + 1)
            A[t, lo: t + 1] = 1.0
            A[t] /= A[t].sum()
    elif kind == "random_causal":
        for t in range(T):
            A[t, : t + 1] = rng.dirichlet(np.ones(t + 1))
    elif kind == "row_shuffled_local":
        base = causal_control("local_window", T, rng)
        for t in range(T):
            vals = base[t, : t + 1].copy()
            rng.shuffle(vals)
            A[t, : t + 1] = vals
    else:
        raise ValueError(kind)
    return A


def control_summary(T: int, n: int, n_top: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for kind in ["uniform_causal", "local_window", "row_shuffled_local", "random_causal"]:
        js = []
        ent = []
        diag = []
        prev = []
        stripe = []
        for _ in range(n):
            A = causal_control(kind, T, rng)
            spec, _ = fast_spectrum_and_coherence(A, n_top=n_top, k_coh=6, n_splits=12)
            js.append(j_threshold(spec, 0.1))
            metrics = attention_shape_metrics(A)
            ent.append(metrics["entropy_norm"])
            diag.append(metrics["diagonal_mass"])
            prev.append(metrics["previous_token_mass"])
            stripe.append(metrics["induction_stripe_mass"])
        out[kind] = dict(
            n=n,
            median_j01=float(np.median(js)),
            p95_j01=float(np.percentile(js, 95, method="inverted_cdf")),
            pct_j01_le8=float(np.mean(np.asarray(js) <= 8) * 100),
            entropy_norm=float(np.mean(ent)),
            diagonal_mass=float(np.mean(diag)),
            previous_token_mass=float(np.mean(prev)),
            induction_stripe_mass=float(np.mean(stripe)),
        )
    return out


def select_recompute_heads(rows: list[dict[str, Any]], model: str, n: int) -> list[tuple[str, dict[str, Any]]]:
    vals = [r for r in rows if r["model"] == model]
    if not vals:
        raise ValueError(f"no full-grid records for {model}")
    high = sorted([r for r in vals if int(r["j01"]) > 8], key=lambda r: int(r["j01"]), reverse=True)[:n]
    med_pool = sorted(vals, key=lambda r: abs(int(r["j01"]) - int(np.median([v["j01"] for v in vals]))))
    control = med_pool[:n]
    return [("high", r) for r in high] + [("typical", r) for r in control]


def reuse_recomputed(path: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    reused = json.load(open(path))["recomputed_attention"]
    recs = reused["records"]
    key = lambda label, r: (label, int(r["layer"]), int(r["head"]), int(r["prompt_idx"]), int(r["j01"]))
    per_label = {label: sum(1 for m in recs if m["label"] == label) for label in {m["label"] for m in recs}}
    selected = select_recompute_heads(rows, recs[0]["model"], max(per_label.values()))
    if sorted(key(label, r) for label, r in selected) != sorted(key(m["label"], m) for m in recs):
        raise ValueError(f"{path}: recomputed heads differ from the selection on the current records")
    return reused


def recompute_attention_metrics(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not args.recompute_model:
        return {}
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_long_context_spectrum import dtype_from_name

    selected = select_recompute_heads(rows, args.recompute_model, args.recompute_samples)

    tokenizer = AutoTokenizer.from_pretrained(args.recompute_model, trust_remote_code=args.trust_remote_code)

    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.recompute_model,
        dtype=dtype_from_name(args.dtype),
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    inputs = tokenizer(PROMPTS, return_tensors="pt", padding="max_length", truncation=True, max_length=args.T)

    by_prompt: dict[int, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for label, row in selected:
        by_prompt[int(row["prompt_idx"])].append((label, row))

    metrics: list[dict[str, Any]] = []
    with torch.no_grad():
        for prompt_idx, items in sorted(by_prompt.items()):
            input_ids = inputs["input_ids"][prompt_idx:prompt_idx + 1].to(args.device)
            attention_mask = inputs["attention_mask"][prompt_idx:prompt_idx + 1].to(args.device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True, use_cache=False)
            attns = tuple(a for a in (out.attentions or ()) if a is not None)
            eff_T = int(attention_mask[0].sum().item())
            for label, row in items:
                A = attns[int(row["layer"])].float()[0, int(row["head"]), :eff_T, :eff_T].cpu().numpy()
                m = attention_shape_metrics(A)
                m.update(label=label, model=args.recompute_model, layer=int(row["layer"]),
                         head=int(row["head"]), prompt_idx=prompt_idx, j01=int(row["j01"]))
                metrics.append(m)

    grouped: dict[str, dict[str, float]] = {}
    for label in sorted({m["label"] for m in metrics}):
        sub = [m for m in metrics if m["label"] == label]
        grouped[label] = dict(
            n=len(sub),
            median_j01=float(np.median([m["j01"] for m in sub])),
            entropy_norm=float(np.mean([m["entropy_norm"] for m in sub])),
            diagonal_mass=float(np.mean([m["diagonal_mass"] for m in sub])),
            previous_token_mass=float(np.mean([m["previous_token_mass"] for m in sub])),
            induction_stripe_mass=float(np.mean([m["induction_stripe_mass"] for m in sub])),
        )
    return dict(records=metrics, summary=grouped)


def write_table(result: dict[str, Any], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    outliers = result["stored_outliers"]
    controls = result["controls"]
    recompute = result.get("recomputed_attention", {}).get("summary", {})
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Audit item & $n$ & median $j_{0.1}$ & p95 $j_{0.1}$ & $\Pr(j_{0.1}\le8)$ \\",
        r"\midrule",
    ]
    for model, r in outliers.items():
        lines.append(
            f"{nice_model(model)} evaluated grid & {r['n']} & {r['median_j01']:g} & "
            f"{r['p95_j01']:.0f} & {100 - r['outlier_pct']:.1f}\\% \\\\"
        )
    for kind, r in controls.items():
        lines.append(
            f"{kind.replace('_', ' ')} control & {r['n']} & {r['median_j01']:g} & "
            f"{r['p95_j01']:.0f} & {r['pct_j01_le8']:.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\par\medskip"])
    if recompute:
        lines.extend([
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Recomputed subset & $n$ & median $j_{0.1}$ & entropy & diag. mass & stripe mass \\",
            r"\midrule",
        ])
        for label, r in sorted(recompute.items()):
            lines.append(
                f"{label} & {r['n']} & {r['median_j01']:g} & {r['entropy_norm']:.3f} & "
                f"{r['diagonal_mass']:.3f} & {r['induction_stripe_mass']:.3f} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--patterns", nargs="+", default=[
        "results/full_grid_attention/*.json",
        "results/full_grid_zamba2/*.json",
    ])
    p.add_argument("--control_T", type=int, default=256)
    p.add_argument("--control_n", type=int, default=64)
    p.add_argument("--n_top", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recompute_model", default="")
    p.add_argument("--recompute_from", default="",
                   help="reuse recomputed_attention from this JSON (a GPU run's output) "
                        "instead of reloading a model; the rest is recomputed on CPU")
    p.add_argument("--recompute_samples", type=int, default=16)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--out_json", default="results/modern_robustness_audit.json")
    p.add_argument("--out_tex", default="tables/modern_robustness_audits.tex")
    args = p.parse_args()

    rows = load_records(args.patterns)
    result = dict(
        stored_outliers=stored_outlier_summary(rows),
        controls=control_summary(args.control_T, args.control_n, args.n_top, args.seed),
    )
    if args.recompute_from:
        result["recomputed_attention"] = reuse_recomputed(args.recompute_from, rows)
    elif args.recompute_model:
        result["recomputed_attention"] = recompute_attention_metrics(args, rows)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)
    write_table(result, args.out_tex)
    root_table = os.path.join("..", "tables", os.path.basename(args.out_tex))
    if os.path.isdir(os.path.dirname(root_table)):
        write_table(result, root_table)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
