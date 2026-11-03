from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import paper_style
from p1_predict_verify import CALIBRATION_TEXTS
from run_long_context_spectrum import dtype_from_name


paper_style.apply_style()


def j_threshold(spectrum: list[float] | np.ndarray, threshold: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    sigma1 = max(float(s[0]), 1e-12)
    mask = (s / sigma1) <= threshold
    return int(np.argmax(mask) + 1) if mask.any() else int(s.size)


def load_head_j01(cache_path: str, model_name: str) -> list[dict[str, Any]]:
    data = json.load(open(cache_path))
    rows = [r for r in data.get("records", []) if r.get("model", data.get("model")) == model_name]
    if not rows:
        raise ValueError(f"no records for {model_name} in {cache_path}")
    grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in rows:
        grouped[(int(r["layer"]), int(r["head"]))].append(j_threshold(r["spectrum"], 0.1))
    heads = []
    for (layer, head), vals in sorted(grouped.items()):
        heads.append(dict(
            layer=layer,
            head=head,
            median_j01=float(np.median(vals)),
            prompt_j01=[int(v) for v in vals],
            n_prompts=len(vals),
        ))
    return heads


def sample_repeated_sequences(
    tokenizer: AutoTokenizer,
    n_sequences: int,
    seq_len: int,
    seed: int,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    if seq_len < 12:
        raise ValueError("seq_len must be large enough for [A][B][A]")
    a_len = seq_len // 3
    b_len = seq_len - 2 * a_len
    second_start = a_len + b_len
    valid = np.asarray(
        [i for i in range(int(tokenizer.vocab_size)) if i not in set(tokenizer.all_special_ids)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_sequences):
        draw = rng.choice(valid, size=a_len + b_len, replace=False)
        a = draw[:a_len]
        b = draw[a_len:]
        seqs.append(np.concatenate([a, b, a]))
    pairs = [(second_start + i, i + 1) for i in range(a_len)]
    return torch.tensor(np.stack(seqs), dtype=torch.long), pairs


@torch.no_grad()
def induction_scores(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> np.ndarray:
    input_ids, pairs = sample_repeated_sequences(
        tokenizer=tokenizer,
        n_sequences=args.induction_sequences,
        seq_len=args.induction_seq_len,
        seed=args.seed,
    )
    n_layer = int(model.config.num_hidden_layers)
    n_head = int(model.config.num_attention_heads)
    totals = np.zeros((n_layer, n_head), dtype=np.float64)
    count = 0
    for start in range(0, input_ids.shape[0], args.batch_size):
        batch = input_ids[start:start + args.batch_size].to(args.device)
        out = model(input_ids=batch, output_attentions=True, use_cache=False)
        attns = tuple(a for a in (out.attentions or ()) if a is not None)
        if len(attns) != n_layer:
            raise RuntimeError("model did not return all attention tensors")
        for layer_idx, attn in enumerate(attns):
            score = torch.stack([attn[:, :, q, k] for q, k in pairs], dim=0).mean(dim=(0, 1))
            totals[layer_idx] += score.float().cpu().numpy()
        count += 1
        print(f"induction batch {start + batch.shape[0]}/{input_ids.shape[0]}")
    return totals / max(count, 1)


@torch.no_grad()
def previous_and_diagonal_scores(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    n_layer = int(model.config.num_hidden_layers)
    n_head = int(model.config.num_attention_heads)
    prev_sum = np.zeros((n_layer, n_head), dtype=np.float64)
    prev_count = np.zeros((n_layer, n_head), dtype=np.float64)
    diag_sum = np.zeros((n_layer, n_head), dtype=np.float64)
    diag_count = np.zeros((n_layer, n_head), dtype=np.float64)
    for idx, text in enumerate(CALIBRATION_TEXTS):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.calibration_max_len)
        input_ids = enc["input_ids"].to(args.device)
        attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(args.device)
        T = int(attention_mask[0].sum().item())
        out = model(
            input_ids=input_ids[:, :T],
            attention_mask=attention_mask[:, :T],
            output_attentions=True,
            use_cache=False,
        )
        attns = tuple(a for a in (out.attentions or ()) if a is not None)
        if len(attns) != n_layer:
            raise RuntimeError("model did not return all attention tensors")
        for layer_idx, attn in enumerate(attns):
            A = attn.float()[0, :, :T, :T]
            diag = A[:, torch.arange(T, device=A.device), torch.arange(T, device=A.device)]
            diag_sum[layer_idx] += diag.sum(dim=1).cpu().numpy()
            diag_count[layer_idx] += T
            if T > 1:
                qs = torch.arange(1, T, device=A.device)
                ks = qs - 1
                prev = A[:, qs, ks]
                prev_sum[layer_idx] += prev.sum(dim=1).cpu().numpy()
                prev_count[layer_idx] += T - 1
        print(f"calibration text {idx + 1}/{len(CALIBRATION_TEXTS)}")
    return prev_sum / np.maximum(prev_count, 1), diag_sum / np.maximum(diag_count, 1)


def rankdata_average_ties(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata_average_ties(np.asarray(x, dtype=np.float64))
    ry = rankdata_average_ties(np.asarray(y, dtype=np.float64))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_ci_mean(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return float("nan"), float("nan")
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = vals[rng.integers(0, len(vals), size=len(vals))]
        boots[b] = float(np.mean(sample))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def bootstrap_ci_spearman(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), size=len(x))
        rho = spearman(x[idx], y[idx])
        if np.isfinite(rho):
            boots.append(rho)
    if not boots:
        return float("nan"), float("nan")
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def summarize(records: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ordered = sorted(records, key=lambda r: (r["median_j01"], r["layer"], r["head"]))
    vals = np.asarray([r["median_j01"] for r in ordered], dtype=np.float64)
    cuts = np.unique(np.quantile(vals, [0.25, 0.5, 0.75]))
    for rec in ordered:
        rec["j01_quartile"] = int(np.searchsorted(cuts, rec["median_j01"], side="left")) + 1
    metrics = ["induction_score", "previous_token_score", "diagonal_score"]
    quartiles = []
    for q in sorted({r["j01_quartile"] for r in ordered}):
        sub = [r for r in ordered if r["j01_quartile"] == q]
        row: dict[str, Any] = dict(
            quartile=q,
            n=len(sub),
            j01_min=float(min(r["median_j01"] for r in sub)),
            j01_max=float(max(r["median_j01"] for r in sub)),
            j01_median=float(np.median([r["median_j01"] for r in sub])),
        )
        for metric in metrics:
            vals = np.asarray([r[metric] for r in sub], dtype=np.float64)
            lo, hi = bootstrap_ci_mean(vals, rng, n_boot)
            row[metric] = float(np.mean(vals))
            row[f"{metric}_ci95"] = [lo, hi]
        quartiles.append(row)
    x = np.asarray([r["median_j01"] for r in records], dtype=np.float64)
    correlations = {}
    for metric in metrics:
        y = np.asarray([r[metric] for r in records], dtype=np.float64)
        lo, hi = bootstrap_ci_spearman(x, y, rng, n_boot)
        correlations[metric] = dict(
            spearman=float(spearman(x, y)),
            ci95=[lo, hi],
        )
    return dict(quartiles=quartiles, correlations=correlations)


def fmt_mean_ci(row: dict[str, Any], metric: str) -> str:
    lo, hi = row[f"{metric}_ci95"]
    return f"{row[metric]:.3f} [{lo:.3f}, {hi:.3f}]"


def write_table(summary: dict[str, Any], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"$j_{0.1}$ bin & $n$ & induction & previous-token & diagonal/self \\",
        r"\midrule",
    ]
    for row in summary["quartiles"]:
        j_range = f"{row['j01_min']:.1f}--{row['j01_max']:.1f}"
        lines.append(
            f"{j_range} & {row['n']} & "
            f"{fmt_mean_ci(row, 'induction_score')} & "
            f"{fmt_mean_ci(row, 'previous_token_score')} & "
            f"{fmt_mean_ci(row, 'diagonal_score')} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def iqr_by_x(records: list[dict[str, Any]], metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = np.asarray(sorted({r["median_j01"] for r in records}), dtype=np.float64)
    q25, med, q75 = [], [], []
    for x in xs:
        vals = np.asarray([r[metric] for r in records if r["median_j01"] == x], dtype=np.float64)
        q25.append(float(np.percentile(vals, 25)))
        med.append(float(np.percentile(vals, 50)))
        q75.append(float(np.percentile(vals, 75)))
    return xs, np.asarray(q25), np.asarray(med), np.asarray(q75)


def write_figure(records: list[dict[str, Any]], summary: dict[str, Any], out_pdf: str) -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True, constrained_layout=True)
    panels = [
        ("induction_score", "induction score", "induction"),
        ("previous_token_score", "previous-token score", "previous_token"),
    ]
    x = np.asarray([r["median_j01"] for r in records], dtype=np.float64)
    layers = np.asarray([r["layer"] for r in records], dtype=np.float64)
    for ax, (metric, ylabel, key) in zip(axes, panels):
        y = np.asarray([r[metric] for r in records], dtype=np.float64)
        sc = ax.scatter(x, y, c=layers, cmap="cividis", s=15, alpha=0.78, linewidths=0)
        xs, q25, med, q75 = iqr_by_x(records, metric)
        ax.fill_between(xs, q25, q75, color="#56B4E9", alpha=0.22, linewidth=0)
        ax.plot(xs, med, color="#0072B2", lw=1.4, label="median with IQR")
        corr = summary["correlations"][metric]
        lo, hi = corr["ci95"]
        ax.set_title(rf"Spearman $\rho={corr['spearman']:.2f}$ [{lo:.2f}, {hi:.2f}]")
        ax.set_xlabel(r"median $j_{0.1}$ over prompts")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=-0.005)
        ax.legend(loc="upper left", fontsize=7)
    cbar = fig.colorbar(sc, ax=axes, pad=0.02)
    cbar.set_label("layer")
    fig.savefig(out_pdf)


def run(args: argparse.Namespace) -> dict[str, Any]:
    heads = load_head_j01(args.cache_json, args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype_from_name(args.dtype),
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    torch.manual_seed(args.seed)
    induction = induction_scores(model, tokenizer, args)
    previous, diagonal = previous_and_diagonal_scores(model, tokenizer, args)
    records = []
    for h in heads:
        layer = int(h["layer"])
        head = int(h["head"])
        records.append(dict(
            **h,
            induction_score=float(induction[layer, head]),
            previous_token_score=float(previous[layer, head]),
            diagonal_score=float(diagonal[layer, head]),
        ))
    summary = summarize(records, args.n_boot, args.seed)
    return dict(
        model=args.model,
        cache_json=args.cache_json,
        protocol=dict(
            j01_aggregation="median_over_16_cached_prompts",
            induction=f"{args.induction_sequences} repeated random sequences, length {args.induction_seq_len}",
            previous_and_diagonal=f"{len(CALIBRATION_TEXTS)} E12 calibration paragraphs",
            bootstrap_replicates=args.n_boot,
        ),
        records=records,
        summary=summary,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/Llama-3.2-1B")
    p.add_argument("--cache_json", default="results/full_grid_attention/unsloth_Llama-3.2-1B.json")
    p.add_argument("--induction_sequences", type=int, default=64)
    p.add_argument("--induction_seq_len", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--calibration_max_len", type=int, default=256)
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--out_json", default="results/mech_interp_head_audit.json")
    p.add_argument("--out_tex", default="tables/mech_interp_head_audit.tex")
    p.add_argument("--out_pdf", default="figures/mech_interp_head_audit.pdf")
    args = p.parse_args()

    result = run(args)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)
    write_table(result["summary"], args.out_tex)
    write_figure(result["records"], result["summary"], args.out_pdf)

    root_table = os.path.join("..", "tables", os.path.basename(args.out_tex))
    root_figure = os.path.join("..", "figures", os.path.basename(args.out_pdf))
    if os.path.isdir(os.path.dirname(root_table)):
        write_table(result["summary"], root_table)
    if os.path.isdir(os.path.dirname(root_figure)):
        write_figure(result["records"], result["summary"], root_figure)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
