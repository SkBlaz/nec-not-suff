from __future__ import annotations

import argparse
import itertools
import os
import re

NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:\s*\\times\s*10\^\{?[-+]?\d+\}?|e[-+]?\d+)?")
TOL = {"structure": 0.0, "median": 0.0, "rank": 1.0, "pct": 2.0, "cont": 0.0}

PAD = r"Llama-3\.2-1B|Zamba2|Mistral"
EXPECTED_CHANGE = {
    "full_grid_modern_summary": PAD + r"|total",
    "full_grid_threshold_sensitivity": PAD,
    "screen_rejection_rates": PAD,
    "prompt_dispersion": PAD,
    "nonllama_7b_summary": PAD,
    "real_entropy_audit": PAD,
    "modern_robustness_audits": PAD + r"|^high$|^typical$",
    "mech_interp_head_audit": r".*",
    "interpretability_proxy_audit": r".*",
    "split_sampling_combined": r".*",
    "split_sampling_combined_p95": r".*",
    "split_sampling_headline_T192": r".*",
    "split_sampling_llama1b_T192": r".*",
    "split_sampling_zamba2_T192": r".*",
    "full_long_context_8b_4096_summary": r".*",
    "lowrank_4096_audit": r".*",
}
STRUCTURE = re.compile(r"^(\$?n\$?|layers|layers/blocks|heads|prompts|\$?t\$?|max \$?t\$?|\$?n\$?|\$?s\$?|seeds|steps|lr"
                       r"|init scale|sampled splits|\$\\ell\$)$")


def to_float(tok: str) -> float:
    sci = re.match(r"([-+]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{?([-+]?\d+)\}?", tok)
    return float(sci.group(1)) * 10 ** int(sci.group(2)) if sci else float(tok)


def cell_numbers(cell: str) -> list[tuple[float, bool]]:
    cell = re.sub(r"_\{[^}]*\}|_\d|\^\{[^}]*\}", "", cell)
    cell = cell.replace("--", " ")
    return [(to_float(m.group(0)), cell[m.end():].lstrip().startswith("\\%")) for m in NUM.finditer(cell)]


def parse(tex: str) -> list[dict]:
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\begin\{tabular\}\[[^\]]*\]\{(?:[^{}]|\{[^{}]*\})*\}(.*?)\\end\{tabular\}",
                 lambda m: m.group(1).replace("\\\\", " "), tex, flags=re.S)
    out = []
    for body in re.findall(r"\\begin\{tabular\}(?:\{(?:[^{}]|\{[^{}]*\})*\})(.*?)\\end\{tabular\}", tex, re.S):
        head, rows, seen_mid = [], [], False
        for raw in body.split("\\\\"):
            if "\\midrule" in raw:
                seen_mid = True
            line = re.sub(r"\\(toprule|midrule|bottomrule|hline|cmidrule(\([^)]*\))?\{[^}]*\})", "", raw).strip()
            if not line:
                continue
            cells = [c.strip() for c in line.split("&")]
            (rows if seen_mid else head).append(cells)
        out.append({"head": head, "rows": rows})
    return out


def column_class(header: str) -> str:
    h = re.sub(r"\\(mathrm|widehat|texttt|text)\b|[{}!]|\\[,;]", "", header).strip().lower()
    if STRUCTURE.match(h):
        return "structure"
    if "pr(" in h or "\\%" in h:
        return "pct"
    if re.search(r"\bj\b|j_|j\^|\\delta\}?j|quartile", h):
        return "median" if re.search(r"\bmed", h) else "rank"
    return "cont"


def headers(tab: dict, ncol: int) -> list[str]:
    cols = [""] * ncol
    for row in tab["head"]:
        if len(row) == ncol:
            cols = [f"{a} {b}".strip() for a, b in zip(cols, row)]
    return cols


def compare(stored: str, replicated: str, expected_re: str | None) -> dict:
    a, b = parse(open(stored).read()), parse(open(replicated).read())
    res = {"violations": [], "order": [], "changed": [], "n": 0, "n_checked": 0, "max_rel": 0.0}
    if len(a) != len(b) or any(len(x["rows"]) != len(y["rows"]) for x, y in zip(a, b)):
        res["structure"] = "row structure differs"
        return res
    for ti, (ta, tb) in enumerate(zip(a, b)):
        ncol = max((len(r) for r in ta["rows"]), default=0)
        hdr = headers(ta, ncol)
        entries = []
        for ri, (ra, rb) in enumerate(zip(ta["rows"], tb["rows"])):
            label = ra[0]
            if len(ra) != len(rb) or re.sub(NUM, "#", label) != re.sub(NUM, "#", rb[0]):
                res["structure"] = f"row {ri + 1} differs: `{label}` vs `{rb[0]}`"
                return res
            expected = expected_re is not None and re.search(expected_re, label) is not None
            for ci, (ca, cb) in enumerate(zip(ra, rb)):
                na, nb = cell_numbers(ca), cell_numbers(cb)
                if len(na) != len(nb):
                    res["structure"] = f"row `{label}`, column {ci + 1}: `{ca}` vs `{cb}`"
                    return res
                col = hdr[ci] if ci < len(hdr) else ""
                for k, ((x, pct), (y, _)) in enumerate(zip(na, nb)):
                    res["n"] += 1
                    rel = abs(x - y) / max(abs(x), abs(y), 1e-12)
                    res["max_rel"] = max(res["max_rel"], rel)
                    where = f"`{label}` / {col or f'col {ci + 1}'}"
                    if expected:
                        if x != y:
                            res["changed"].append(f"{where}: {x:g} -> {y:g}")
                        continue
                    cls = "pct" if pct else ("structure" if ci == 0 else column_class(col))
                    res["n_checked"] += 1
                    if cls != "cont" and abs(x - y) > TOL[cls] + 1e-9:
                        res["violations"].append(f"{where}: {x:g} -> {y:g} ({cls}, tol {TOL[cls]:g})")
                    if x * y < 0:
                        res["order"].append(f"{where}: sign flip {x:g} -> {y:g}")
                    elif k == 0 and ci > 0:
                        entries.append((ri, ci, cls, x, y, where))
        for e, f in itertools.combinations(entries, 2):
            if e[2] != f[2] or not (e[0] == f[0] or e[1] == f[1]):
                continue
            tol = TOL[e[2]]
            if (e[3] - f[3] > tol and f[4] - e[4] > tol) or (f[3] - e[3] > tol and e[4] - f[4] > tol):
                res["order"].append(f"{e[5]} vs {f[5]}: {e[3]:g} vs {f[3]:g} -> {e[4]:g} vs {f[4]:g}")
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stored", required=True)
    p.add_argument("--replicated", required=True)
    p.add_argument("--regenerated-list", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    regenerated = [l.strip() for l in open(args.regenerated_list) if l.strip()]
    tables = sorted(f for f in regenerated if f.startswith("tables/"))
    figures = sorted(f for f in regenerated if f.startswith("figures/"))
    stored_all = sorted(f"tables/{f}" for f in os.listdir(args.stored) if f.endswith(".tex"))

    lines = ["# Comparison with the paper's tables", "",
             "Tolerances (fixed before the run's outputs were read; see `source/replication/compare_results.py`): "
             "structure and median ranks exact, other rank statistics +-1, percentages +-2 points, "
             "continuous values reported only; no order swaps or sign flips within a row or column. "
             "Rows fed by the left-padding and 8B T=4096 `input_layernorm` bugs are expected to change "
             "and get no verdict.", "",
             "| Table | Verdict | Numbers | Checked | Out of tol. | Order/sign | Expected changes | Max rel. diff |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    details = []
    for t in tables:
        name = os.path.basename(t)[:-4]
        s_path = os.path.join(args.stored, os.path.basename(t))
        r_path = os.path.join(args.replicated, os.path.basename(t))
        if not os.path.exists(s_path):
            lines.append(f"| `{t}` | new (no stored version) | | | | | | |")
            continue
        c = compare(s_path, r_path, EXPECTED_CHANGE.get(name))
        if "structure" in c:
            lines.append(f"| `{t}` | STRUCTURE: {c['structure']} | | | | | | |")
            continue
        if c["n_checked"] == 0:
            verdict = "expected change" if c["changed"] else "identical"
        else:
            verdict = "PASS" if not (c["violations"] or c["order"]) else "FAIL"
        lines.append(f"| `{t}` | {verdict} | {c['n']} | {c['n_checked']} | {len(c['violations'])} | "
                     f"{len(c['order'])} | {len(c['changed'])} | {c['max_rel']:.3g} |")
        if c["violations"] or c["order"] or c["changed"]:
            details += ["", f"### `{t}`", ""]
            details += [f"- out of tolerance: {v}" for v in c["violations"]]
            details += [f"- order/sign: {v}" for v in c["order"]]
            details += [f"- expected change: {v}" for v in c["changed"]]
    used = {os.path.basename(t) for t in tables}
    not_regen = [t for t in stored_all if os.path.basename(t) not in used]
    lines += ["", "## Details"] + (details or ["", "- none"])
    lines += ["", "## Figures regenerated (inspect visually against `paper/figures/`)", ""]
    lines += [f"- `{f}`" for f in figures] or ["- none"]
    lines += ["", "## Paper tables not regenerated by this run", ""]
    lines += [f"- `{t}`" for t in not_regen] or ["- none"]
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
