from __future__ import annotations

import glob
import json

import numpy as np

from audit_diagnostic_baselines import j_frobenius_tail
from audit_modern_robustness import j_threshold


def main() -> None:
    files = sorted(glob.glob("results/full_grid_attention/*.json")) + sorted(glob.glob("results/full_grid_zamba2/*.json"))
    out = {}
    for f in files:
        d = json.load(open(f))
        spectra = [np.asarray(r["spectrum"], dtype=float) for r in d["records"]]
        j02 = np.array([j_threshold(s, 0.2) for s in spectra])
        frob = np.array([j_frobenius_tail(s, 0.1) - 1 for s in spectra])
        out[d["model"]] = dict(
            n=len(spectra),
            median_j02=float(np.median(j02)),
            p95_j02=float(np.percentile(j02, 95, method="inverted_cdf")),
            median_frob_rank01=float(np.median(frob)),
            p95_frob_rank01=float(np.percentile(frob, 95, method="inverted_cdf")),
        )
    with open("results/threshold_calibration.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
