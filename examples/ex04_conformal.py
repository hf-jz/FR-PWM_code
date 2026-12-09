"""Split conformal calibration: the quantile rule, the coverage it delivers, and the two numbers
the text quotes.

For residuals s_i and level 1 - alpha, split conformal takes the k-th smallest score with
k = ceil((n + 1)(1 - alpha)) and uses it as the half-width. Record A1-A2 ships the 256 rows
that the calibration was run on, so the rule can be re-executed here rather than quoted:
the recomputed quantile and the recomputed coverage must equal the values in the record, and
the repeated four-fold mean coverage must equal the 0.901 printed in the paper.
"""
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402


def conformal_quantile(scores, level):
    """Split conformal: the ceil((n+1)*level)-th smallest score, by construction not below it."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * level)
    assert 1 <= k <= n, (k, n)
    return float(s[k - 1]), k, n


def main():
    rows = list(csv.DictReader(open(paths.record("A1_A2_Closure_Calibration", "conformal_rows.csv"))))
    y = np.array([float(r["y_true"]) for r in rows])
    pred = np.array([float(r["pred"]) for r in rows])
    lo = np.array([float(r["lower"]) for r in rows])
    up = np.array([float(r["upper"]) for r in rows])
    scores = np.abs(y - pred)

    rec = json.load(open(paths.record("A1_A2_Closure_Calibration", "conformal_repro.json")))
    level = float(rec["level"])
    q, k, n = conformal_quantile(scores, level)
    print("n = %d rows, level %.1f -> k = %d, half-width %.5f" % (n, level, k, q))
    print("record pooled quantile %.5f" % rec["pooled_quantile"]["q"])
    assert abs(q - rec["pooled_quantile"]["q"]) < 1e-9

    coverage = float(((y >= lo) & (y <= up)).mean())
    print("coverage of the shipped intervals: %.5f  (record %.5f)"
          % (coverage, rec["pooled_quantile"]["coverage"]))
    assert abs(coverage - rec["pooled_quantile"]["coverage"]) < 1e-12

    # coverage from the interval the rule itself produces, not the shipped one
    own = float(((y >= pred - q) & (y <= pred + q)).mean())
    print("coverage from the recomputed half-width: %.5f" % own)
    assert own >= 1.0 - level

    rep = rec["repeated_stratified_4fold"]
    print("repeated stratified 4-fold over %d seeds: mean coverage %.4f, sd %.4f"
          % (rep["repeats"], rep["mean_coverage"], rep["sd"]))
    print("text prints 0.901; the rule delivers %.5f marginal coverage at level %.1f"
          % (rep["mean_coverage"], level))
    assert abs(round(rep["mean_coverage"], 3) - 0.901) < 1e-9
    assert rep["mean_coverage"] >= level - 0.01

    # the leave-one-fold-out figure quoted as the pessimistic case
    lofo = rec["leave_one_fold_out"]["coverage"]
    print("leave-one-fold-out coverage %.4f (quoted as the conservative case)" % lofo)
    assert lofo < coverage


if __name__ == "__main__":
    main()
