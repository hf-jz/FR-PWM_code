"""Shot-level statistics for the archived comparison: paired differences, effect size, cluster bootstrap.

Continuous frames and library samples are not independent replicates. This script therefore treats the
discharge (or the sample) as the unit, pairs the paths within a unit, and reports a bootstrap confidence
interval over units plus a paired signed-rank test with Holm correction.
"""
import csv
import json
import statistics

import numpy as np
from scipy import stats

OUT = "stage9/stats_report.json"
RNG = np.random.default_rng(20261109)


def load_comparison():
    rows = list(csv.DictReader(open("stage5/data/figure4_comparison.csv")))
    per = {}
    truth_given = False
    for r in rows:
        key = r["sample_id"]
        d = per.setdefault(key, {"task": r["task_type"], "true": r["true_value"],
                                 "in_domain": r["in_domain"], "noise": r["noise_level"]})
        if r["true_value"].strip():
            truth_given = True
        for path in ("spectral", "physical", "fused"):
            v = r.get(path + "_prediction", "")
            if v:
                d[path] = float(v)
    return per, truth_given


REPLAY_110 = "stage5/data/mast_frame_logs.csv"
REPLAY_28 = "stage12/campaign_frames.csv"


def per_discharge_replay(path, approved_key="approved", shot_key="discharge_id"):
    rows = list(csv.DictReader(open(path)))
    by = {}
    for r in rows:
        v = str(r[approved_key]).strip().lower()
        flag = 1.0 if v in ("true", "1", "1.0") else 0.0
        by.setdefault(r[shot_key], []).append(flag)
    return [np.mean(v) for v in by.values()], len(by), len(rows)


def domain_shift():
    a, na, fa = per_discharge_replay(REPLAY_110)
    b, nb, fb = per_discharge_replay(REPLAY_28, approved_key="allowed", shot_key="shot")
    a, b = np.array(a), np.array(b)
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    boot = [np.mean(RNG.choice(a, a.size)) - np.mean(RNG.choice(b, b.size)) for _ in range(10000)]
    # Cliff's delta
    gt = sum((1 if x > y else (-1 if x < y else 0)) for x in a for y in b) / (a.size * b.size)
    return dict(campaign_a_units=na, campaign_a_frames=fa, campaign_a_mean=float(a.mean()),
                campaign_b_units=nb, campaign_b_frames=fb, campaign_b_mean=float(b.mean()),
                diff=float(a.mean() - b.mean()),
                diff_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                p_mannwhitney=float(p), cliffs_delta=float(gt))


def rel_err(d, path):
    t = d.get("true")
    if not t or path not in d:
        return None
    t = float(t)
    if t == 0:
        return None
    return abs(d[path] - t) / abs(t)


def paired(per, a, b):
    pairs = []
    for k, d in per.items():
        ea, eb = rel_err(d, a), rel_err(d, b)
        if ea is not None and eb is not None:
            pairs.append((k, ea, eb))
    ea = np.array([p[1] for p in pairs])
    eb = np.array([p[2] for p in pairs])
    diff = eb - ea
    if len(diff) < 6:
        return None
    stat, p = stats.wilcoxon(diff, zero_method="wilcox")
    # rank-biserial correlation as effect size
    pos = float(np.sum(stats.rankdata(np.abs(diff))[diff > 0]))
    neg = float(np.sum(stats.rankdata(np.abs(diff))[diff < 0]))
    rbc = (pos - neg) / (pos + neg) if (pos + neg) else 0.0
    boot = [np.median(RNG.choice(diff, size=diff.size, replace=True)) for _ in range(10000)]
    return dict(n=len(diff), median_diff=float(np.median(diff)),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                p_wilcoxon=float(p), rank_biserial=float(rbc),
                median_a=float(np.median(ea)), median_b=float(np.median(eb)))


def cluster_coverage(path="stage5/data/conformal_predictions.csv"):
    rows = [r for r in csv.DictReader(open(path))
            if r["y_true"] and r["lower"] and r["upper"]]
    by = {}
    for r in rows:
        hit = float(r["lower"]) <= float(r["y_true"]) <= float(r["upper"])
        by.setdefault(r["discharge_id"], []).append(hit)
    units = [np.mean(v) for v in by.values()]
    overall = float(np.mean([h for v in by.values() for h in v]))
    boot = [np.mean(RNG.choice(units, size=len(units), replace=True)) for _ in range(10000)]
    n = sum(len(v) for v in by.values())
    k = int(round(overall * n))
    wilson = stats.binomtest(k, n, 0.9).proportion_ci(method="wilson")
    return dict(units=len(by), frames=n, coverage=overall,
                cluster_bootstrap_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                wilson_ci=[float(wilson.low), float(wilson.high)],
                min_unit_cov=float(np.min(units)), max_unit_cov=float(np.max(units)))


def main():
    per, truth_given = load_comparison()
    out = {"units_library": len(per), "truth_column_present": truth_given, "comparisons": {}}
    raw = {}
    for a, b in (("spectral", "fused"), ("physical", "fused")):
        r = paired(per, a, b)
        if r:
            raw["%s_vs_%s" % (a, b)] = r
    # Holm correction over the two tests
    ks = sorted(raw, key=lambda k: raw[k]["p_wilcoxon"])
    m = len(ks)
    for i, k in enumerate(ks):
        raw[k]["p_holm"] = min(1.0, raw[k]["p_wilcoxon"] * (m - i))
    out["comparisons"] = raw
    out["conformal"] = cluster_coverage()
    out["domain_shift"] = domain_shift()

    import os
    os.makedirs("stage9", exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)

    for k, v in raw.items():
        print("%-22s n=%3d  median %.4f vs %.4f  delta %+.4f  CI [%+.4f, %+.4f]  p=%.2e  p_holm=%.2e  r=%+.2f"
              % (k, v["n"], v["median_a"], v["median_b"], v["median_diff"], v["ci95"][0], v["ci95"][1],
                 v["p_wilcoxon"], v["p_holm"], v["rank_biserial"]))
    c = out["conformal"]
    print("coverage %.3f over %d units / %d frames  cluster CI [%.3f, %.3f]  Wilson [%.3f, %.3f]"
          % (c["coverage"], c["units"], c["frames"], c["cluster_bootstrap_ci"][0],
             c["cluster_bootstrap_ci"][1], c["wilson_ci"][0], c["wilson_ci"][1]))


if __name__ == "__main__":
    main()
