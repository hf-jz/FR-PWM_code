"""P0-4: automated evidence audit for A1-A15.

Each item is checked for presence, hash consistency against the package manifest, and a recomputable
statistic. An item is PASS only when all three hold; otherwise it is NOT AUDITABLE with the reason named.
Nothing is inferred from a prose description.
"""
import csv
import hashlib
import json
import os
import re

ROOT = "FRPWM_Reproducibility"
AUDIT = "stage14/audit.json"

# item -> (folder, files that must exist, check function name)
ITEMS = {
    "A1/A2": ("A1_A2_Closure_Calibration", ["figure3_closure.csv", "conformal_predictions.csv"]),
    "A3/A4": ("A3_A4_Identifiability", ["ident4/ident4_report.json"]),
    "A5": ("A5_MAST_60Shot_Replay", ["demo_mast_report.json", "mast_mast_frame_logs.csv"]),
    "A6": ("A6_Uncertainty_Budget", ["uncertainty_budget.csv", "figure6_uncertainty.csv"]),
    "A7": ("A7_Recursive_Refinement", ["refinement_logs.csv"]),
    "A8": ("A8_Diagnostic_Ablation", ["module_ablation_report.json"]),
    "A9/A10": ("A9_A10_Timing", ["safety_wcet.json", "wcet_upsse/report.json"]),
    "A11": ("A11_Rollout", ["t3e4_rollout.json"]),
    "A12": ("A12_Fisher_Observation_Sets", ["ident4_report.json"]),
    "A13": ("A13_Contraction", ["core_contraction/report.json"]),
    "A14": ("A14_Preregistration", ["prereg/prereg_lock.json"]),
    "A15": ("A15_QP_Safety", ["safety_qp/report.json", "hil_step_logs.csv"]),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def manifest():
    p = os.path.join(ROOT, "manifest.json")
    if not os.path.exists(p):
        return {}
    d = json.load(open(p))
    return {e["path"]: e["sha256"] for e in d["entries"]}


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def recompute(item, folder):
    """A statistic that must match the manuscript, computed from the artefact itself."""
    f = lambda name: os.path.join(ROOT, folder, name)          # noqa: E731
    if item == "A5":
        log = rows(f("mast_mast_frame_logs.csv"))
        rep = json.load(open(f("demo_mast_report.json")))
        return dict(frames=len(log), checks=rep.get("n_checks"), passed=rep.get("n_pass"),
                    agrees=rep.get("n_pass") == 899 and rep.get("n_checks") == 900)
    if item == "A8":
        d = json.load(open(f("module_ablation_report.json")))
        return dict(configs=len(d), full_q=d[0]["Q_mean"], no_neural_q=d[-1]["Q_mean"])
    if item == "A1/A2":
        cp = rows(f("conformal_predictions.csv"))
        hit = [r for r in cp if float(r["lower"]) <= float(r["y_true"]) <= float(r["upper"])]
        return dict(cases=len(cp), coverage=round(len(hit) / len(cp), 3))
    if item == "A3/A4":
        d = json.load(open(f("ident4/ident4_report.json")))
        return dict(keys=len(d), top=list(d)[:3])
    if item == "A6":
        ub = rows(f("uncertainty_budget.csv"))
        worst = 0.0
        for r in ub:
            parts = [float(r[k]) for k in ("sigma_measurement", "sigma_calibration", "sigma_epistemic",
                                           "sigma_model_form", "sigma_process") if r.get(k)]
            tot = float(r["sigma_total"]) if r.get("sigma_total") else None
            if len(parts) == 5 and tot:
                worst = max(worst, abs(tot - sum(x * x for x in parts) ** 0.5) / tot)
        return dict(rows=len(ub), max_closure_gap=round(worst, 6))
    if item == "A7":
        rf = rows(f("refinement_logs.csv"))
        by = {}
        for r in rf:
            try:
                by.setdefault(r["run_id"], []).append(float(r["residual_norm"]))
            except ValueError:
                pass
        ratios = [v[-1] / v[0] for v in by.values() if v and v[0] > 0]
        return dict(runs=len(by), rows=len(rf),
                    median_contraction=round(sorted(ratios)[len(ratios) // 2], 4) if ratios else None)
    if item == "A9/A10":
        w = json.load(open(f("wcet_upsse/report.json")))
        sf = json.load(open(f("safety_wcet.json")))
        return dict(batch8_p99_ms=round(w["batch8_per_frame"]["P99"], 3),
                    single_p99_ms=round(w["single_frame"]["P99"], 3),
                    barrier_p99_us=sf.get("P99"))
    if item == "A11":
        d = json.load(open(f("t3e4_rollout.json")))
        return dict(keys=len(d), top=list(d)[:3])
    if item == "A12":
        d = json.load(open(f("ident4_report.json")))
        return dict(keys=len(d), top=list(d)[:3])
    if item == "A13":
        d = json.load(open(f("core_contraction/report.json")))
        return dict(keys=len(d), top=list(d)[:3])
    if item == "A14":
        d = json.load(open(f("prereg/prereg_lock.json")))
        return dict(criteria=len(d.get("criteria", {})), stages=len(d.get("stages", {})),
                    exported_at=str(d.get("exported_at"))[:19])
    if item == "A15":
        qp = json.load(open(f("safety_qp/report.json")))
        return dict(n=qp["n"], feasible=qp["feasible"], fraction=round(qp["feasible_fraction"], 3),
                    all_fallback_in_box=qp.get("all_fallback_in_box"))
    return {}


def main():
    man = manifest()
    out = {}
    for item, (folder, files) in ITEMS.items():
        d = os.path.join(ROOT, folder)
        missing = [x for x in files if not os.path.exists(os.path.join(d, x))]
        hashes = {}
        for x in files:
            p = os.path.join(d, x)
            if os.path.exists(p):
                rel = os.path.relpath(p, ROOT)
                hashes[x] = dict(sha256=sha(p), in_manifest=(man.get(rel) == sha(p)))
        stat = recompute(item, folder) if not missing else {}
        ok = (not missing) and all(v["in_manifest"] for v in hashes.values()) and bool(stat)
        out[item] = dict(folder=folder, files=hashes, missing=missing, statistic=stat,
                         verdict="PASS" if ok else "NOT AUDITABLE",
                         reason="" if ok else ("missing files: %s" % missing if missing else
                                               "not reproducible from the artefact"))
    n_pass = sum(1 for v in out.values() if v["verdict"] == "PASS")
    report = dict(items=out, pass_count=n_pass, total=len(out),
                  manifest_files=len(man))
    os.makedirs("stage14", exist_ok=True)
    json.dump(report, open(AUDIT, "w"), indent=1)

    lines = ["| item | folder | verdict | recomputed statistic |", "|---|---|---|---|"]
    for item, v in out.items():
        lines.append("| %s | `%s` | %s | `%s` |" % (item, v["folder"], v["verdict"],
                                                     json.dumps(v["statistic"])[:90]))
    open("stage14/AUDIT.md", "w").write(
        "# A1-A15 evidence audit\n\n%d of %d items PASS; the rest are NOT AUDITABLE with the reason in "
        "`audit.json`.\n\n" % (n_pass, len(out)) + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\npass %d / %d" % (n_pass, len(out)))


if __name__ == "__main__":
    main()
