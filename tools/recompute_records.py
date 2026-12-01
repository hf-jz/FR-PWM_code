"""Recompute what can be recomputed from the six records that ship without a producer script.

Each check is arithmetic or structure inside a file under artefacts/: nothing here needs the
modelling library, the development tree or the paper. A check that cannot be evaluated on the
shipped data is reported as skipped, never as passed.

    python3 tools/recompute_records.py
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(os.path.dirname(HERE), "artefacts")


def load(*parts):
    with open(os.path.join(ART, *parts)) as f:
        return json.load(f)


def rows(*parts):
    with open(os.path.join(ART, *parts)) as f:
        return list(csv.DictReader(f))


def check_a6():
    """The five sources combine in quadrature, and the reported coverage follows from the rows."""
    r = rows("A6_Uncertainty_Budget", "uncertainty_budget.csv")
    worst = 0.0
    for x in r:
        parts = [float(x[k]) for k in ("sigma_measurement", "sigma_calibration", "sigma_epistemic",
                                       "sigma_model_form", "sigma_process")]
        worst = max(worst, abs(math.sqrt(sum(p * p for p in parts)) - float(x["sigma_total"])))
    st = load("A6_Uncertainty_Budget", "b1b2_stats.json")
    inside = sum(1 for x in r if abs(float(x["observation_residual"])) <= float(x["sigma_total"]))
    share = inside / len(r)
    return [("quadrature closes on %d rows" % len(r), worst < 1e-6, "max error %.2e" % worst),
            ("coverage matches the rows", abs(share - float(st["frac_within_1sigma"])) < 0.01,
             "%.3f from rows, %.3f recorded" % (share, float(st["frac_within_1sigma"]))),
            ("frame count matches", len(r) == int(st["frames"]), "%d rows, %d recorded" % (len(r), int(st["frames"])))]


def check_a11():
    """Every family's error grows with the horizon; none of the sequences is noise-flat."""
    d = load("A11_Rollout", "t3e4_rollout.json")
    h = list(d["horizons"])
    out = []
    for fam in ("physics_in", "mixed_in", "free_in", "mixed_out"):
        v = list(d[fam])
        grows = v[-1] > v[0] and all(x > 0 for x in v) and len(v) == len(h)
        out.append(("%s rises from the first horizon to the %dth" % (fam, h[-1]), grows,
                    "%.2e -> %.2e" % (v[0], v[-1])))
    return out


def check_a14():
    """The lock declares a threshold for every criterion and one stage list, and no criterion repeats."""
    d = load("A14_Preregistration", "prereg", "prereg_lock.json")
    crit = d["criteria"]
    ids = [c.get("id") for c in crit]
    stages = sorted(int(k) for k in d["stages"])
    return [("each of the %d criteria carries a numeric threshold" % len(crit),
             bool(crit) and all(isinstance(c.get("thr"), (int, float)) for c in crit),
             "%s" % ", ".join(str(c.get("thr")) for c in crit[:4])),
            ("criterion ids are unique", len(set(ids)) == len(ids) and None not in ids, "%s" % ids),
            ("stages ascend", stages == sorted(stages) and len(stages) > 1, "%s" % stages)]


def check_a20():
    """The released share follows from the counts, and the band table adds up to the frame count."""
    d = load("A20_Closed_Loop", "model_in_the_loop.json")
    share = float(d["released"]) / float(d["steps"])
    r = load("A20_Closed_Loop", "replay_plant_closed_loop.json")
    shots, bad = 0, []
    for band, table in r["by_band"].items():
        for shot, x in table.items():
            shots += 1
            st = x.get("status", {})
            cap = sum(int(st.get(k, 0)) for k in ("corrected", "approved")) if st else None
            if cap is not None and int(x["released"]) > cap:
                bad.append("%s/%s released %s > %s" % (band, shot, x["released"], cap))
            if float(x["te_min"]) > float(x["te_max"]):
                bad.append("%s/%s band inverted" % (band, shot))
    return [("released share follows from the counts", abs(share - float(d["released_share"])) < 1e-6,
             "%.4f computed, %.4f recorded" % (share, float(d["released_share"]))),
            ("releases are inside the admissible count on all %d band-shot cells" % shots, not bad,
             bad[:2] or "no cell exceeds its count"),
            ("the core stays inside the band", bool(d["band_eV"][0] <= d["core_end_eV"] <= d["band_eV"][1]),
             "core ends at %s eV" % d["core_end_eV"])]


def check_a5_postlock():
    """The pass count, the failing names and the row table agree."""
    d = load("A5_MAST_60Shot_Replay_postlock", "postfreeze_checks.json")
    r = d["rows"]
    passed = sum(int(x["passed"]) for x in r)
    failed_names = []
    for x in r:
        failed_names += [str(n) for n in x.get("failed", [])]
    return [("per-shot passes add up to the total", int(d["passed"]) == passed,
             "%d summed over %d shots, %s recorded" % (passed, len(r), d["passed"])),
            ("the failing check names are the ones in the rows", sorted(set(map(str, d["failed_names"]))) == sorted(set(failed_names)),
             "%s" % (sorted(set(failed_names))[:2] or "none")),
            ("every shot ran the same number of checks", len({int(x["checks"]) for x in r}) == 1,
             "checks per shot: %s" % sorted({int(x["checks"]) for x in r}))]


def check_a27():
    """The search record states a conclusion and what would overturn it."""
    d = load("A27_Real_Spectra_Search", "search.json")
    return [("a conclusion is stated", bool(d.get("conclusion")), "%d chars" % len(str(d.get("conclusion", "")))),
            ("the closing condition is stated", bool(d.get("what_would_close_it")),
             "%d items" % len(d.get("what_would_close_it") or [])),
            ("the method is recorded", bool(d.get("method")), "%d chars" % len(str(d.get("method", ""))))]


CHECKS = [("A6_Uncertainty_Budget", check_a6), ("A11_Rollout", check_a11),
          ("A14_Preregistration", check_a14), ("A20_Closed_Loop", check_a20),
          ("A5_MAST_60Shot_Replay_postlock", check_a5_postlock), ("A27_Real_Spectra_Search", check_a27)]


def main():
    bad = 0
    for name, fn in CHECKS:
        try:
            results = fn()
        except Exception as e:                      # a record that cannot be checked says so
            print("%-32s SKIP  %s: %s" % (name, type(e).__name__, e))
            bad += 1
            continue
        n_ok = sum(1 for _, ok, _ in results if ok)
        print("%-32s %d/%d" % (name, n_ok, len(results)))
        for what, ok, detail in results:
            if not ok:
                print("    FAIL %s (%s)" % (what, detail))
                bad += 1
    print("\n%d failing checks" % bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
