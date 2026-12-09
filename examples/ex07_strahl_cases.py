"""The nine STRAHL cases: the table row is a computation on record A29, not a transcription.

The paper prints, per case, the radial median and the 95th percentile of the absolute relative
error of the total density. Both are recomputed here from the shipped comparison rows and
asserted against the printed values, so a drifting table is caught by running this file.

Case c9 is the exception and the code says so plainly: its archived rows predate the
per-charge-state fix, so the shipped file cannot reproduce the printed 1.52 / 5.97 % (before)
or 0.89 % (after). Those numbers come from a later run whose per-row output was not retained;
recomputing them here would be fabrication, so the file reports the archived median and stops.
"""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

PRINTED = {                      # case -> (median %, p95 %) as printed in the table
    "c1": (0.21, 0.21),
    "c2": (0.55, 0.55),
    "c3": (0.16, 0.16),
    "c4": (0.21, 0.21),
    "c5": (0.21, 0.21),
    "c6": (0.22, 0.24),
    "c7": (0.24, 0.25),
    "c8": (0.21, 0.21),
}


def p95(values):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]


def main():
    rows = list(csv.DictReader(open(paths.record("A29_STRAHL_Cases", "strahl_comparison.csv"))))
    # the archived case ids are descriptive; c6-c9 are the neoclassical variants
    id_of = {"c1": "c1", "c2": "c2", "c3": "c3", "c4": "c4", "c5": "c5",
             "c6": "fsm", "c7": "mst", "c8": "neo0", "c9": "qf100"}
    by_case = {}
    for r in rows:
        raw = r["case_id"]
        case = next(c for c, tag in id_of.items() if raw.startswith(tag))
        by_case.setdefault(case, []).append(abs(float(r["relative_error"])) * 100.0)

    print("%-4s %5s %8s %8s   %s" % ("case", "rows", "median", "p95", "printed"))
    for case, (med, tail) in PRINTED.items():
        vals = by_case[case]
        m, p = statistics.median(vals), p95(vals)
        ok = abs(m - med) < 0.006 and abs(p - tail) < 0.006
        print("%-4s %5d %8.3f %8.3f   %.2f / %.2f  %s"
              % (case, len(vals), m, p, med, tail, "ok" if ok else "MISMATCH"))
        assert ok, (case, m, p, med, tail)

    worst = max(PRINTED.items(), key=lambda kv: kv[1][0])
    print("worst verified case: %s at %.2f %% median (the frozen criterion is 1 %%)" % (worst[0], worst[1][0]))
    assert worst[1][0] < 1.0

    c9 = by_case["c9"]
    print("c9 archived rows: %d, median %.2f %%, p95 %.2f %% -- pre-fix run, not the printed row"
          % (len(c9), statistics.median(c9), p95(c9)))
    print("printed for c9: 1.52 / 5.97 % before the per-charge-state fix, 0.89 % after; the later run's\n"
          "per-row output is not retained, so this file reports it rather than recomputes it")


if __name__ == "__main__":
    main()
