"""Module-level ablation on real replay input: remove the learned components one at a time.

Only components that the pipeline itself treats as optional (jepa / trm / world, each guarded by
`is not None`) can be removed this way; the classical chain, the shield and the supervisor have no bypass
and are therefore not ablated. Metrics are behavioural (approval, quality, out-of-domain score, latency)
because the replay has no truth for accuracy.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, "$FRPWM_ROOT/frpwm")
from frpwm.data.mast_replay import MastReplayPlant   # noqa: E402
from frpwm.runtime.pipeline import FrpwmMVP         # noqa: E402

SHOTS = [str(s) for s in range(28315, 28321)]
FRAMES = 40
CONFIGS = {
    "full": {},
    "no_jepa": {"jepa": None},
    "no_trm": {"trm": None},
    "no_world": {"world": None},
    "no_neural": {"jepa": None, "trm": None, "world": None},
}


def run_config(name, overrides):
    rows = []
    for shot in SHOTS:
        path = "/tmp/mast28/%s.zarr" % shot
        plant = MastReplayPlant(path)
        app = FrpwmMVP(plant=plant)
        app.train_neural(n=60, verbose=False)
        for k, v in overrides.items():
            setattr(app, k, v)
        for _ in range(FRAMES):
            r = app.step()
            c = r.get("c_est")
            rows.append(dict(shot=shot, Q=r["Q"], ood=r["ood"], allowed=bool(r["allowed"]),
                             decision=str(r["decision"]), lat=r["latency_ms"],
                             c_err=(abs(c - plant.c_frac) / plant.c_frac
                                    if c else None)))
    Q = [r["Q"] for r in rows if r["Q"] is not None]
    dec = {}
    for r in rows:
        key = "approved" if "'status': 'approved'" in r["decision"] else (
            "rejected" if "'status': 'rejected'" in r["decision"] else "corrected")
        dec[key] = dec.get(key, 0) + 1
    return dict(config=name, frames=len(rows),
                Q_mean=float(np.mean(Q)) if Q else None,
                Q_min=float(np.min(Q)) if Q else None,
                ood_mean=float(np.mean([r["ood"] for r in rows])),
                allowed_frac=float(np.mean([r["allowed"] for r in rows])),
                decisions=dec,
                lat_median=float(np.median([r["lat"] for r in rows])),
                c_err_median=float(np.median([r["c_err"] for r in rows if r["c_err"]])),
                c_err_p95=float(np.percentile([r["c_err"] for r in rows if r["c_err"]], 95)))


def main():
    os.makedirs("stage10", exist_ok=True)
    out = []
    for name, ov in CONFIGS.items():
        d = run_config(name, ov)
        out.append(d)
        print(json.dumps(d))
    base = next(d for d in out if d["config"] == "full")
    for d in out:
        d["delta_allowed"] = round(d["allowed_frac"] - base["allowed_frac"], 4)
        d["delta_Q"] = round((d["Q_mean"] or 0) - (base["Q_mean"] or 0), 4)
    json.dump(out, open("stage10/ablation_report.json", "w"), indent=1)
    with open("stage10/ablation_report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "frames", "Q_mean", "Q_min", "ood_mean",
                                           "allowed_frac", "lat_median", "delta_allowed", "delta_Q"])
        w.writeheader()
        for d in out:
            w.writerow({k: d[k] for k in w.fieldnames})
    print("\n%-10s %8s %8s %8s %8s" % ("config", "Q", "ood", "allowed", "lat_ms"))
    for d in out:
        print("%-10s %8.3f %8.3f %8.3f %8.1f" % (d["config"], d["Q_mean"] or 0, d["ood_mean"],
                                                 d["allowed_frac"], d["lat_median"]))


if __name__ == "__main__":
    main()
