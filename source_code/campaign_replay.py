"""Cross-campaign replay: drive the FR-PWM pipeline with real FAIR-MAST shots 28315-28324.

The 11xxx campaign the chain was validated on and this 28xxx impurity-transport campaign are different
discharges with different densities and currents, so this is a domain shift at the input level. For each
shot the runner records boundedness (Q, OOD), the safety verdict distribution and the per-frame latency,
and writes stage12/campaign_report.json + campaign_frames.csv.
"""
import csv
import json
import os
import sys

import numpy as np
import zarr

sys.path.insert(0, "$FRPWM_ROOT/frpwm")
from frpwm.data.mast_replay import MastReplayPlant   # noqa: E402
from frpwm.runtime.pipeline import FrpwmMVP         # noqa: E402

SHOTS = [str(s) for s in range(28315, 28325)]
SRC = "/tmp/mast28"
MAX_FRAMES = 60


class ThomsonAmplitudePlant(MastReplayPlant):
    """Replay plant whose core electron temperature comes from Thomson, not from the 600 eV default.

    The profile shape stays the template one (no chord geometry is available to map the measured 131
    radial points onto rho), but the amplitude is the measured core temperature at each frame.
    """

    def __init__(self, zpath, **kw):
        super().__init__(zpath, **kw)
        z = zarr.open(zpath, mode="r")
        self._t_te = np.asarray(z["summary"]["time"][...], float)
        self._te_core = np.asarray(z["summary"]["te_core"][...], float)

    def frame(self, t=None):
        t_use = float(self.t_grid[self._idx]) if t is None else float(t)
        te = float(np.interp(t_use, self._t_te, self._te_core))
        if np.isfinite(te) and te > 1.0:
            self.te0 = te
        return super().frame(t)


def run(path):
    plant = ThomsonAmplitudePlant(path)
    app = FrpwmMVP(plant=plant)
    app.train_neural(n=60, verbose=False)
    n = min(len(plant.t_grid), MAX_FRAMES)
    rows = []
    for _ in range(n):
        r = app.step()
        rows.append(dict(t=float(r["t"]), Q=float(r["Q"]) if r["Q"] is not None else None,
                         ood=float(r["ood"]), decision=str(r["decision"]),
                         allowed=bool(r["allowed"]), degrade=str(r["degrade"]),
                         regime=str(r["regime"]), latency_ms=float(r["latency_ms"])))
    return plant.shot_id, rows


def summarise(shot, rows):
    Q = np.array([r["Q"] for r in rows if r["Q"] is not None], float)
    ood = np.array([r["ood"] for r in rows], float)
    lat = np.array([r["latency_ms"] for r in rows], float)
    dec = {}
    for r in rows:
        dec[r["decision"]] = dec.get(r["decision"], 0) + 1
    return dict(shot=shot, frames=len(rows),
                Q_median=float(np.median(Q)) if Q.size else None,
                Q_min=float(Q.min()) if Q.size else None, Q_max=float(Q.max()) if Q.size else None,
                Q_finite=bool(np.isfinite(Q).all()) if Q.size else None,
                ood_median=float(np.median(ood)), ood_max=float(ood.max()),
                allowed_frac=float(np.mean([r["allowed"] for r in rows])),
                decisions=dec,
                degrade_any=sorted({r["degrade"] for r in rows}),
                latency_ms_median=float(np.median(lat)),
                latency_ms_p95=float(np.percentile(lat, 95)))


def main():
    summ, frames = [], []
    for s in SHOTS:
        p = os.path.join(SRC, "%s.zarr" % s)
        if not os.path.exists(p):
            print(s, "missing"); continue
        try:
            shot, rows = run(p)
        except Exception as exc:  # noqa: BLE001
            print(s, "FAILED", type(exc).__name__, exc); continue
        d = summarise(shot, rows)
        summ.append(d)
        frames.extend(dict(shot=shot, **r) for r in rows)
        print(json.dumps(d))

    json.dump(summ, open("stage12/campaign_report.json", "w"), indent=1)
    if frames:
        keys = list(frames[0])
        with open("stage12/campaign_frames.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(frames)

    if summ:
        print("\nshots %d | frames %d" % (len(summ), sum(d["frames"] for d in summ)))
        print("Q finite everywhere: %s" % all(d["Q_finite"] for d in summ if d["Q_finite"] is not None))
        print("Q median across shots: %.3f (min %.3f max %.3f)" % tuple(
            [np.median([d["Q_median"] for d in summ if d["Q_median"] is not None]),
             min(d["Q_min"] for d in summ if d["Q_min"] is not None),
             max(d["Q_max"] for d in summ if d["Q_max"] is not None)]))
        print("OOD median across shots: %.3f | allowed fraction min %.3f" % (
            np.median([d["ood_median"] for d in summ]),
            min(d["allowed_frac"] for d in summ)))
        print("latency median %.1f ms, p95 max %.1f ms" % (
            np.median([d["latency_ms_median"] for d in summ]),
            max(d["latency_ms_p95"] for d in summ)))


if __name__ == "__main__":
    main()
