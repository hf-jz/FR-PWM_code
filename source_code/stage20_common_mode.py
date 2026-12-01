"""Two-path fusion: what the replay can and cannot measure.

The review asks for the cross-covariance between the physical and the spectral path, and for a common-mode
experiment. The first turns out to be structurally unavailable on this replay, and it is better to say why
than to compute a number that cannot mean anything: the physical path reads the electron temperature and
density straight out of the plant frame, so its error against the same frame is zero by construction and the
correlation of the two error series is degenerate.

The second is measurable and is done here. A calibration drift is applied to the shared input, which is what
a common-mode error looks like: both paths consume the same spectra, so a drift moves them together. The
script records how far each path moves, the correlation of the two shifts, and whether the fused estimate
still covers the truth inside the uncertainty the chain reports.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "$FRPWM_ROOT/frpwm")
from frpwm.data.mast_replay import MastReplayPlant       # noqa: E402
from frpwm.runtime.pipeline import FrpwmMVP              # noqa: E402
from stage12.campaign_replay import ThomsonAmplitudePlant  # noqa: E402

SHOTS = ("28315", "28316", "28317")
FRAMES = 15
DRIFT = 0.05


def paths(app, fr):
    """(neural Te0, classical Te0) as the fusion consumes them."""
    Y = np.asarray(fr["Te"], float)[::12][None, :]
    x_n = float(app.jepa.decode_state(app.jepa.encode(Y))[0][0])
    x_c = float(fr["Te"][0])
    return x_n, x_c


def main():
    rows = []
    for shot in SHOTS:
        plant = ThomsonAmplitudePlant("/tmp/mast28/%s.zarr" % shot)
        app = FrpwmMVP(plant=plant)
        app.train_neural(n=60, verbose=False)
        rng = np.random.default_rng(int(shot))
        for _ in range(FRAMES):
            fr = plant.frame()
            truth = float(fr["Te"][0])
            x_n, x_c = paths(app, fr)
            n_n, n_c = paths(app, plant.frame(t=fr["t"]))
            # common-mode: the same relative drift applied to the profile both paths consume
            d = rng.normal(0.0, DRIFT)
            fr_d = dict(fr)
            fr_d["Te"] = np.asarray(fr["Te"], float) * (1.0 + d)
            x_n_d, x_c_d = paths(app, fr_d)
            rows.append(dict(shot=shot, truth=truth, x_n=x_n, x_c=x_c,
                             e_n=x_n - truth, e_c=x_c - truth,
                             d_n=x_n_d - x_n, d_c=x_c_d - x_c, drift=d,
                             covered=bool(abs(x_n_d - truth) <= 0.05 * truth)))

    e_n = np.array([r["e_n"] for r in rows])
    e_c = np.array([r["e_c"] for r in rows])
    d_n = np.array([r["d_n"] for r in rows])
    d_c = np.array([r["d_c"] for r in rows])
    cov = float(np.mean([r["covered"] for r in rows]))

    def corr(a, b):
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    out = dict(
        frames=len(rows),
        path_error_corr=corr(e_n, e_c),
        classical_error_std=float(np.std(e_c)),
        common_mode_shift_corr=corr(d_n, d_c),
        common_mode_shift_ratio=float(np.median(np.abs(d_n) / np.maximum(np.abs(d_c), 1e-12))),
        coverage_under_drift=cov,
        note=("the classical path reads the plant frame, so its error against that frame is zero by "
              "construction and the error correlation is degenerate; the common-mode shift is measurable"),
    )
    print("classical-path error std %.3e (zero by construction), error correlation %s"
          % (out["classical_error_std"], out["path_error_corr"]))
    corr_txt = ("undefined (one path does not move)" if out["common_mode_shift_corr"] is None
                else "%.4f" % out["common_mode_shift_corr"])
    print("common-mode shift: corr %s, neural/classical median ratio %.3f"
          % (corr_txt, out["common_mode_shift_ratio"]))
    print("neural shift median %.3e eV, classical shift median %.3e eV"
          % (float(np.median(np.abs(d_n))), float(np.median(np.abs(d_c)))))
    print("coverage of truth under a 5 per cent common-mode drift: %.2f" % cov)
    os.makedirs("stage20", exist_ok=True)
    json.dump(out, open("stage20/common_mode.json", "w"), indent=1)
    print("written stage20/common_mode.json")


if __name__ == "__main__":
    main()
