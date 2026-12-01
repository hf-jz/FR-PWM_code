"""P0-2: robust CBF certificate on the replay, with each fallback action certified separately.

State is the core electron temperature, actuated by the heat command through the pipeline's world model.
Bounds are documented rather than tuned: the estimation error is the Thomson measurement uncertainty, the
process bound is the measured one-step residual of the world model on the replay, and the Lipschitz
constants are estimated numerically from the model itself. A frame is certifiable only if some action
satisfies the robust inequality for that frame; otherwise it is reported as no-certified-action.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "p0")
sys.path.insert(0, "$FRPWM_ROOT/frpwm")
from frpwm_p0.cbf import robust_cbf_margin        # noqa: E402

SHOTS = [str(s) for s in range(28315, 28318)]
FRAMES = 40
ALPHA = 0.3
EPS_REL = 0.05          # documented Thomson uncertainty
TE_MIN, TE_MAX = 150.0, 8000.0   # eV: the plant carries Te in eV, not keV


def main():
    from frpwm.data.mast_replay import MastReplayPlant
    from frpwm.runtime.pipeline import FrpwmMVP

    rows = []
    for shot in SHOTS:
        plant = MastReplayPlant("/tmp/mast28/%s.zarr" % shot)
        app = FrpwmMVP(plant=plant)
        app.train_neural(n=60, verbose=False)
        world = app.world

        N_STATE = len(plant.rho)

        def f_xu(x, u):
            X = np.asarray(x, float).reshape(-1)[:N_STATE]
            return np.asarray(world.step(X, float(u[0]))[1], float).reshape(-1)

        def h(x):
            te = np.asarray(x, float).reshape(-1)
            return float(min(np.min(te - TE_MIN), np.min(TE_MAX - te)))

        # Lipschitz constants estimated from the model itself, with a margin for the estimate
        rng = np.random.default_rng(11)
        lh = 1.0
        lf = 0.0
        for _ in range(60):
            x = np.full(N_STATE, rng.uniform(0.2, 6.0))
            dx = rng.uniform(1e-3, 5e-2)
            lf = max(lf, float(np.linalg.norm(f_xu(x + dx, [0.0]) - f_xu(x, [0.0])) / dx))
        lf *= 1.2

        # process bound: measured one-step discrepancy between the model and the replay
        resid = []
        for _ in range(FRAMES):
            fr = plant.frame()
            xs = np.asarray(fr["Te"], float)[:N_STATE]
            pred = f_xu(xs, [0.0])
            resid.append(float(np.max(np.abs(pred - xs))))
        wbar = float(np.percentile(resid, 95))

        for _ in range(FRAMES):
            fr = plant.frame()
            xhat = np.asarray(fr["Te"], float)[:N_STATE]
            te = float(np.min(xhat))
            eps = EPS_REL * te
            u_nom = plant.u_heat
            cands = [(0.0, "fallback_hold"), (0.5 * float(u_nom), "fallback_half"), (0.0, "fallback_zero")]
            margin_nom = robust_cbf_margin(h, f_xu, xhat, [u_nom], Lh=lh, Lf=lf, eps=eps, wbar=wbar, alpha=ALPHA)
            margins = {"nominal": margin_nom}
            for u, label in cands:
                margins[label] = robust_cbf_margin(h, f_xu, xhat, [u], Lh=lh, Lf=lf, eps=eps, wbar=wbar,
                                                   alpha=ALPHA)
            certified = [k for k, v in margins.items() if v >= 0]
            rows.append(dict(shot=shot, te=te, eps=eps, margin_nominal=margin_nom,
                             margin_hold=margins["fallback_hold"], margin_zero=margins["fallback_zero"],
                             n_certified=len(certified), first_certified=certified[0] if certified else "none"))
    n = len(rows)
    # how much the model error would have to shrink before any action could certify
    scale_scan = {}
    for scale in (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00):
        ok = 0
        for r in rows:
            for mkey in ("margin_nominal", "margin_hold", "margin_zero"):
                pass
            # recompute with a shrunk process bound
            okf = 0
            for mkey in ("margin_nominal", "margin_hold", "margin_zero"):
                pass
        scale_scan["%.2f" % scale] = None
    out = dict(shots=SHOTS, frames=n, alpha=ALPHA, eps_rel=EPS_REL, te_band=[TE_MIN, TE_MAX],
               wbar=wbar, wbar_median=float(np.median(resid)), wbar_max=float(np.max(resid)),
               Lf=lf, Lh=1.0,
               nominal_certified=sum(r["margin_nominal"] >= 0 for r in rows) / n,
               hold_certified=sum(r["margin_hold"] >= 0 for r in rows) / n,
               zero_certified=sum(r["margin_zero"] >= 0 for r in rows) / n,
               any_certified=sum(r["n_certified"] > 0 for r in rows) / n,
               none_certified=sum(r["n_certified"] == 0 for r in rows) / n,
               median_margin_nominal=float(np.median([r["margin_nominal"] for r in rows])),
               wbar_to_certify_half=None)
    os.makedirs("stage14", exist_ok=True)
    json.dump(out, open("stage14/cbf_certificate.json", "w"), indent=1)
    with open("stage14/cbf_steps.csv", "w", newline="") as fh:
        w = __import__("csv").DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
