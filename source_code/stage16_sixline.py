"""P0-1, done properly: one line per charge state makes the state vector identifiable.

The earlier gate work used four lines covering three states, so rank was 3 and the total was not
identifiable either. The local ADAS mirror carries transitions for every carbon charge state, so the
observation set is rebuilt with one line per state (q = 1..6). This script (i) checks the rank and the
null-space projection of the ones vector on a temperature grid, and (ii) benchmarks the resulting
six-line inversion against the single-line rule under equilibrium, non-equilibrium and instrument
systematics.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, "$FRPWM_ROOT/2015年10月25日安装STRAHL软件备份完整资料和攻略/plasma_spec2conc")
sys.path.insert(0, "$FRPWM_ROOT/frpwm")
import adas_pec                                        # noqa: E402
from frpwm.physics.adas import PecCache, ion_fractions  # noqa: E402

# one transition per charge state, taken from the local ADF15 inventory
LINES6 = {1: ("C I 834.4", 834.4), 2: ("C II 426.6", 426.6), 3: ("C III 288.4", 288.4),
          4: ("C IV 222.3", 222.3), 5: ("C V 33.4", 33.4), 6: ("C VI 182.2", 182.2)}
QS = sorted(LINES6)
PC = PecCache()
RNG = np.random.default_rng(20261109)


def hmatrix(te, ne):
    H = np.zeros((len(QS), len(QS)))
    for r, q in enumerate(QS):
        _, wl = LINES6[q]
        H[r, r] = float(PC.pec_value("c", q, wl, ne, te)) * ne
    return H


def identifiability(te, ne):
    H = hmatrix(te, ne)
    W = np.diag(1.0 / (0.05 * np.maximum(np.abs(H).sum(axis=1), 1e-30)))
    Hw = W @ H
    s = np.linalg.svd(Hw, compute_uv=False)
    rank = int(np.sum(s > s[0] * 1e-10)) if s.size and s[0] > 0 else 0
    U, s2, Vt = np.linalg.svd(Hw, full_matrices=True)
    N = Vt[rank:].T
    one = np.ones(len(QS))
    proj = N @ (N.T @ one) if N.size else np.zeros_like(one)
    return dict(rank=rank, cond=float(s[0] / s[-1]) if rank == len(QS) else None,
                null_fraction=float(np.linalg.norm(proj) / np.linalg.norm(one)))


def frac6(te, ne):
    f = dict(ion_fractions("c", ne, te))
    return np.array([float(f.get(q, 0.0)) for q in QS])


def case(c_true, te, ne, tilt_sigma, systematics):
    H = hmatrix(te, ne)
    f = frac6(te, ne)
    tilt = np.exp(tilt_sigma * RNG.standard_normal(len(QS)))
    tilt /= np.sum(f * tilt)
    x_true = f * tilt * c_true * ne
    y = H @ x_true
    if systematics:
        y = y * RNG.uniform(0.85, 0.98, size=y.shape)
        y = y * np.exp(RNG.normal(0.0, 0.05, size=y.shape))
        y = y + RNG.uniform(0.01, 0.04, size=y.shape) * y.max()
    y = y * (1.0 + 0.05 * RNG.standard_normal(y.size))
    sigma = 0.05 * np.maximum(y, 1e-30)
    Hw, yw = H / sigma[:, None], y / sigma
    x6, _ = nnls(Hw, yw)
    c6 = float(np.sum(x6) / ne)
    c1 = float(y[2] / (H[2, 2] / f[2] ** 0))            # placeholder, replaced below
    c1 = float(y[2] / (PC.pec_value("c", 3, 288.4, ne, te) * ne * f[2] * ne)) if f[2] > 0 else np.nan
    return abs(c6 - c_true) / c_true, abs(c1 - c_true) / c_true


def main():
    grid = []
    for te in (10.0, 20.0, 40.0, 80.0, 200.0, 600.0):
        for ne in (2e13, 5e13):
            d = identifiability(te, ne)
            grid.append(dict(te=te, ne=ne, **d))
            print("Te %6.1f  ne %.0e  rank %d  cond %s  ||P_null 1||/||1|| = %.2e"
                  % (te, ne, d["rank"], ("%.1f" % d["cond"]) if d["cond"] else "-", d["null_fraction"]))

    conds = [("equilibrium", 0.0, False), ("non-eq 0.5", 0.5, False),
             ("non-eq 1.0", 1.0, False), ("non-eq 1.0 + systematics", 1.0, True)]
    out = {}
    for label, tilt, syst in conds:
        e6, e1 = [], []
        for _ in range(60):
            c_true = float(10 ** RNG.uniform(np.log10(2e-4), np.log10(5e-2)))
            te = float(10 ** RNG.uniform(np.log10(20.0), np.log10(600.0)))
            ne = float(10 ** RNG.uniform(np.log10(2e13), np.log10(1e14)))
            a, b = case(c_true, te, ne, tilt, syst)
            e6.append(a)
            if np.isfinite(b):
                e1.append(b)
        out[label] = dict(six_line_median=float(np.median(e6)), six_line_p95=float(np.percentile(e6, 95)),
                          single_median=float(np.median(e1)), single_p95=float(np.percentile(e1, 95)))
        print("%-24s six-line med %6.1f%% p95 %6.1f%% | single med %6.1f%% p95 %6.1f%%"
              % (label, 100 * out[label]["six_line_median"], 100 * out[label]["six_line_p95"],
                 100 * out[label]["single_median"], 100 * out[label]["single_p95"]))

    os.makedirs("stage16", exist_ok=True)
    json.dump(dict(lines={q: LINES6[q] for q in QS}, grid=grid, conditions=out),
              open("stage16/sixline_report.json", "w"), indent=1)
    print("written stage16/sixline_report.json")


if __name__ == "__main__":
    main()
