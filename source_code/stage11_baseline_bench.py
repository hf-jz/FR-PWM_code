"""Estimator benchmark on one shared forward operator.

The archived library supports only a one-parameter inversion, in which every regularised estimator collapses
to the same fit. This builds a small benchmark where the inverse problem is genuinely ill-posed: three
carbon lines observe seven charge states of a uniform chord, so the design matrix has rank 3 and the
regularisation choice matters. Four estimators see the same spectra and the same truth:

  ratio   the rule the pipeline actually uses (one line, reference forward)
  tikhonov  second-difference regularisation with a fixed lambda grid, non-negative
  nnls    non-negative least squares
  enkf    linearised analysis with a physically shaped prior and 30% prior spread
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import nnls
from scipy import stats

sys.path.insert(0, "$FRPWM_ROOT/frpwm")
from frpwm.physics.adas import LINES, ion_fractions   # noqa: E402
from frpwm.physics.spectrum import SpectrumSynth     # noqa: E402

LINES_USED = ["C III 977", "C III 1175", "C IV 1549"]
N_STATES = 7
N_CHORD = 60
DS_CM = 2.0
RNG = np.random.default_rng(20261109)
SYNTH = SpectrumSynth()


def abundance(te, ne):
    d = dict(ion_fractions("c", ne, te))
    return np.array([float(d.get(q, 0.0)) for q in range(N_STATES)])


def design(te, ne):
    """A[k, q]: intensity of line k per unit density of charge state q on the chord."""
    A = np.zeros((len(LINES_USED), N_STATES))
    f = abundance(te, ne)
    for k, name in enumerate(LINES_USED):
        el, q, wl = LINES[name]
        # per unit nz_q: N chord samples of length ds, each contributing ne*nz*PEC
        A[k, q] = N_CHORD * DS_CM * ne * SYNTH.pc.pec_value(el, q, wl, ne, te)
    return A, f


def ratio_estimate(y, A, f, ne, c_ref=0.02):
    """The pipeline's rule: scale a reference intensity computed with the same operator."""
    k = LINES_USED.index("C III 977")
    ref = A[k, 3] * f[3] * (c_ref * ne)
    return c_ref * y[k] / max(ref, 1e-30), None


def tikhonov(A, y, lam):
    """Ridge-regularised least squares on column-scaled unknowns.

    A has rank three in seven unknowns, so a smoothness-only penalty leaves the constant and linear modes
    unconstrained and the solve diverges; the ridge term is what makes the estimate well posed.
    """
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    As = A / scale
    AtA = As.T @ As
    M = AtA + lam * np.trace(AtA) / N_STATES * np.eye(N_STATES)
    x_s = np.linalg.solve(M, As.T @ y)
    return np.clip(x_s / scale, 0.0, None)


def enkf(A, y, prior, sigma_prior=3.0, sigma_obs=0.05):
    B = (sigma_prior ** 2) * np.outer(prior, prior) * 0.5 + np.diag((sigma_prior * prior) ** 2)
    R = np.diag((sigma_obs * np.abs(y)) ** 2 + 1e-30)
    K = B @ A.T @ np.linalg.inv(A @ B @ A.T + R)
    x = prior + K @ (y - A @ prior)
    return np.clip(x, 0.0, None)


SYNTH_NE = 5e13
LAMS = [1e-6, 1e-4, 1e-2]


def one_case(c_true, te, ne, noise, lam, tilt_sigma=0.5):
    A, f = design(te, ne)
    # The truth does not sit on the equilibrium abundance pattern: transport tilts the charge-state
    # distribution. Estimators that hard-code equilibrium abundances are therefore biased, which is what
    # makes the comparison informative rather than circular.
    tilt = np.exp(tilt_sigma * RNG.standard_normal(N_STATES))
    tilt /= np.sum(f * tilt)
    x_true = f * tilt * c_true * ne
    y0 = A @ x_true
    y = y0 * (1.0 + noise * RNG.standard_normal(len(y0))) if noise else y0

    # ratio rule
    k = LINES_USED.index("C III 977")
    ref = A[k, 3] * f[3] * (0.02 * ne)
    c_ratio = 0.02 * y[k] / max(ref, 1e-30)

    # regularised estimators on the same y
    x_tik = tikhonov(A, y, lam)
    x_nnls, _ = nnls(A, y)
    prior = f * 0.02 * ne   # equilibrium prior, as the pipeline assumes
    x_enkf = enkf(A, y, prior)

    out = {}
    for name, x in (("ratio", None), ("tikhonov", x_tik), ("nnls", x_nnls), ("enkf", x_enkf)):
        if name == "ratio":
            c_hat = c_ratio
        else:
            c_hat = float(np.sum(x) / ne)
        out[name] = abs(c_hat - c_true) / c_true
    return out


def main():
    """Error versus departure from equilibrium ionisation: the axis on which the estimators differ."""
    sigmas = [0.0, 0.2, 0.5, 1.0]
    per_sigma = {}
    for tilt_sigma in sigmas:
        rows = []
        for i in range(32):
            c_true = float(10 ** RNG.uniform(np.log10(2e-4), np.log10(5e-2)))
            te = float(10 ** RNG.uniform(np.log10(8.0), np.log10(60.0)))
            ne = float(10 ** RNG.uniform(np.log10(1e13), np.log10(1e14)))
            lam = LAMS[i % len(LAMS)]
            rows.append(one_case(c_true, te, ne, 0.05, lam, tilt_sigma))
        per_sigma[tilt_sigma] = rows
        med = {k: float(np.median([r[k] for r in rows])) for k in ("ratio", "tikhonov", "nnls", "enkf")}
        print("tilt %.1f  ratio %.3f  tikhonov %.3f  nnls %.3f  enkf %.3f"
              % (tilt_sigma, med["ratio"], med["tikhonov"], med["nnls"], med["enkf"]))

    # self-checks on the equilibrium case
    clean = per_sigma[0.0]
    assert np.median([r["ratio"] for r in clean]) < 0.15, "ratio should be near-exact at equilibrium"
    assert np.median([r["tikhonov"] for r in clean]) < 0.15, "regularised solve should be sane at equilibrium"

    out = {"cases_per_sigma": 32, "noise": 0.05, "lines": LINES_USED, "states": N_STATES,
           "tilt_sigmas": sigmas, "summary": {}}
    for tilt_sigma, rows in per_sigma.items():
        entry = {}
        for k in ("ratio", "tikhonov", "nnls", "enkf"):
            v = np.array([r[k] for r in rows])
            entry[k] = dict(median=float(np.median(v)), p75=float(np.percentile(v, 75)),
                            max=float(v.max()))
        if tilt_sigma > 0:
            a = np.array([r["ratio"] for r in rows])
            b = np.array([r["tikhonov"] for r in rows])
            diff = b - a
            boot = [np.median(RNG.choice(diff, diff.size)) for _ in range(10000)]
            entry["tikhonov_minus_ratio"] = dict(
                median=float(np.median(diff)),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                p_wilcoxon=float(stats.wilcoxon(diff).pvalue))
        out["summary"]["%.1f" % tilt_sigma] = entry
    os.makedirs("stage11", exist_ok=True)
    json.dump(out, open("stage11/baseline_report.json", "w"), indent=1)
    worst = out["summary"]["1.0"]["tikhonov_minus_ratio"]
    print("departure 1.0: tikhonov - ratio median %+.3f  CI [%+.3f, %+.3f]  p=%.1e"
          % (worst["median"], worst["ci95"][0], worst["ci95"][1], worst["p_wilcoxon"]))


if __name__ == "__main__":
    main()
