"""Blind test with an independently written forward generator.

Independence axis 1: the generating side uses the ADAS 1993 PEC series (pec93#c) while the inversion uses
the 1996 series (pec96#c). Independence axis 2: the generator applies instrument and calibration
systematics the inversion does not know about (line-spread mismatch, wavelength shift with cross-talk,
background, absolute-response drift). Truth is never handed to the inversion.

Outputs stage14/blind_report.json and a printed table of bias / MAE / P95 per condition.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "p0")
sys.path.insert(0, "$FRPWM_ROOT/frpwm")
sys.path.insert(0, "$FRPWM_ROOT/2015年10月25日安装STRAHL软件备份完整资料和攻略/plasma_spec2conc")
import adas_pec                                            # noqa: E402
from frpwm_p0.inversion import solve_multiline             # noqa: E402
from frpwm.physics.adas import _adf15_dir, ion_fractions, LINES   # noqa: E402

ADAS_ROOT = "$FRPWM_ROOT/2015年10月25日安装STRAHL软件备份完整资料和攻略/adas_full/adf15"
LINES_USED = ("C III 977", "C III 1175", "C IV 1549", "C VI 182.2")
NEG_STATES = 7
RNG = np.random.default_rng(20261109)


def pec93_tables():
    """Generator-side PEC: ADF15 from the 1993 series, loaded independently of the inversion's cache."""
    tables = {}
    d = os.path.join(ADAS_ROOT, "pec93#c")
    for name in LINES_USED:
        el, q, wl = LINES[name]
        got = None
        for fn in sorted(os.listdir(d)):
            if "pju" not in fn:
                continue
            try:
                t = adas_pec.find_pec(os.path.join(d, fn), wl, tol=0.6)
            except Exception:                                # noqa: BLE001
                continue
            if t is not None:
                got = t
                break
        if got is not None:
            tables[name] = got
    return tables


_PC = None


def pec96_value(name, ne, te):
    global _PC
    if _PC is None:
        from frpwm.physics.adas import PecCache
        _PC = PecCache()
    el, q, wl = LINES[name]
    return float(_PC.pec_value(el, q, wl, ne, te))


def abundance(te, ne):
    d = dict(ion_fractions("c", ne, te))
    return np.array([float(d.get(q, 0.0)) for q in range(NEG_STATES)])


def generate(c_true, te, ne, tilt_sigma, gen_tables, systematics):
    """Forward model on the generating side only."""
    f = abundance(te, ne)
    tilt = np.exp(tilt_sigma * RNG.standard_normal(NEG_STATES))
    tilt /= np.sum(f * tilt)
    x_true = f * tilt * c_true * ne            # per-state density at the chord mid-plane
    y = np.zeros(len(LINES_USED))
    for k, name in enumerate(LINES_USED):
        el, q, wl = LINES[name]
        pec_gen = float(gen_tables[name](ne, te)) if name in gen_tables else pec96_value(name, ne, te)
        y[k] = pec_gen * ne * x_true[q]
    # instrument and calibration systematics, unknown to the inversion
    if systematics.get("lsf", False):          # line-spread mismatch: part of the flux leaves the window
        y = y * RNG.uniform(0.80, 0.95, size=y.shape)
    if systematics.get("shift", False):        # wavelength shift: neighbouring-line cross-talk
        M = np.eye(len(y)) + 0.05 * np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                                             dtype=float)
        y = M @ y
    if systematics.get("background", False):
        y = y + RNG.uniform(0.02, 0.08, size=y.shape) * y.max()
    if systematics.get("drift", False):        # absolute response drift
        y = y * np.exp(RNG.normal(0.0, 0.10, size=y.shape))
    return y, x_true, f


def invert(y, te, ne, f):
    """Inversion side: 1996 PEC, no knowledge of the generator's perturbations."""
    A = np.zeros((len(LINES_USED), NEG_STATES))
    for k, name in enumerate(LINES_USED):
        el, q, wl = LINES[name]
        A[k, q] = pec96_value(name, ne, te) * ne
    sigma = 0.05 * np.maximum(y, 1e-12)
    # The four lines observe at most four of the seven states, so the data Jacobian is rank deficient. An
    # unregularised solve leaves the null space unbounded (it produced 1e7-scale nonsense in the first run).
    # The prior is the equilibrium distribution at the reference concentration, and the solve is explicitly
    # labelled prior-dominated: the gate still reports the state vector as non-identifiable.
    # Two-stage: anchor the prior on the data-driven single-line estimate, so the prior is not a constant
    # that biases the answer by decades when the truth sits far from the reference concentration.
    k0 = LINES_USED.index("C III 977")
    f3 = f[3] if f[3] > 0 else 1e-30
    c_anchor = float(y[k0] / (A[k0, 3] * f3 * ne)) if A[k0, 3] > 0 else 0.02
    if not np.isfinite(c_anchor) or c_anchor <= 0:
        c_anchor = 0.02
    x_prior = f * c_anchor * ne
    out = solve_multiline(y, A, sigma, x_prior=x_prior, lambda_reg=1e-2,
                          min_rank=NEG_STATES, max_condition=1e8)
    c_total = float(np.sum(out.x) / ne)
    # single-line baseline on the same spectrum (near-equilibrium rule)
    k = LINES_USED.index("C III 977")
    f3 = f[3] if f[3] > 0 else 1e-30
    c_single = float(y[k] / (A[k, 3] * f3 * ne)) if A[k, 3] > 0 else float("nan")
    return c_total, c_single, out


def main():
    gen_tables = pec93_tables()
    print("generator PEC sources: %d of %d lines resolved in pec93" % (len(gen_tables), len(LINES_USED)))

    conditions = [
        ("quiet", 0.0, {}),
        ("quiet+systematics", 0.0, dict(lsf=True, shift=True, background=True, drift=True)),
        ("non-eq 0.5", 0.5, {}),
        ("non-eq 0.5+systematics", 0.5, dict(lsf=True, shift=True, background=True, drift=True)),
        ("non-eq 1.0", 1.0, {}),
        ("non-eq 1.0+systematics", 1.0, dict(lsf=True, shift=True, background=True, drift=True)),
    ]
    report = {"lines": list(LINES_USED), "generator": "pec93#c", "inversion": "pec96#c",
              "noise": 0.05, "cases": 40, "conditions": {}}

    for label, tilt, syst in conditions:
        err_m, err_s, ranks, rejects = [], [], [], 0
        for _ in range(40):
            c_true = float(10 ** RNG.uniform(np.log10(2e-4), np.log10(5e-2)))
            te = float(10 ** RNG.uniform(np.log10(8.0), np.log10(60.0)))
            ne = float(10 ** RNG.uniform(np.log10(1e13), np.log10(1e14)))
            y, x_true, f = generate(c_true, te, ne, tilt, gen_tables, syst)
            y = y * (1.0 + 0.05 * RNG.standard_normal(y.size))
            c_multi, c_single, out = invert(y, te, ne, f)
            err_m.append(abs(c_multi - c_true) / c_true)
            if np.isfinite(c_single):
                err_s.append(abs(c_single - c_true) / c_true)
            ranks.append(out.effective_rank)
            rejects += 0 if out.identifiable else 1
        report["conditions"][label] = dict(
            n=len(err_m),
            multi_median=float(np.median(err_m)), multi_p95=float(np.percentile(err_m, 95)),
            multi_bias=float(np.mean(np.array(err_m) - np.array(err_s))) if err_s else None,
            single_median=float(np.median(err_s)) if err_s else None,
            single_p95=float(np.percentile(err_s, 95)) if err_s else None,
            effective_rank=sorted(set(ranks)),
            gate_rejection_rate=rejects / len(err_m))
        r = report["conditions"][label]
        print("%-24s multi med %.3f p95 %.3f | single med %.3f p95 %.3f | rank %s | reject %.2f"
              % (label, r["multi_median"], r["multi_p95"],
                 r["single_median"] or float("nan"), r["single_p95"] or float("nan"),
                 r["effective_rank"], r["gate_rejection_rate"]))

    os.makedirs("stage14", exist_ok=True)
    json.dump(report, open("stage14/blind_report.json", "w"), indent=1)
    print("written stage14/blind_report.json")


if __name__ == "__main__":
    main()
