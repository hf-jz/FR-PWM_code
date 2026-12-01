"""Prove that the continuous state-domain certificate cannot be issued here.

The three-level scheme of Section 2.2 allows a continuous certificate only when
delta_max < g_min/2 over the box.  On the temperature axis the gap collapses at the ionisation fronts,
and this file records a proof of refusal rather than an empirical impression of one.

The argument needs no interval arithmetic on tabulated atomic data.  Take the reference operator at any
point r.  For any two states a and b in the box,

    max(||J(a) - J(r)||, ||J(b) - J(r)||) >= ||J(a) - J(b)|| / 2,

so the supremum over the box of the distance from the reference is at least half the distance between
any two states.  Evaluating two states therefore gives a lower bound on delta_max, and a lower bound
above g_min/2 is enough to refuse.  A tabulated atomic model cannot give an upper bound of this kind,
which is why the refusal is what gets proved and the coverage is not.

    python3 tools/certificate_refusal.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "library"))

from analysis.sdtif import plasma                      # noqa: E402
from analysis.sdtif.core import Problem, localize      # noqa: E402

OUT = os.path.join(ROOT, "artefacts", "A25_Certificate_Refusal")


def node(te, ne):
    """The conditional operator of case E, whitened: x = (log c, log T_e), six lines, six by two."""
    c_ref = plasma.C_FRAC * ne

    def hh(x):
        tt = np.exp(x[1])
        ff = plasma.fractions(tt, ne)
        ee = plasma.emissivity(tt, ne)
        return np.array([ee[k, q - 1] * ff[q] * np.exp(x[0]) for k, q in enumerate(range(1, 7))])

    x0 = np.array([np.log(c_ref), np.log(te)])
    d = 1e-3
    J = np.zeros((6, 2))
    for k in range(2):
        e1, e2 = x0.copy(), x0.copy()
        e1[k] += d
        e2[k] -= d
        J[:, k] = (hh(e1) - hh(e2)) / (2 * d)
    sig = np.asarray(plasma.ref_noise(te, ne)).ravel()
    p = Problem(J, np.diag(sig ** 2), np.array([1.0, 1.0]),
                targets=dict(c=(c_ref, np.array([c_ref, 0.0]))))
    r = localize(p, eps_req=plasma.EPS_REQ)
    return J / sig[:, None], r


def main():
    os.makedirs(OUT, exist_ok=True)
    # the two corners of the box that the state maps already show to be the extremes
    a, b = (10.0, 2e13), (400.0, 1e14)
    Ja, ra = node(*a)
    Jb, rb = node(*b)
    delta_lower = float(np.linalg.norm(Ja - Jb, 2) / 2.0)

    # the gap the certificate is compared against is the one already recorded in A22 for this axis,
    # measured on the refinement grid; re-deriving it here would duplicate a number the record owns
    a22 = json.load(open(os.path.join(ROOT, "artefacts", "A22_SD_TIF", "cases.json")))
    cert = a22["case_E_map"]["certificate_te"]
    g_min = float(cert["g_min"])

    refusal = delta_lower > g_min / 2.0
    rec = dict(
        reference_state=a, far_state=b,
        delta_lower_bound=delta_lower,
        g_min=g_min,
        g_min_over_2=g_min / 2.0,
        ratio=delta_lower / (g_min / 2.0),
        continuous_certificate="refused" if refusal else "possible",
        argument=("max over the box of the distance from any reference is at least half the distance "
                  "between two states; a lower bound above g_min/2 refuses the certificate without "
                  "needing an upper bound on the Jacobian, which tabulated atomic data cannot supply"),
        gap_source="A22 case_E_map certificate_te.g_min",
        raw_delta=float(np.linalg.norm(Ja - Jb, 2)))
    json.dump(rec, open(os.path.join(OUT, "refusal.json"), "w"), indent=1)

    print("delta lower bound %.3e  vs  g_min/2 %.3e  ratio %.3e"
          % (delta_lower, g_min / 2.0, delta_lower / (g_min / 2.0)))
    print("continuous certificate:", rec["continuous_certificate"])
    print("->", OUT)
    assert refusal, "the refusal did not follow from these numbers; do not claim it"
    return 0


if __name__ == "__main__":
    sys.exit(main())
