"""Equation (7) and equation (12): the whitened Jacobian and the target-wise indicator.

Equation (7) whitens the observation Jacobian, equation (12) states identifiability of a *target*
rather than of a parameter:

    c_z = S_theta^T grad_theta q,      Gamma_q = ||P_struct c_z|| / ||c_z||

Two consequences the paper relies on, both checked here on the six-transition configuration:

  * the six observed transitions leave the fully stripped stage unobserved, so the operator is
    6 x 7 with structural rank six and a one-dimensional null space, spanned by e_C VII;
  * the total carbon population then has Gamma = 1/sqrt(7) = 0.378, while the observed-stage sum
    has Gamma = 0. A small reconstruction error therefore says nothing about whether the total
    was resolved.

The four observation sets of record A12 (3, 9, 24 and 72 measurements) are then re-read: the rank
stays at two in all four, which is the paper's sentence "rank is fixed by structure rather than by
the size of the observation set".
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402  (repository root helper)

SEVEN = 7


def whitened_jacobian(lines=6, noise=None, scale=None):
    """Equation (7) on the idealised line-by-line model: one row per observed stage."""
    j = np.zeros((lines, SEVEN))
    j[np.arange(lines), np.arange(lines)] = 1.0          # C I .. C VI respond to their own stage
    noise = np.ones(lines) if noise is None else noise     # L in equation (7)
    scale = np.ones(SEVEN) if scale is None else scale     # S_theta in equation (7)
    return np.diag(1.0 / noise) @ j @ np.diag(scale)


def gamma(j, weights):
    """Equation (12): fraction of the target gradient that the observation cannot resolve."""
    w, v = np.linalg.eigh(j.T @ j)
    r = int((w > 1e-10 * w.max()).sum())                  # structural rank of the observation
    null = v[:, : SEVEN - r]                              # right null space
    c = np.asarray(weights, dtype=float)
    return float(np.linalg.norm(null.T @ c) / np.linalg.norm(c)), r


def main():
    j = whitened_jacobian()
    g_total, rank = gamma(j, np.ones(SEVEN))              # total carbon population
    g_obs, _ = gamma(j, [1, 1, 1, 1, 1, 1, 0])            # observed-stage sum
    print("six-line operator: rank %d of %d, null dimension %d" % (rank, SEVEN, SEVEN - rank))
    print("Gamma(N_tot) = %.4f   (1/sqrt(7) = %.4f)   Gamma(N_obs) = %.4f"
          % (g_total, 1 / np.sqrt(7), g_obs))
    assert rank == 6
    assert abs(g_total - 1 / np.sqrt(7)) < 1e-12
    assert abs(g_obs) < 1e-15

    # whitening must not change the rank or the indicator
    j2 = whitened_jacobian(noise=np.linspace(0.5, 3.0, 6), scale=np.linspace(1.0, 2.0, SEVEN))
    g2, rank2 = gamma(j2, np.ones(SEVEN))
    assert rank2 == rank and abs(g2 - g_total) < 1e-12, (rank2, g2)
    print("after whitening with per-line noise: rank %d, Gamma(N_tot) = %.4f" % (rank2, g2))

    rec = json.load(open(paths.record("tests/results/ident4/ident4_report.json")))
    ranks = {k: v["rank"] for k, v in rec["combos"].items()}
    nobs = {k: v["n_obs"] for k, v in rec["combos"].items()}
    print("record A12, four observation sets:", ", ".join(
        "%s (%d obs) rank %d" % (k, nobs[k], ranks[k]) for k in ranks))
    assert set(ranks.values()) == {2}, ranks
    cond = {k: v["cond"] for k, v in rec["combos"].items()}
    print("conditioning: %s -> %.1f  (three measurements)   %s -> %.1f  (seventy-two)"
          % ("single-steady", cond["single-steady"], "multi-time", cond["multi-time"]))
    assert 1088 < cond["single-steady"] < 1089 and 16.4 < cond["multi-time"] < 16.6


if __name__ == "__main__":
    main()
