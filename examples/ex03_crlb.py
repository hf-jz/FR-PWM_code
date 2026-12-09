"""Equation (14): the Cramer-Rao bound of a target, summed over the resolved directions.

    sigma^2_{q_obs} = sum_{i=1}^{r_prac} (v_i^T c_z)^2 / lambda_i,     c_z = (I - P) c

The sum runs over the directions the practical-accuracy test keeps, not over the whole identifiable
subspace: a direction whose eigenvalue falls below the threshold contributes to c_z but not to the
bound, and the reported number is then a lower bound rather than a variance. This file checks the
identity against the inverse Fisher matrix on a well-conditioned case, checks that dropping a
direction makes the reported value smaller (which is what "lower bound" means), and then re-reads
the grid record quoted in the text (sigma_D = 1.4-1.6 %, sigma_V = 2.8-3.2 %).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402


def crlb(jac, c, r_prac=None):
    """Equation (14). jac is the whitened observation Jacobian; c the target gradient."""
    f = jac.T @ jac
    lam, v = np.linalg.eigh(f)
    order = np.argsort(lam)[::-1]
    lam, v = lam[order], v[:, order]
    rank = int((lam > 1e-10 * lam.max()).sum())
    r = rank if r_prac is None else min(r_prac, rank)
    c_proj = c - v[:, rank:] @ (v[:, rank:].T @ c)      # remove the structurally unresolved part
    var = float(sum((v[:, i] @ c_proj) ** 2 / lam[i] for i in range(r)))
    return var, r, float(np.linalg.norm(c - c_proj))


def main():
    rng = np.random.default_rng(1)
    jac = rng.normal(size=(40, 6))
    c = jac.T @ rng.normal(size=40)                     # a target inside the row space

    var, r, leak = crlb(jac, c)
    f = jac.T @ jac
    var_inv = float(c @ np.linalg.pinv(f) @ c)
    print("rank %d, residual null component %.1e" % (r, leak))
    print("eq.(14) sum = %.6e    c^T F^+ c = %.6e    ratio %.9f" % (var, var_inv, var / var_inv))
    assert leak < 1e-9
    assert abs(var / var_inv - 1.0) < 1e-9

    # a direction dropped by the practical-accuracy test can only shrink the reported variance
    var_less, r_less, _ = crlb(jac, c, r_prac=r - 1)
    assert var_less < var
    print("dropping one direction: %.6e < %.6e  (reported value becomes a lower bound)" % (var_less, var))

    # a rank-deficient operator: the bound is computed on the identifiable projection only,
    # and the size of the discarded component is reported rather than absorbed
    j7 = np.hstack([jac, np.zeros((40, 1))])            # column seven carries no observation
    c7 = np.r_[c, 5.0]                                  # ... but it enters the target
    var7, r7, leak7 = crlb(j7, c7)
    print("rank-deficient operator: rank %d, null component of the target %.2f, bound %.6e"
          % (r7, leak7, var7))
    assert r7 == 6 and abs(leak7 - 5.0) < 1e-9

    grid = json.load(open(paths.record("A12_Fisher_Observation_Sets", "grid_crlb.json")))["summary"]
    d, v_ = grid["sigma_D_rel_pct"], grid["sigma_V_rel_pct"]
    print("record A12 over the T_e x n_e grid: sigma_D %.2f-%.2f %%, sigma_V %.2f-%.2f %%"
          % (d["min"], d["max"], v_["min"], v_["max"]))
    print("text prints 1.4-1.6 % and 2.8-3.2 % at one decimal")
    assert round(d["min"], 1) == 1.4 and round(d["max"], 1) == 1.6
    assert round(v_["min"], 1) == 2.8 and round(v_["max"], 1) == 3.2
    assert grid["rank_min"] == 2


if __name__ == "__main__":
    main()
