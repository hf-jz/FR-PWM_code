"""Is the total concentration observationally identifiable? 1^T in Row(H) <=> null-space projection of 1 is zero."""
import json
import sys

import numpy as np

sys.path.insert(0, "$FRPWM_ROOT/frpwm")
from frpwm.physics.adas import PecCache, LINES, ion_fractions   # noqa: E402

LINES_USED = ("C III 977", "C III 1175", "C IV 1549", "C VI 182.2")
PC = PecCache()


def build(te, ne):
    H = np.zeros((len(LINES_USED), 7))
    f = dict(ion_fractions("c", ne, te))
    for k, name in enumerate(LINES_USED):
        el, q, wl = LINES[name]
        H[k, q] = float(PC.pec_value(el, q, wl, ne, te)) * ne
    return H, np.array([float(f.get(q, 0.0)) for q in range(7)])


def main():
    out = []
    for te in (15.0, 30.0, 60.0, 200.0):
        for ne in (2e13, 5e13):
            H, f = build(te, ne)
            # weight by a 5% noise model scaled to the row magnitudes
            W = np.diag(1.0 / (0.05 * np.maximum(np.abs(H).sum(axis=1), 1e-30)))
            Hw = W @ H
            U, s, Vt = np.linalg.svd(Hw, full_matrices=True)
            rank = int(np.sum(s > s[0] * 1e-10)) if s.size and s[0] > 0 else 0
            N = Vt[rank:].T                       # null space basis (7 x (7-rank))
            one = np.ones(7)
            proj = N @ (N.T @ one)                # projection of 1 onto null(H)
            out.append(dict(te=te, ne=ne, rank=rank,
                            null_fraction=float(np.linalg.norm(proj) / np.linalg.norm(one)),
                            in_row_space=bool(np.linalg.norm(proj) < 1e-8),
                            cond=float(s[0] / s[rank - 1]) if rank else None))
            print("Te %6.1f eV  ne %.0e  rank %d  ||P_null 1||/||1|| = %.4f  identifiable=%s"
                  % (te, ne, rank, out[-1]["null_fraction"], out[-1]["in_row_space"]))
    json.dump(out, open("stage14/total_identifiability.json", "w"), indent=1)


if __name__ == "__main__":
    main()
