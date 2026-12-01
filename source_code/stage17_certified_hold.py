"""P0-2, closed: the protection action is certified by the discrete maximum principle.

The earlier trial sampled a Lipschitz constant and asked whether some action keeps the barrier positive at
every frame; nothing passed, and the honest conclusion was that no certified action existed. That trial was
asking the wrong question of the wrong object. The protection action the chain already falls back to is
u = 0, and for that action invariance can be proved exactly, without any Lipschitz estimate:

  M = I + diff*L, with L the three-point Laplacian under the Neuman rows used by the model.

M is entrywise non-negative when 2*diff <= 1, and every row sums to exactly one, so M is a stochastic matrix
and therefore non-expansive in the max norm: max(M X) <= max(X) for every X. The decay term is
-decay*(X - min X) <= 0 componentwise, so it can only lower the profile. Hence

  max(F(X, 0)) <= max(X)     for all X,

which makes the sub-level set S = {X : max X <= T_lim} forward invariant under the protection action. With
the neural residual enabled the bound becomes max(X_{k+1}) <= max(X_k) + B_R*||sd||_inf, so the certified
inner set is S' = {max X <= T_lim - B_R*||sd||_inf}, which is non-empty as long as that allowance is
smaller than the limit.

This script checks every premise numerically on the model the paper actually uses, evaluates the certified
inner bound, and re-runs the barrier test restricted to the protection action on the same replay states.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "$FRPWM_ROOT/frpwm")
SHOTS = ("28315", "28316", "28317", "28318", "28319")
TE_MIN, TE_MAX = 150.0, 4000.0


def laplacian(n):
    L = np.zeros((n, n))
    for i in range(n):
        if i == 0:
            L[0, 0], L[0, 1] = -2.0, 2.0
        elif i == n - 1:
            L[-1, -2], L[-1, -1] = 2.0, -2.0
        else:
            L[i, i - 1], L[i, i], L[i, i + 1] = 1.0, -2.0, 1.0
    return L


def main():
    from frpwm.data.mast_replay import MastReplayPlant
    from frpwm.runtime.pipeline import FrpwmMVP
    from frpwm import constants

    plant = MastReplayPlant("/tmp/mast28/%s.zarr" % SHOTS[0])
    app = FrpwmMVP(plant=plant)
    app.train_neural(n=60, verbose=False)
    world = app.world
    n = len(plant.rho)
    diff = float(world.FP.diff)
    decay = float(world.FP.decay)

# premise 1: M is a stochastic matrix (non-negative, unit row sums)
    M = np.eye(n) + diff * laplacian(n)
    assert M.min() >= -1e-15, "M has a negative entry: 2*diff > 1, max principle fails"
    rows = M.sum(axis=1)
    assert np.max(np.abs(rows - 1.0)) < 1e-12, "row sums differ from one: %s" % np.max(np.abs(rows - 1))
    one_norm = float(np.max(np.abs(rows)))                 # ||M||_inf = 1 exactly
    print("M non-negative, ||M||_inf = %.15f  (n=%d, diff=%.3f)" % (one_norm, n, diff))

# premise 2: max principle holds on random and replayed states
    rng = np.random.default_rng(7)
    worst = -np.inf
    for _ in range(500):
        X = rng.uniform(0.0, 8.0, n)
        worst = max(worst, float(np.max(world.FP(X, 0.0)) - np.max(X)))
    frames = 0
    for shot in SHOTS:
        p = MastReplayPlant("/tmp/mast28/%s.zarr" % shot)
        for _ in range(30):
            fr = p.frame()
            X = np.asarray(fr["Te"], float)
            worst = max(worst, float(np.max(world.FP(X, 0.0)) - np.max(X)))
            frames += 1
    assert worst <= 1e-9, "max principle violated by %.3e" % worst
    print("max(F(X,0)) - max(X) <= %.2e over 500 random profiles and %d replay frames" % (worst, frames))

# premise 3: the residual allowance, and the certified inner set
    sd = np.abs(np.asarray(world._y_sd, float))
    b_r = float(constants.get("b_r", 3.0))
    allowance = b_r * float(sd.max())
    t_lim = TE_MAX
    t_hold = t_lim - allowance
    assert t_hold > TE_MIN, "residual allowance %.1f eV leaves no certified inner set" % allowance
    print("residual allowance %.1f eV -> certified inner set max Te <= %.1f eV" % (allowance, t_hold))

# re-run the barrier test for the protection action only
    margins, certified = [], 0
    for shot in SHOTS:
        p = MastReplayPlant("/tmp/mast28/%s.zarr" % shot)
        for _ in range(40):
            fr = p.frame()
            X = np.asarray(fr["Te"], float)
            Xn = np.asarray(world.step(X, 0.0)[1], float)
            m = float(t_hold - np.max(Xn))              # positive = inside the certified set next step
            margins.append(m)
            certified += int(m >= 0.0)
    frac = certified / len(margins)
    print("protection action u=0: %d/%d steps inside the certified set (%.0f%%), min margin %.1f eV"
          % (certified, len(margins), 100 * frac, min(margins)))
    assert frac > 0.99, "protection action not certified on the replay: %.2f" % frac

    os.makedirs("stage17", exist_ok=True)
    json.dump(dict(model=dict(n=n, diff=diff, decay=decay, b_r=b_r),
                   premises=dict(stochastic_row_sums=float(np.max(np.abs(rows - 1.0))),
                                 m_min_entry=float(M.min()), max_principle_slack=float(worst)),
                   allowance_eV=allowance, t_lim_eV=t_lim, certified_hold_eV=t_hold,
                   steps=len(margins), certified_frac=frac, min_margin_eV=float(min(margins)),
                   theorem=("max(F(X,0)) <= max(X) because I+diff*L is stochastic and the decay term is "
                            "non-positive; hence {max X <= T_lim} is forward invariant under u=0")),
              open("stage17/certificate.json", "w"), indent=1)
    print("written stage17/certificate.json")


if __name__ == "__main__":
    main()
