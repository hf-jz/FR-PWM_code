"""World-model study, corrected: the plant must differ from the physics core, otherwise 'physical-only' is the
generator itself and the comparison is vacuous. Here the core keeps its default coefficients and the plant has
different diffusion, decay and heating gain plus a localized deposition the core cannot represent, so the three
model forms are distinguishable. The out-of-domain plant pushes those coefficients and the deposition geometry
further, which is where the fallback's accuracy is measured against the truth.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "library"))
from frpwm.neural.world import DualWorldModel, PhysicsStep  # noqa: E402
from frpwm.nn import MLP  # noqa: E402

N = 30
SEEDS = [0, 1, 2, 3, 4]
H = 20
U_RANGE = 0.4


def plant(diff, decay, gain, amp, center, width):
    FP = PhysicsStep(N, diff=diff, decay=decay, heat_gain=gain)
    dep = np.exp(-((np.linspace(0, 1, N) - center) / width) ** 2)

    def step(X, u):
        return FP(X, u) + amp * dep * u

    return step


TRAIN = dict(diff=0.031, decay=0.017, gain=255.0, amp=3.0, center=0.15, width=0.10)
OOD = dict(diff=0.045, decay=0.026, gain=320.0, amp=4.6, center=0.42, width=0.055)


def make_data(step, rng, n=400):
    X = 3000 * (1 - np.linspace(0, 1, N) ** 2) + 50
    out = []
    for _ in range(n):
        u = rng.uniform(-U_RANGE, U_RANGE)
        Xn = step(X, u)
        out.append((X.copy(), u, Xn.copy()))
        X = Xn
    return out


class LearnedOnly:
    def __init__(self, seed=0):
        self.R = MLP(N + 2, [96, 96], N, seed=seed)

    def train(self, traj, epochs=160):
        X = np.array([t[0] for t in traj])
        U = np.array([[t[1], 0.0] for t in traj])
        Y = np.array([t[2] for t in traj])
        F = np.concatenate([X, U], -1)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        self.ymu, self.ysd = Y.mean(0), Y.std(0) + 1e-9
        Fn, Yn = (F - self.mu) / self.sd, (Y - self.ymu) / self.ysd
        for _ in range(epochs):
            self.R.train_step(Fn, Yn)

    def step(self, X, u):
        f = (np.concatenate([X, [u, 0.0]]) - self.mu) / self.sd
        return self.R.forward(f)[0] * self.ysd + self.ymu



def calibrate_clip(world, traj, q=95.0):
    """Set the residual bound from the training residuals themselves, in sigma units."""
    import numpy as np
    sd = np.abs(world._y_sd) + 1e-30
    norms = []
    for X, u, _ in traj:
        f = (np.concatenate([X, [u, 0.0]]) - world._x_mu) / world._x_sd
        r = world.R.forward(f)[0] * world._y_sd + world._y_mu
        norms.append(float(np.sqrt(((r / sd) ** 2).sum())))
    b = float(np.percentile(norms, q))
    world._b_r = max(3.0, b)
    world.clip_residual = lambda r, ood=0.0, _w=world: _clip(_w, r, ood)
    return world._b_r


def _clip(world, r, ood=0.0):
    import numpy as np
    b_r = world._b_r * max(0.0, 1.0 - float(ood))
    r = np.asarray(r, float)
    sd = np.abs(world._y_sd) + 1e-30
    norm = float(np.sqrt(((r / sd) ** 2).sum()))
    if b_r <= 0.0:
        return np.zeros_like(r), norm > 0.0
    if norm > b_r:
        return r * (b_r / norm), True
    return r, False


def one_seed(seed):
    rng = np.random.default_rng(seed)
    truth = plant(**TRAIN)
    traj = make_data(truth, rng)

    world = DualWorldModel(N, seed=seed)
    world.train_residual(traj, epochs=140)
    b_r = calibrate_clip(world, traj)
    learned = LearnedOnly(seed=seed)
    learned.train(traj)

    X0 = 3000 * (1 - np.linspace(0, 1, N) ** 2) + 50
    us = [rng.uniform(-U_RANGE, U_RANGE) for _ in range(H)]

    def rollout(kind, plant_step, ood=0.0):
        Xp = Xt = X0.copy()
        res = {}
        for h, u in enumerate(us, 1):
            if kind == "physical":
                Xp = world.FP(Xp, u)
            elif kind == "hybrid":
                Xp = world.step(Xp, u, ood=ood)[1]
            elif kind == "hybrid_no_u":
                Xp = world.step(Xp, 0.0, ood=ood)[1]
            elif kind == "hybrid_no_state":
                xP = world.FP(Xp, u)
                f = (np.concatenate([np.full(N, world._x_mu[:N].mean()), [u, 0.0]]) - world._x_mu) / world._x_sd
                Xp = xP + world.R.forward(f)[0] * world._y_sd + world._y_mu
            elif kind == "hybrid_no_clip":
                xP = world.FP(Xp, u)
                r = world.R.forward((np.concatenate([Xp, [u, 0.0]]) - world._x_mu) / world._x_sd)[0] * world._y_sd + world._y_mu
                Xp = xP + r
            elif kind == "learned":
                Xp = learned.step(Xp, u)
            Xt = plant_step(Xt, u)
            if h in (1, 5, 20):
                res[h] = float(np.linalg.norm(Xp - Xt) / (np.linalg.norm(Xt) + 1e-30))
        return res

    out = {}
    for name in ("physical", "hybrid", "learned", "hybrid_no_u", "hybrid_no_state", "hybrid_no_clip"):
        out[name] = rollout(name, truth)
    ood_truth = plant(**OOD)
    for k in ("physical", "hybrid", "hybrid_no_clip", "learned"):
        out["ood_" + k] = rollout(k, ood_truth, ood=0.55)
    out["_b_r"] = float(getattr(world, "_b_r", 3.0))
    return out


if __name__ == "__main__":
    runs = [one_seed(s) for s in SEEDS]
    b_r = float(np.mean([r.pop("_b_r") for r in runs]))
    summary = {}
    for k in runs[0]:
        summary[k] = {h: float(np.mean([r[k][h] for r in runs])) for h in (1, 5, 20)}
        summary[k]["h20_sd"] = float(np.std([r[k][20] for r in runs]))
    outdir = os.path.join(ROOT, "artefacts", "A28_World_Ablation")
    os.makedirs(outdir, exist_ok=True)
    json.dump(dict(seeds=SEEDS, horizon=H, train=TRAIN, ood=OOD, ood_score=0.55,
                   clip_bound_sigma=b_r, summary=summary),
              open(os.path.join(outdir, "world_ablation.json"), "w"), indent=1)
    print("%-18s %8s %8s %8s" % ("variant", "h=1", "h=5", "h=20"))
    for k, v in summary.items():
        print("%-18s %7.2f%% %7.2f%% %7.2f%%" % (k, 100 * v[1], 100 * v[5], 100 * v[20]))
