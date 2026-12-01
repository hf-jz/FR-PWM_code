"""Target-level output contract, run rather than asserted.

Six scenarios on a six-by-seven operator with a one-dimensional null space, plus a noise sweep of six levels with
five hundred draws each. The point of the sweep is that a rise in noise must degrade the class, not widen a number
that is still reported as supported.

Writes stage44/target_contract.json and figure11_contract.png.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "library"))
from frpwm.runtime.output_contract import (DEGRADED, INVALID, SUPPORTED, WITHHELD, decide)  # noqa: E402

os.makedirs("stage44", exist_ok=True)
rng = np.random.default_rng(7)

# operator: two collinear columns, so the null direction is e1 - e2 and the ones vector is orthogonal to it
B = rng.normal(size=(6, 6)) + 3.0 * np.eye(6)
A = np.column_stack([B[:, 0], B[:, 0], B[:, 1:]])
truth = np.array([0.2, 1.0, 3.0, 5.0, 4.0, 2.0, 0.8])
y = A @ truth
ones = np.ones(7)

scen = []
def add(name, st, expect):
    scen.append(dict(scenario=name, cls=st.cls, reason=st.reason,
                     value=None if st.value is None else round(float(st.value), 4),
                     null_projection=None if st.null_projection is None else round(float(st.null_projection), 3),
                     expected=expect, ok=st.cls == expect))

add("six observations, total concentration", decide(A, y, 0.01, ones), SUPPORTED)
add("six observations, one charge state", decide(A, y, 0.01, np.eye(7)[0]), WITHHELD)
add("one observation removed", decide(A[:5], y[:5], 0.01, ones), WITHHELD)
add("noise sigma = 0.5", decide(A, y, 0.5, ones, tolerance=0.5), DEGRADED)
add("state age 25 ms above the 20 ms limit", decide(A, y, 0.01, ones, age_ms=25.0, max_age_ms=20.0), INVALID)
add("model outside its validity region", decide(A, y, 0.01, ones, model_valid=False), INVALID)

# system error: a five per cent gain error on one channel, once folded into the uncertainty and once ignored
gain = np.eye(6)[2]
y_bias = y * (1.0 + 0.05 * gain)
sig_cal = np.sqrt(0.01 ** 2 + (0.05 * np.abs(y)) ** 2)          # calibration error enters sigma
st_folded = decide(A, y_bias, sig_cal, ones, tolerance=0.5)
st_ignored = decide(A, y_bias, 0.01, ones, tolerance=0.5)
add("5 per cent gain error, folded into the interval", st_folded, DEGRADED)
add("5 per cent gain error, ignored by the model", st_ignored, SUPPORTED)

# a rank the observation count cannot deliver must be withheld, not raised
add("minimum rank above the observation count", decide(A, y, 0.01, ones, min_rank=8), WITHHELD)

levels = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
sweep = []
for s in levels:
    counts = {SUPPORTED: 0, DEGRADED: 0, WITHHELD: 0, INVALID: 0}
    for _ in range(500):
        yy = y + rng.normal(scale=s, size=y.size)
        counts[decide(A, yy, s, ones, tolerance=0.5).cls] += 1
    sweep.append(dict(sigma=s, **{k: v / 500.0 for k, v in counts.items()}))

bias_error = abs(st_ignored.value - truth.sum()) / truth.sum()

out = dict(operator=dict(shape=[6, 7], rank=int(np.linalg.matrix_rank(A)),
                         null_direction="e1 - e2", ones_orthogonal_to_null=True),
           scenarios=scen, noise_sweep=sweep, ignored_bias_relative_error=round(float(bias_error), 4),
           note=("the operator is synthetic: it exercises the contract, not the spectroscopy; a rise in noise "
                 "moves the total from supported to degraded and never back to a confident value"))
json.dump(out, open("stage44/target_contract.json", "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=240)
sig = [r["sigma"] for r in sweep]
for key, colour, label in ((SUPPORTED, "#2E7D32", "supported"), (DEGRADED, "#D9822B", "degraded"),
                           (WITHHELD, "#B85454", "withheld")):
    ax.plot(sig, [100 * r[key] for r in sweep], "o-", color=colour, lw=1.6, ms=5, label=label)
ax.set_xscale("log")
ax.set_xlabel("per-observation noise $\\sigma$ (a.u.)")
ax.set_ylabel("frames in the class (%)")
ax.set_ylim(-4, 104)
ax.grid(ls="--", lw=0.5, alpha=0.45)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="center left")
fig.tight_layout()
fig.savefig("figure11_contract.png", facecolor="white")
fig.savefig("figure11_contract.pdf", facecolor="white")

print("scenarios:", [(s["scenario"][:34], s["cls"]) for s in scen])
print("all as expected:", all(s["ok"] for s in scen))
print("noise sweep:", [(r["sigma"], round(r[SUPPORTED], 2), round(r[DEGRADED], 2)) for r in sweep])
