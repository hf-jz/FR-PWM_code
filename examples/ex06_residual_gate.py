"""Equations (34) and (35): the out-of-domain gate that shrinks the learned residual to zero.

    B_R(o_t) = b_R max(0, 1 - o_t),      kappa_t = min(1, B_R(o_t) / ||R_phi||)

The gate is what makes the world model safe to fall back from: as the out-of-domain score rises the
admissible bound falls, and at o_t = 1 it reaches zero, so the prediction reverts to the transport
and atomic operators. The ablation record A28 carries the other half of the argument, which this
file also checks: without the gate the twenty-step error is 0.62 % inside the training
distribution but 17.8 % out of it, while the gated model is 3.4 % and 27.7 % at the same points —
the gate buys accuracy at the cost of a residual that no longer tracks the out-of-domain error,
and the paper reports both numbers rather than one.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402


def bound(b_r, o_t):
    """Equation (34)."""
    return b_r * max(0.0, 1.0 - o_t)


def gate(b_r, o_t, residual_norm):
    """Equation (35), with the degenerate branch at zero residual handled first."""
    if residual_norm == 0.0:
        return 1.0
    return min(1.0, bound(b_r, o_t) / residual_norm)


def main():
    b_r = 1.0
    print("o_t   B_R(o_t)   kappa")
    for o_t in (0.0, 0.25, 0.5, 0.75, 1.0, 1.2):
        print("%.2f  %8.3f   %.3f" % (o_t, bound(b_r, o_t), gate(b_r, o_t, 0.4)))
    assert gate(b_r, 1.0, 0.4) == 0.0, "the gate must close exactly at full out-of-domain score"
    assert gate(b_r, 1.3, 0.4) == 0.0
    assert gate(b_r, 0.0, 0.4) == 1.0, "in-distribution the gate must be inactive when the bound is loose"
    assert gate(b_r, 0.0, 0.0) == 1.0
    for a, b in ((0.0, 0.5), (0.5, 1.0)):
        assert gate(b_r, a, 0.4) >= gate(b_r, b, 0.4), "the gate must fall monotonically with the score"
    print("gate closes at o_t = 1, monotone in o_t, inactive at zero residual")

    rec = json.load(open(paths.record("A28_World_Ablation", "world_ablation.json")))
    sm = rec["summary"]
    print("clip bound at the training residual: %.4f sigma (text 11.4)" % rec["clip_bound_sigma"])
    assert abs(rec["clip_bound_sigma"] - 11.4012) < 1e-4

    def pct(block, step):
        return 100.0 * block[step]

    print("in distribution, 1/5/20 steps: gated %.2f/%.2f/%.2f %%, ungated %.2f/%.2f/%.2f %%"
          % (pct(sm["hybrid"], "1"), pct(sm["hybrid"], "5"), pct(sm["hybrid"], "20"),
             pct(sm["hybrid_no_clip"], "1"), pct(sm["hybrid_no_clip"], "5"), pct(sm["hybrid_no_clip"], "20")))
    print("out of distribution:            gated %.2f/%.2f/%.2f %%, ungated %.2f/%.2f/%.2f %%"
          % (pct(sm["ood_hybrid"], "1"), pct(sm["ood_hybrid"], "5"), pct(sm["ood_hybrid"], "20"),
             pct(sm["ood_hybrid_no_clip"], "1"), pct(sm["ood_hybrid_no_clip"], "5"),
             pct(sm["ood_hybrid_no_clip"], "20")))
    assert abs(pct(sm["hybrid"], "20") - 3.42) < 0.02
    assert abs(pct(sm["hybrid_no_clip"], "20") - 0.62) < 0.02
    assert abs(pct(sm["ood_hybrid_no_clip"], "20") - 17.76) < 0.05
    assert sm["hybrid_no_clip"]["20"] < sm["hybrid"]["20"], "ungated is better in distribution"
    assert sm["ood_hybrid_no_clip"]["20"] < sm["ood_hybrid"]["20"], "and better out of it"
    print("the ungated model is more accurate at both, which the text states: the gate trades accuracy\n"
          "for a residual that stays bounded, it does not improve the prediction")


if __name__ == "__main__":
    main()
