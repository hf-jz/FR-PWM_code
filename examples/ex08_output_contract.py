"""The four output classes of the contract, produced by the shipped decision function.

Section 4 defines the contract that every reconstructed quantity carries: supported, degraded,
withheld or invalid. The decision is code, not prose — library/frpwm/runtime/output_contract.py —
and this file drives it with a two-parameter synthetic operator so that each class is reached by
one line of input rather than by assertion. Run it to see why a small error is not the same as a
resolved target: the second case below has an *exact* operator and still withholds, because the
target points along a direction the observation does not see.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "library"))

from frpwm.runtime.output_contract import decide  # noqa: E402

A = np.array([[1.0, 0.0], [0.0, 1.0]])          # one observation per parameter
BLIND = np.array([[1.0, 0.0], [0.0, 0.0]])      # the second parameter is never observed
Y = np.array([1.0, 2.0])
SIGMA = np.array([0.1, 0.1])
TARGET_OK = np.array([1.0, 0.0])
TARGET_BLIND = np.array([0.0, 1.0])


def show(label, state):
    print("%-34s %-10s %-28s %s" % (label, state.cls, state.reason,
                                    "value %.4f" % state.value if state.value is not None else "-"))


def main():
    cases = [
        ("full rank, loose tolerance", decide(A, Y, SIGMA, TARGET_OK, tolerance=1.0)),
        ("full rank, tight tolerance", decide(A, Y, SIGMA, TARGET_OK, tolerance=1e-3)),
        ("target in the null space", decide(BLIND, Y, SIGMA, TARGET_BLIND)),
        ("stale state (50 ms)", decide(A, Y, SIGMA, TARGET_OK, age_ms=50.0)),
        ("model outside its region", decide(A, Y, SIGMA, TARGET_OK, model_valid=False)),
    ]
    for label, state in cases:
        show(label, state)

    classes = {state.cls for _, state in cases}
    assert classes == {"supported", "degraded", "withheld", "invalid"}, classes
    print("\nall four classes reached; the withheld case has an exact operator and an exact "
          "observation,\nwhich is the point: it is the target, not the data, that is unresolved")


if __name__ == "__main__":
    main()
