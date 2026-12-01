"""One runnable check for the six-line inversion.

Every bug that broke this path during development would have failed here in a second instead of three
minutes into a replay: an unscaled non-negative solve (500 per cent bias), summing the per-line estimates
(answers multiplied by six), and a coordinate mix-up that returned 1e14. Each of those produced a finite,
plausible-looking number, which is exactly why the check compares against the plant's own concentration
rather than against "it did not crash".

Run: ./.venv39/bin/python test_multiline.py   (exit 0 = pass)
"""
import os
import sys

import numpy as np

sys.path.insert(0, "$FRPWM_ROOT/frpwm")
from frpwm.data.mast_replay import MastReplayPlant   # noqa: E402
from frpwm.runtime.pipeline import FrpwmMVP          # noqa: E402

SHOT = "/tmp/mast28/28315.zarr"


def main():
    if not os.path.exists(SHOT):
        print("SKIP: no replay archive at %s" % SHOT)
        return 0
    plant = MastReplayPlant(SHOT)
    app = FrpwmMVP(plant=plant)
    app.train_neural(n=20, verbose=False)

    errs = []
    for _ in range(6):
        r = app.step()
        c = r.get("c_est")
        assert c is not None, "the chain reported no concentration"
        assert np.isfinite(c) and c > 0, "non-physical concentration %r" % (c,)
        errs.append(abs(c - plant.c_frac) / plant.c_frac)

    errs = np.array(errs)
    # the noise floor of six lines is a few per cent; anything above half the truth is a broken solve,
    # not a noisy one, and the three historical bugs all landed at 100 per cent or far beyond
    assert np.median(errs) < 0.5, "median concentration error %.1f%%" % (100 * np.median(errs))
    print("PASS: median %.1f%%, max %.1f%% over %d frames" % (100 * np.median(errs),
                                                              100 * errs.max(), len(errs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
