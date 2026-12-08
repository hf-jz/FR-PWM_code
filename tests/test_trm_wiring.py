"""The refinement and the inversion must hand each other the same quantity.

The multi-line branch row-scales its observation matrix, and the third row of the scaled
right-hand side is not a brightness. Handing that number to the trust-region refinement, whose
forward function returns a raw C III 977 brightness, biases every ratio it computes: the archived
A5 gate rejected all 40 frames at ratios of 0.66--0.85 because of the wiring, not the physics.

Run with the ADAS release and the plasma_spec2conc package on the path:
    ADAS_FULL=... SPEC2CONC=... python3 -m pytest tests/test_trm_wiring.py
"""
import os
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not (os.environ.get("ADAS_FULL") and os.environ.get("SPEC2CONC")),
    reason="needs the ADAS release and the plasma_spec2conc package")


def _app():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "library"))
    from frpwm.runtime.pipeline import FrpwmMVP
    return FrpwmMVP()


def test_datum_is_the_unscaled_same_line_brightness():
    app = _app()
    fr = app.plant.frame()
    phys = app._physics_chain(fr)
    measured = phys["chord_I"]["mid3"]["C III 977"]
    # noise is injected inside the chain, so compare against the forward operator instead of the raw
    # synthesis: the datum must be reproducible by fwd_cIII977 at the estimated concentration
    assert abs(app._last_fwd(app.plant.c_frac) - measured) < 0.25 * measured


def test_multiline_starting_point_is_a_concentration():
    app = _app()
    fr = app.plant.frame()
    phys = app._physics_chain(fr)
    assert 0.5 * app.plant.c_frac < phys["c_est"] < 1.5 * app.plant.c_frac


def test_refinement_ratio_is_unbiased_after_the_fix():
    """c_trm/c_inv must sit inside the adoption gate when both use the same operator."""
    app = _app()
    fr = app.plant.frame()
    phys = app._physics_chain(fr)
    c_inv = phys["c_est"]
    c_trm = float(np.clip(app._last_fwd(c_inv) / max(app._last_Imeas, 1e-30) * c_inv, 1e-4, 0.2))
    assert 0.9 <= c_trm / c_inv <= 1.1, c_trm / c_inv
