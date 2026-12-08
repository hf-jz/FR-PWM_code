"""Say out loud what the rest of the suite needs, so a bare `pytest tests` is not a silent no-op."""
import os

import pytest


def test_external_data_present():
    missing = [v for v in ("ADAS_FULL", "SPEC2CONC") if not os.environ.get(v)]
    if missing:
        pytest.skip("this suite needs %s; every other module here is skipped without it" % ", ".join(missing))
