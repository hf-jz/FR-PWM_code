"""Import the package under test and skip the suite where its external data is absent.

The tests are scripts as well as modules: run one directly with
`python3 tests/test_chain12.py` and it prints PASS/FAIL lines, or collect the whole
directory with pytest once the ADAS release and plasma_spec2conc are on the path.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "library"))


def _externals_missing():
    return not (os.environ.get("ADAS_FULL") and os.environ.get("SPEC2CONC"))


def pytest_ignore_collect(collection_path, config):
    """Every module under tests/ imports the physics chain, which needs the ADAS release and
    plasma_spec2conc at import time; without them collection cannot even start, so the directory
    is skipped as a whole and the reason is printed once."""
    if (collection_path.name.startswith("test_") and collection_path.name != "test_externals.py"
            and _externals_missing()):
        config.stash.setdefault("_tests_skipped", []).append(str(collection_path))
        return True
    return False


def pytest_collection_finish(session):
    skipped = session.config.stash.get("_tests_skipped", [])
    if skipped:
        print("\n%d test modules skipped: set ADAS_FULL and SPEC2CONC to run them" % len(skipped))
