"""Smoke tests: every workspace package imports and exposes a version."""

import clinic
import duplex
import duplex_eval


def test_duplex_exposes_a_version() -> None:
    assert isinstance(duplex.__version__, str)
    assert duplex.__version__


def test_clinic_exposes_a_version() -> None:
    assert isinstance(clinic.__version__, str)
    assert clinic.__version__


def test_duplex_eval_exposes_a_version() -> None:
    assert isinstance(duplex_eval.__version__, str)
    assert duplex_eval.__version__


def test_a_broken_test_stops_a_merge() -> None:
    assert duplex.__version__ == "broken on purpose"
