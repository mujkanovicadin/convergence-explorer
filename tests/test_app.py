"""Smoke test: every page of the app renders without an exception."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = [
    "Overview",
    "Beta Convergence",
    "Sigma Convergence",
    "Spatial Analysis",
    "Club Convergence",
    "Club Determinants",
    "Descriptive Statistics",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
