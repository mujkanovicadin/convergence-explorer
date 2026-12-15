"""Smoke test: every page of the app renders without an exception."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["🏠  Overview", "🧩  Convergence Clubs", "📈  Beta Convergence", "📉  Sigma Convergence", "📋  Descriptive Statistics"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


def test_market_exchange_rate_clubs_render():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("🧩  Convergence Clubs").run()
    at.radio[0].set_value("Market exchange rates (robustness check)").run()
    assert not at.exception, at.exception
    assert "Club 4: 4 regions" in " ".join(c.value for c in at.caption)
