import numpy as np
import pandas as pd
import pytest

from convergence import compute_beta_convergence, compute_sigma_convergence, convergence_speed, gini


def test_convergence_speed_matches_hand_calculation():
    slope, periods = -0.015, 22
    lam, half_life = convergence_speed(slope, periods)

    expected_lam = -np.log(1 + slope * periods) / periods
    expected_half_life = np.log(2) / expected_lam

    assert lam == pytest.approx(expected_lam)
    assert half_life == pytest.approx(expected_half_life)
    # Sanity check against the known-wrong formula (no T term) to guard regression.
    wrong_lam = -np.log(1 + slope)
    assert abs(lam - wrong_lam) > 1e-3


def test_convergence_speed_t1_reduces_to_simple_formula():
    slope = -0.02
    lam, _ = convergence_speed(slope, periods=1)
    assert lam == pytest.approx(-np.log(1 + slope))


def test_convergence_speed_undefined_when_argument_nonpositive():
    lam, half_life = convergence_speed(slope=-0.5, periods=10)
    assert np.isnan(lam)
    assert np.isnan(half_life)


def test_gini_zero_for_equal_distribution():
    assert gini([5.0, 5.0, 5.0, 5.0]) == pytest.approx(0.0)


def test_gini_known_value():
    # Two-point distribution [0, 10]: Gini = 0.5 for this classic case.
    assert gini([0.0, 10.0]) == pytest.approx(0.5)


def test_gini_empty_or_zero_mean_returns_nan():
    assert np.isnan(gini([]))
    assert np.isnan(gini([0.0, 0.0]))


def test_compute_beta_convergence_recovers_known_slope():
    y0 = pd.Series([1.0, 2.0, 3.0, 4.0])
    growth = pd.Series([1.0, 0.5, 0.0, -0.5])  # perfectly linear, slope = -0.5
    res = compute_beta_convergence(y0, growth, periods=10)
    assert res.n == 4
    assert res.slope == pytest.approx(-0.5)
    assert res.r2 == pytest.approx(1.0)


def test_compute_sigma_convergence_shape_and_trend():
    df = pd.DataFrame({
        "year": [2000, 2000, 2001, 2001, 2002, 2002],
        "ln_gdp": [8.0, 9.0, 8.2, 8.8, 8.4, 8.6],
        "gdp": [3000, 8000, 3200, 7500, 3400, 7000],
    })
    res = compute_sigma_convergence(df, year_col="year", log_gdp_col="ln_gdp", level_gdp_col="gdp")
    assert list(res.table["year"]) == [2000, 2001, 2002]
    # Dispersion (std of ln gdp) shrinks over these three years -> negative trend.
    assert res.std_slope < 0
    assert res.gini_slope < 0


def test_hp_trend_keeps_a_straight_line():
    from convergence import hp_trend
    y = np.linspace(8.0, 9.0, 23)
    assert np.allclose(hp_trend(y, 400), y)


def test_relative_paths_average_to_one_each_year():
    from convergence import relative_transition_paths
    wide = pd.DataFrame(
        [[8.0, 8.1, 8.3, 8.4], [9.0, 9.1, 9.1, 9.2], [8.5, 8.6, 8.8, 8.9]],
        columns=[2000, 2001, 2002, 2003],
    )
    h = relative_transition_paths(wide)
    assert np.allclose(h.mean(axis=0), 1.0)


def test_thesis_data_reproduces_headline_numbers():
    """The app's data must give the thesis results: 48/20/3 clubs, a 20% fall in
    dispersion and a half-life of about 44 years."""
    from pathlib import Path
    data = Path(__file__).resolve().parent.parent / "data"
    panel = pd.read_csv(data / "panel.csv")
    regions = pd.read_csv(data / "regions.csv")
    assert regions["club"].value_counts().sort_index().tolist() == [48, 20, 3]
    panel["ln"] = np.log(panel["gdp_pc"])
    sd = panel.groupby("year")["ln"].std()
    assert 1 - sd.loc[2022] / sd.loc[2000] == pytest.approx(0.20, abs=0.01)
    wide = panel.pivot(index="region_id", columns="year", values="ln")
    res = compute_beta_convergence(wide[2000], (wide[2022] - wide[2000]) / 22, 22)
    assert res.half_life == pytest.approx(44, abs=0.5)
