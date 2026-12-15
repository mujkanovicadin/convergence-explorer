"""Pure convergence-econometrics calculations, kept independent of Streamlit.

Separated out of app.py so the formulas can be unit-tested directly
(see tests/test_convergence.py) instead of only being exercised by clicking
through the dashboard.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def convergence_speed(slope: float, periods: int) -> tuple[float, float]:
    """Speed of convergence (lambda) and half-life implied by a Barro-style
    cross-sectional regression of average annual growth on initial log income.

    Following Barro & Sala-i-Martin (Economic Growth, 2004, ch. 11), if
    growth_i = (ln y_iT - ln y_i0) / T is regressed on ln y_i0 with OLS slope b,
    then b = -(1 - e^(-lambda*T)) / T, so:

        lambda = -ln(1 + b*T) / T

    b alone (without multiplying by T inside the log and dividing by T outside)
    is only correct in the special case T = 1.
    """
    arg = 1 + slope * periods
    if arg <= 0:
        return np.nan, np.nan
    lam = -np.log(arg) / periods
    half_life = np.log(2) / lam if lam > 0 else np.nan
    return lam, half_life


@dataclass
class BetaConvergenceResult:
    n: int
    slope: float
    intercept: float
    r2: float
    p_value: float
    std_err: float
    periods: int
    lam: float
    half_life: float


def compute_beta_convergence(y0: pd.Series, growth: pd.Series, periods: int) -> BetaConvergenceResult:
    """Unconditional beta convergence: regress average annual growth on initial log income."""
    slope, intercept, r, p, se = stats.linregress(y0, growth)
    lam, half_life = convergence_speed(slope, periods)
    return BetaConvergenceResult(
        n=len(y0), slope=slope, intercept=intercept, r2=r ** 2,
        p_value=p, std_err=se, periods=periods, lam=lam, half_life=half_life,
    )


def gini(x) -> float:
    """Gini coefficient on levels (non-negative quantities, e.g. GDP per capita).

    Do not pass log-transformed values: the Gini coefficient's interpretation
    as a share of total resource only holds on levels, and computing it on
    logs compresses the scale, understating measured inequality.
    """
    arr = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(arr) == 0 or arr.mean() == 0:
        return np.nan
    return np.abs(np.subtract.outer(arr, arr)).sum() / (2 * len(arr) ** 2 * arr.mean())


@dataclass
class SigmaConvergenceResult:
    table: pd.DataFrame
    std_slope: float
    std_intercept: float
    std_p: float
    gini_slope: float
    gini_intercept: float
    gini_p: float


def compute_sigma_convergence(df: pd.DataFrame, year_col: str, log_gdp_col: str, level_gdp_col: str) -> SigmaConvergenceResult:
    """Sigma convergence: trend in cross-sectional dispersion (std of log GDP pc,
    Gini of GDP pc levels) over time.
    """
    table = df.groupby(year_col).agg(
        std=(log_gdp_col, "std"),
        gini=(level_gdp_col, gini),
    ).reset_index()
    slope_s, int_s, _, p_s, _ = stats.linregress(table[year_col], table["std"])
    slope_g, int_g, _, p_g, _ = stats.linregress(table[year_col], table["gini"])
    return SigmaConvergenceResult(
        table=table,
        std_slope=slope_s, std_intercept=int_s, std_p=p_s,
        gini_slope=slope_g, gini_intercept=int_g, gini_p=p_g,
    )
