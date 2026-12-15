"""Convergence clubs and the club-membership model, kept apart from Streamlit so the
logic can be tested directly (tests/test_club.py).

Club assignments come from the Phillips and Sul (2007, 2009) log t clustering on GDP per
capita at PPP, estimated in Stata (data/club_membership.csv). The clustering is not
re-run here. The membership model is the thesis's main model, a Firth penalised logit of
Club 1 against Club 2 (Chapter 5, Table "Main Model"); its estimates are copied from the
thesis so the app shows the published numbers rather than a second implementation.
"""
from dataclasses import dataclass

import pandas as pd

# ── Club labels & colours ─────────────────────────────────────────────────
# The club numbers order the clubs' average relative transition paths in 2022, not
# initial income, so the labels carry no income rank.
CLUB_LABELS = {1: "Club 1", 2: "Club 2", 3: "Club 3"}
DIVERGING_LABEL = "Not in a club"
CLUB_ORDER = list(CLUB_LABELS.values()) + [DIVERGING_LABEL]

# Three-class diverging blue-red scale (ColorBrewer RdBu), as in the original app.
CLUB_COLORS = {
    "Club 1": "#0571B0",
    "Club 2": "#F7F7F7",
    "Club 3": "#CA0020",
    DIVERGING_LABEL: "#808080",
}


def annotate_clubs(df: pd.DataFrame, membership: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Left-join Phillips-Sul club assignments onto a panel keyed by region id."""
    m = membership[["nuts_id", "f_club2000"]].rename(columns={"f_club2000": "club_num"})
    out = df.merge(m, left_on=id_col, right_on="nuts_id", how="left")
    out["club"] = out["club_num"].map(CLUB_LABELS).fillna(DIVERGING_LABEL)
    return out


def transition_paths(df: pd.DataFrame, year_col: str, gdp_col: str, club_col: str) -> pd.DataFrame:
    """Relative transition parameter h_it = y_it / (cross-sectional mean at t),
    averaged within each club for each year (Phillips & Sul 2007, eq. 2-4).
    The cross-sectional mean is always taken over the full region set passed
    in, so callers that want the published benchmark should not pre-filter
    by country.
    """
    work = df.copy()
    cs_mean = work.groupby(year_col)[gdp_col].transform("mean")
    work["h"] = work[gdp_col] / cs_mean
    return (
        work.groupby([year_col, club_col])["h"]
        .mean()
        .reset_index()
        .rename(columns={"h": "relative_transition"})
    )


# ── Main model: Firth logit of Club 1 against Club 2 (thesis Chapter 5) ───
@dataclass(frozen=True)
class Term:
    label: str
    short: str
    coef: float
    ci_low: float     # 95% profile penalised-likelihood interval
    ci_high: float
    p: float          # penalised likelihood-ratio test
    ame: float        # average marginal effect on P(Club 1)
    ame_se: float

    @property
    def stars(self) -> str:
        return "***" if self.p < 0.01 else "**" if self.p < 0.05 else "*" if self.p < 0.10 else ""


FIRTH_TERMS = [
    Term("GDP per capita at PPP (2000, log)", "Initial GDP pc (log)", -0.361, -2.788, 1.860, 0.757, -0.066, 0.213),
    Term("Industry employment share (2000)", "Industry share", 0.022, -0.052, 0.102, 0.557, 0.004, 0.007),
    Term("Knowledge-intensive services employment share (2000)", "KIS share", 0.434, -0.049, 1.125, 0.086, 0.079, 0.052),
    Term("Routine services employment share (2000)", "Routine services share", 0.047, -0.090, 0.203, 0.506, 0.009, 0.013),
    Term("Tertiary attainment (initial census, log)", "Tertiary attainment (log)", -0.212, -4.260, 2.189, 0.875, -0.039, 0.249),
    Term("Critical infrastructure spatial index (2021, log)", "Infrastructure index (log)", -0.705, -2.416, 0.900, 0.392, -0.128, 0.148),
]

FIRTH_SUMMARY = {
    "n": 68,
    "n_club1": 48,
    "n_club2": 20,
    "joint_chi2": 11.74,
    "joint_p": 0.068,
}

# The KIS coefficient across variants of the main model (thesis Chapter 5).
KIS_ROBUSTNESS = [
    ("Main model", 68, 0.434, -0.049, 1.125, 0.086),
    ("With UHII", 68, 0.436, -0.049, 1.112, 0.086),
    ("With the urban centre dummy", 68, 0.433, -0.054, 1.118, 0.090),
    ("Without Bosnia and Herzegovina, Montenegro and Kosovo", 63, 0.353, -0.126, 1.063, 0.174),
    ("Stable regions only", 60, 0.445, -0.027, 1.136, 0.069),
    ("Clubs identified with r = 0.3", 67, 0.552, 0.088, 1.203, 0.014),
    ("Club 2 against Clubs 1 and 3", 71, -0.503, -1.204, -0.001, 0.049),
]
