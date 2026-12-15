"""Club assignment and the published membership model."""
import pandas as pd

from club import CLUB_COLORS, FIRTH_SUMMARY, FIRTH_TERMS, annotate_clubs, transition_paths


def test_membership_matches_thesis_clubs():
    m = pd.read_csv("data/club_membership.csv")
    assert m["f_club2000"].value_counts().to_dict() == {1.0: 48, 2.0: 20, 3.0: 3}


def test_annotate_labels_every_region():
    panel = pd.read_csv("data/panel_full.csv")
    m = pd.read_csv("data/club_membership.csv")
    out = annotate_clubs(panel, m, id_col="region_id")
    assert set(out["club"]) == {"Club 1", "Club 2", "Club 3"}
    assert set(out["club"]) <= set(CLUB_COLORS)


def test_transition_paths_average_to_one_over_all_regions():
    df = pd.DataFrame({"year": [2000, 2000], "y": [1.0, 3.0], "club": ["Club 1", "Club 2"]})
    tp = transition_paths(df, "year", "y", "club").set_index("club")["relative_transition"]
    assert tp["Club 1"] == 0.5 and tp["Club 2"] == 1.5


def test_firth_model_matches_published_table():
    kis = next(t for t in FIRTH_TERMS if t.label.startswith("Knowledge-intensive"))
    assert (kis.coef, kis.p, kis.stars) == (0.434, 0.086, "*")
    assert sum(t.stars != "" for t in FIRTH_TERMS) == 1
    assert FIRTH_SUMMARY["n_club1"] + FIRTH_SUMMARY["n_club2"] == FIRTH_SUMMARY["n"]


def test_panel_reproduces_thesis_headlines():
    import numpy as np
    p = pd.read_csv("data/panel_full.csv")
    sd = p.groupby("year")["ln_gdp_pc"].std(ddof=0)
    assert abs(1 - sd[2022] / sd[2000] - 0.204) < 0.01
    w = p.pivot(index="region_id", columns="year", values="ln_gdp_pc")
    growth = (w[2022] - w[2000]) / 22
    beta = np.polyfit(w[2000], growth, 1)[0]
    speed = -np.log(1 + 22 * beta) / 22
    assert abs(np.log(2) / speed - 44.1) < 1.0
