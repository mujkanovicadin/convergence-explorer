"""Convergence explorer: regional income in the post-Yugoslav space, 2000 to 2022.

Interactive companion to the master's thesis "Convergence for Whom? Club
Formation and Persistent Inequality in the Post-Yugoslav Space" (Adin
Mujkanovic, Nagoya University, 2027). Runs as a normal Streamlit app
(`streamlit run app.py`) and in the browser through stlite (index.html).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from convergence import (
    compute_beta_convergence,
    compute_sigma_convergence,
    relative_transition_paths,
)

st.set_page_config(page_title="Convergence explorer", layout="wide")

DATA = Path(__file__).parent / "data"
INK = "#181715"
MUTED = "#5c5b56"
GRID = "#e4e4de"
CLUB_COLORS = {"1": "#2060a8", "2": "#e8a33d", "3": "#c0392b", "4": "#7a7a72"}
COUNTRY_COLORS = {
    "Slovenia": "#2060a8",
    "Croatia": "#3a9d8f",
    "Bosnia and Herzegovina": "#e8a33d",
    "Serbia": "#c0392b",
    "Montenegro": "#6b4c9a",
    "North Macedonia": "#8a6d3b",
    "Kosovo": "#5c8a3a",
}
PLOT_LAYOUT = dict(
    plot_bgcolor="#ffffff",
    paper_bgcolor="#ffffff",
    font=dict(color=INK, size=13),
    margin=dict(l=8, r=8, t=36, b=8),
    xaxis=dict(gridcolor=GRID, zeroline=False),
    yaxis=dict(gridcolor=GRID, zeroline=False),
)


@st.cache_data
def load():
    panel = pd.read_csv(DATA / "panel.csv")
    panel["ln_gdp"] = np.log(panel["gdp_pc"])
    regions = pd.read_csv(DATA / "regions.csv")
    with open(DATA / "regions.geojson", encoding="utf-8") as f:
        geo = json.load(f)
    wide = panel.pivot(index="region_id", columns="year", values="ln_gdp")
    paths = relative_transition_paths(wide)
    return panel, regions, geo, paths


panel, regions, geo, paths = load()
years = sorted(panel["year"].unique())
y0, yT = int(years[0]), int(years[-1])
countries = sorted(panel["country"].unique())


def chart(fig, height=420, **layout):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def region_map(df, color, height=520, **kwargs):
    fig = px.choropleth(
        df, geojson=geo, locations="region_id", featureidkey="properties.NUTS_ID",
        color=color, hover_name="region_name", **kwargs,
    )
    fig.update_geos(fitbounds="locations", visible=False, bgcolor="#ffffff")
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=0.6)
    chart(fig, height=height, margin=dict(l=0, r=0, t=8, b=0))


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Convergence explorer")
    st.caption("71 regions in the seven post-Yugoslav countries, 2000 to 2022. "
               "GDP per person at 2015 purchasing power parity.")
    page = st.radio(
        "Page",
        ["Overview", "Convergence clubs", "Region profile", "Beta convergence", "Sigma convergence", "Data"],
        label_visibility="collapsed",
    )
    st.divider()
    sel_countries = st.multiselect("Countries", countries, default=countries)
    st.divider()
    st.caption("Thesis by Adin Mujkanovic, Graduate School of International Development, "
               "Nagoya University. Supervised by Carlos Mendez.")

if not sel_countries:
    st.warning("Pick at least one country in the sidebar.")
    st.stop()

pf = panel[panel["country"].isin(sel_countries)]
rf = regions[regions["country"].isin(sel_countries)]


# ── Overview ─────────────────────────────────────────────────────────────────
if page == "Overview":
    st.title("Regional income in the post-Yugoslav space")
    st.write("Three decades after Yugoslavia broke up, its seven successor states range from EU "
             "members to a post-conflict non-member. This app shows whether their regions' incomes "
             "are converging, using the data of the thesis.")

    last = pf[pf["year"] == yT]
    first = pf[pf["year"] == y0]
    sd0, sdT = first["ln_gdp"].std(), last["ln_gdp"].std()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Regions", f"{pf['region_id'].nunique()}")
    c2.metric(f"Mean GDP per person, {yT}", f"{last['gdp_pc'].mean():,.0f} PPP €")
    c3.metric(f"Richest to poorest, {yT}", f"{last['gdp_pc'].max() / last['gdp_pc'].min():.1f}×")
    c4.metric(f"Dispersion change, {y0} to {yT}", f"{100 * (sdT / sd0 - 1):+.0f}%",
              help="Change in the standard deviation of log GDP per person across regions.")

    st.subheader("GDP per person by region")
    map_year = st.slider("Year", y0, yT, yT)
    md = pf[pf["year"] == map_year]
    region_map(md, "gdp_pc", color_continuous_scale="Blues",
               labels={"gdp_pc": "PPP €"})

    st.subheader("Income by country over time")
    st.caption("Each line is the average of the country's regions.")
    by_c = pf.groupby(["country", "year"], as_index=False)["gdp_pc"].mean()
    fig = px.line(by_c, x="year", y="gdp_pc", color="country", color_discrete_map=COUNTRY_COLORS,
                  labels={"gdp_pc": "GDP per person (PPP €)", "year": "", "country": ""})
    chart(fig, height=400, legend=dict(orientation="h", y=-0.15))


# ── Convergence clubs ────────────────────────────────────────────────────────
elif page == "Convergence clubs":
    st.title("Convergence clubs")
    st.write("The Phillips and Sul (2007) log t test rejects convergence for the whole panel. Its "
             "clustering algorithm then finds groups of regions whose relative incomes move towards "
             "a common path. At purchasing power parity there are three clubs.")

    basis = st.radio(
        "Price basis of the clubs",
        ["Purchasing power parity (thesis baseline)", "Market exchange rates (robustness check)"],
        horizontal=True,
    )
    show_all = st.toggle("Show every region's path in the chart", value=False)
    club_col = "club" if basis.startswith("Purchasing") else "club_er"
    rr = rf.assign(club_label=rf[club_col].astype(str))
    counts = rr["club_label"].value_counts().sort_index()
    st.caption(" · ".join(f"Club {k}: {v} regions" for k, v in counts.items()))

    left, right = st.columns([1.1, 1])
    with left:
        region_map(rr.sort_values("club_label"), "club_label", height=480,
                   color_discrete_map=CLUB_COLORS, labels={"club_label": "Club"})
    with right:
        h = paths.loc[rr["region_id"]]
        h = h.assign(club=rr.set_index("region_id")["club_label"])
        fig = go.Figure()
        if show_all:
            names = regions.set_index("region_id")["region_name"]
            for rid, row in h.iterrows():
                fig.add_trace(go.Scatter(
                    x=years, y=row[years].values, mode="lines", showlegend=False,
                    line=dict(color=CLUB_COLORS[row["club"]], width=0.8), opacity=0.35,
                    hovertext=names[rid], hoverinfo="text",
                ))
        for club, grp in h.groupby("club"):
            fig.add_trace(go.Scatter(
                x=years, y=grp[years].mean().values, mode="lines", name=f"Club {club} ({len(grp)})",
                line=dict(color=CLUB_COLORS[club], width=3),
            ))
        fig.add_hline(y=1, line=dict(color=MUTED, width=1, dash="dot"))
        chart(fig, height=440, title="Relative transition paths",
              yaxis_title="Income relative to the panel average", legend=dict(orientation="h", y=-0.12))
        st.caption("HP-filtered log income (λ = 400) divided by the cross-section average each year. "
                   "Paths are computed on all 71 regions.")

    st.subheader("What separates the clubs")
    st.write("Averages for each club. In the thesis's ordered logits, the share of employment in "
             "knowledge-intensive services is the most consistent correlate of the line between "
             "the two larger clubs.")
    inc = panel.pivot(index="region_id", columns="year", values="gdp_pc")[[y0, yT]]
    prof = rr.set_index("region_id").join(inc)
    table = prof.groupby("club_label").agg(
        regions=("region_name", "count"),
        gdp_2000=(y0, "mean"),
        gdp_2022=(yT, "mean"),
        kis=("kis_share", "mean"),
        industry=("industry_share", "mean"),
        tertiary=("edu_share", "mean"),
        urban=("urban_centre", "mean"),
    ).round(1)
    table["urban"] = (100 * table["urban"]).round(0)
    table.index = [f"Club {i}" for i in table.index]
    table.columns = ["Regions", f"GDP per person {y0}", f"GDP per person {yT}",
                     "Knowledge-intensive services, % of jobs", "Industry, % of jobs",
                     "Tertiary education, %", "Regions with an urban centre, %"]
    st.dataframe(table, width="stretch")

    with st.expander("Regions in each club"):
        lst = prof.reset_index()[["region_name", "country", "club_label", y0, yT]]
        lst.columns = ["Region", "Country", "Club", f"GDP per person {y0}", f"GDP per person {yT}"]
        st.dataframe(lst.sort_values(["Club", f"GDP per person {yT}"], ascending=[True, False]),
                     width="stretch", hide_index=True)


# ── Region profile ───────────────────────────────────────────────────────────
elif page == "Region profile":
    st.title("Region profile")
    names = rf.sort_values("region_name")
    labels = (names["region_name"] + " (" + names["country"] + ")").tolist()
    choice = st.selectbox("Region", labels)
    rid = names.iloc[labels.index(choice)]["region_id"]
    info = regions.set_index("region_id").loc[rid]
    series = panel[panel["region_id"] == rid].set_index("year")["gdp_pc"]
    rank = panel[panel["year"] == yT].sort_values("gdp_pc", ascending=False)["region_id"].tolist().index(rid) + 1

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"GDP per person, {yT}", f"{series[yT]:,.0f} PPP €")
    c2.metric(f"Growth, {y0} to {yT}", f"{100 * ((series[yT] / series[y0]) ** (1 / (yT - y0)) - 1):.1f}% a year")
    c3.metric(f"Rank of 71, {yT}", f"{rank}")
    c4.metric("Club (PPP)", f"Club {info['club']}")

    left, right = st.columns(2)
    with left:
        ctry_mean = panel[panel["country"] == info["country"]].groupby("year")["gdp_pc"].mean()
        all_mean = panel.groupby("year")["gdp_pc"].mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=years, y=series.values, name=info["region_name"],
                                 line=dict(color=INK, width=3)))
        fig.add_trace(go.Scatter(x=years, y=ctry_mean.values, name=f"{info['country']} average",
                                 line=dict(color=COUNTRY_COLORS[info["country"]], width=2)))
        fig.add_trace(go.Scatter(x=years, y=all_mean.values, name="All 71 regions",
                                 line=dict(color=MUTED, width=2, dash="dot")))
        chart(fig, height=380, title="GDP per person (PPP €)", legend=dict(orientation="h", y=-0.15))
    with right:
        club = str(info["club"])
        members = regions[regions["club"] == info["club"]]["region_id"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=years, y=paths.loc[rid, years].values, name=info["region_name"],
                                 line=dict(color=INK, width=3)))
        fig.add_trace(go.Scatter(x=years, y=paths.loc[members, years].mean().values,
                                 name=f"Club {club} average", line=dict(color=CLUB_COLORS[club], width=2)))
        fig.add_hline(y=1, line=dict(color=MUTED, width=1, dash="dot"))
        chart(fig, height=380, title="Relative transition path", legend=dict(orientation="h", y=-0.15))

    st.caption(f"Knowledge-intensive services: {info['kis_share']:.1f}% of jobs · "
               f"Industry: {info['industry_share']:.1f}% · Tertiary education: {info['edu_share']:.1f}% · "
               f"Urban centre: {'yes' if info['urban_centre'] else 'no'} · "
               f"Club at market exchange rates: {info['club_er']}")


# ── Beta convergence ─────────────────────────────────────────────────────────
elif page == "Beta convergence":
    st.title("Beta convergence")
    st.write("Do poorer regions grow faster? A negative slope of average growth on initial income "
             "means the poorer regions are catching up.")
    yr = st.slider("Period", y0, yT, (y0, yT))
    if yr[1] - yr[0] < 1:
        st.warning("Pick a period of at least two years.")
        st.stop()
    T = yr[1] - yr[0]
    w = pf.pivot(index="region_id", columns="year", values="ln_gdp")
    cs = pd.DataFrame({"y0": w[yr[0]], "growth": (w[yr[1]] - w[yr[0]]) / T}).dropna()
    cs = cs.join(regions.set_index("region_id")[["region_name", "country"]])
    if len(cs) < 3:
        st.warning("Too few regions for a regression. Add countries in the sidebar.")
        st.stop()
    res = compute_beta_convergence(cs["y0"], cs["growth"], T)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("β", f"{res.slope:.4f}", help=f"Standard error {res.std_err:.4f}, p = {res.p_value:.3g}")
    c2.metric("R²", f"{res.r2:.2f}")
    c3.metric("Speed of convergence", "n/a" if np.isnan(res.lam) else f"{100 * res.lam:.1f}% a year")
    c4.metric("Half-life", "n/a" if np.isnan(res.half_life) else f"{res.half_life:.0f} years")

    fig = px.scatter(cs, x="y0", y="growth", color="country", color_discrete_map=COUNTRY_COLORS,
                     hover_name="region_name",
                     labels={"y0": f"Log GDP per person, {yr[0]}", "growth": "Average annual growth (log points)",
                             "country": ""})
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="#ffffff")))
    xs = np.linspace(cs["y0"].min(), cs["y0"].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=res.intercept + res.slope * xs, mode="lines", name="OLS fit",
                             line=dict(color=INK, width=2)))
    chart(fig, height=480, legend=dict(orientation="h", y=-0.15))
    st.caption("Absolute β convergence, OLS on the regions selected in the sidebar. The thesis finds "
               "that β convergence disappears once country fixed effects are added: the convergence is "
               "mainly between countries.")


# ── Sigma convergence ────────────────────────────────────────────────────────
elif page == "Sigma convergence":
    st.title("Sigma convergence")
    st.write("Is the spread of incomes across regions shrinking? Falling dispersion means sigma "
             "convergence.")
    sig = compute_sigma_convergence(pf, year_col="year", log_gdp_col="ln_gdp", level_gdp_col="gdp_pc")
    t = sig.table
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Std. dev. of log income, {y0}", f"{t['std'].iloc[0]:.3f}")
    c2.metric(f"Std. dev. of log income, {yT}", f"{t['std'].iloc[-1]:.3f}",
              f"{100 * (t['std'].iloc[-1] / t['std'].iloc[0] - 1):+.0f}%", delta_color="inverse")
    c3.metric(f"Gini, {yT}", f"{t['gini'].iloc[-1]:.3f}")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Scatter(x=t["year"], y=t["std"], mode="lines+markers",
                                   line=dict(color="#2060a8", width=3)))
        chart(fig, height=360, title="Standard deviation of log GDP per person")
    with right:
        fig = go.Figure(go.Scatter(x=t["year"], y=t["gini"], mode="lines+markers",
                                   line=dict(color="#e8a33d", width=3)))
        chart(fig, height=360, title="Gini index of GDP per person")
    st.caption("With all seven countries, dispersion widened until 2007, then fell, and stayed on a "
               "plateau from 2011 to 2019.")


# ── Data ─────────────────────────────────────────────────────────────────────
elif page == "Data":
    st.title("Data and sources")
    st.markdown(
        "- **Regions:** 71 NUTS3-level regions, or their equivalents, in Slovenia, Croatia, Bosnia and "
        "Herzegovina, Serbia, Montenegro, North Macedonia and Kosovo.\n"
        "- **Income:** real GDP per person at constant 2015 prices, converted at each economy's 2015 "
        "purchasing power parity. ARDECO for 67 regions; World Bank and IMF national accounts, on the "
        "same basis, for Kosovo and the three Bosnian units.\n"
        "- **Clubs:** Phillips and Sul (2007) log t test and clustering algorithm on HP-filtered log "
        "income (λ = 400).\n"
        "- **Structure:** employment shares on one definition for all seven economies; tertiary "
        "education share; urban centres from the Degree of Urbanisation on GHSL population grids."
    )
    st.download_button("Download the panel (CSV)", (DATA / "panel.csv").read_bytes(),
                       file_name="post_yugoslav_gdp_ppp_2000_2022.csv", mime="text/csv")
    st.download_button("Download the region table (CSV)", (DATA / "regions.csv").read_bytes(),
                       file_name="post_yugoslav_regions_clubs.csv", mime="text/csv")
    st.dataframe(pf[["region_name", "country", "year", "gdp_pc"]], width="stretch",
                 hide_index=True, height=420)
