"""Convergence for Whom? Interactive explorer for the master's thesis.

The design of the original Hugging Face app, on the current thesis data: 71 regions in the seven
post-Yugoslav countries, 2000 to 2022, GDP per person at 2015 purchasing power parity, and the
Phillips and Sul convergence clubs. Runs with `streamlit run app.py` and in the browser through
stlite (index.html).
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

st.set_page_config(
    page_title="Convergence for Whom?",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA = Path(__file__).parent / "data"

# ── Palette ───────────────────────────────────────────────────────────────────
NAVY  = "#0F2942"
TEAL  = "#0D9488"
AMBER = "#D97706"
GRAY  = "#64748B"
WHITE = "#FFFFFF"

COUNTRY_COLORS = {
    "Slovenia":               "#0F2942",
    "Croatia":                "#0D9488",
    "Bosnia and Herzegovina": "#D97706",
    "Serbia":                 "#7C3AED",
    "Montenegro":             "#DC2626",
    "North Macedonia":        "#0369A1",
    "Kosovo":                 "#65A30D",
}
CLUB_COLORS = {"1": "#0F2942", "2": "#0D9488", "3": "#D97706", "4": "#64748B"}

st.markdown("""
<style>
  /* Sidebar */
  [data-testid="stSidebar"] { background: #0F2942 !important; }
  [data-testid="stSidebar"] * { color: #F1F5F9 !important; }
  [data-testid="stSidebar"] .stRadio label { font-size: .95rem; }
  [data-testid="stSidebar"] hr { border-color: #1E3A5F; }
  [data-testid="stSidebar"] [data-baseweb="tag"] { background: #0D9488 !important; }

  /* Main */
  .block-container { padding-top: 1.5rem; max-width: 1300px; }
  .main { background: #F8FAFC; }

  h1 { color: #0F2942; font-size: 1.8rem; font-weight: 700;
       border-bottom: 3px solid #0D9488; padding-bottom: .3rem; margin-bottom: .2rem; }
  h2 { color: #0F2942; font-size: 1.25rem; font-weight: 600; margin-top: 1.2rem; }
  h3 { color: #0F2942; font-size: 1rem; font-weight: 600; }

  /* Metric cards */
  .card {
    background: #fff; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 1rem 1.2rem; text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,.06);
  }
  .card .val { font-size: 1.8rem; font-weight: 700; color: #0D9488; line-height: 1.1; }
  .card .lbl { font-size: .75rem; color: #64748B; margin-top: .2rem; text-transform: uppercase; letter-spacing: .05em; }

  /* Section intro box */
  .intro {
    background: #F0FDFA; border-left: 4px solid #0D9488;
    padding: .7rem 1rem; border-radius: 0 8px 8px 0;
    font-size: .88rem; color: #0F2942; margin-bottom: 1rem;
  }

  /* Teal accent bar */
  .tbar { height: 3px; background: linear-gradient(90deg,#0D9488,#0F2942); border-radius: 2px; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "panel.csv")
    df["ln_gdp_pc"] = np.log(df["gdp_pc"])
    regions = pd.read_csv(DATA / "regions.csv")
    with open(DATA / "regions.geojson", encoding="utf-8") as f:
        geo = json.load(f)
    wide = df.pivot(index="region_id", columns="year", values="ln_gdp_pc")
    paths = relative_transition_paths(wide)
    return df, regions, geo, paths


df, regions, geo, paths = load_data()

YEAR_COL    = "year"
ID_COL      = "region_id"
GEO_ID      = "region_id"
GDP_COL     = "ln_gdp_pc"
GDP_RAW     = "gdp_pc"
NAME_COL    = "region_name"
COUNTRY_COL = "country"

years = sorted(df[YEAR_COL].unique())
N     = df[ID_COL].nunique()
y0, yT = int(years[0]), int(years[-1])
countries = sorted(df[COUNTRY_COL].unique())


def card_row(items, size=None):
    cols = st.columns(len(items))
    style = f' style="font-size:{size}"' if size else ""
    for col, (val, lbl) in zip(cols, items):
        col.markdown(
            f'<div class="card"><div class="val"{style}>{val}</div>'
            f'<div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )


def region_map(map_df, z, height, colorscale=None, colorbar_title="", hover=None, discrete=None):
    """Choropleth of the regions on a light basemap, as in the original app."""
    if discrete:
        fig = go.Figure()
        for label, color in discrete.items():
            sub = map_df[map_df[z] == label]
            if sub.empty:
                continue
            fig.add_trace(go.Choroplethmap(
                geojson=geo, locations=sub[GEO_ID], featureidkey="properties.NUTS_ID",
                z=[1] * len(sub), text=sub[NAME_COL], name=f"Club {label} ({len(sub)})",
                colorscale=[[0, color], [1, color]], showscale=False, showlegend=True,
                marker_opacity=0.85, marker_line_width=0.5, marker_line_color="white",
                hovertemplate="<b>%{text}</b><br>Club " + label + "<extra></extra>",
            ))
    else:
        fig = go.Figure(go.Choroplethmap(
            geojson=geo, locations=map_df[GEO_ID], featureidkey="properties.NUTS_ID",
            z=map_df[z], text=map_df[NAME_COL], colorscale=colorscale,
            colorbar=dict(title=colorbar_title, thickness=14, tickformat=",.0f"),
            marker_opacity=0.85, marker_line_width=0.5, marker_line_color="white",
            hovertemplate=hover,
        ))
    fig.update_layout(
        map_style="carto-positron", map_zoom=4.2, map_center={"lat": 44.0, "lon": 18.0},
        margin=dict(l=0, r=0, t=0, b=0), height=height, paper_bgcolor="#F8FAFC",
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(255,255,255,.9)", bordercolor="#E2E8F0", borderwidth=1),
    )
    st.plotly_chart(fig, width="stretch")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Explorer")
    st.markdown("**Convergence for Whom?**")
    st.markdown("Ex-Yugoslav Regions · 2000–2022")
    st.markdown("---")
    section = st.radio("Section", [
        "🏠  Overview",
        "🧩  Convergence Clubs",
        "📈  Beta Convergence",
        "📉  Sigma Convergence",
        "📋  Descriptive Statistics",
    ], label_visibility="collapsed")
    st.markdown("---")
    year_range = st.slider("Year range", y0, yT, (y0, yT))
    sel_countries = st.multiselect("Countries", countries, default=countries)
    st.markdown("---")
    st.markdown(
        "<small style='color:#94A3B8'>Adin Mujkanovic<br>"
        "Nagoya University GSID<br>"
        "Supervised by Prof. Carlos Mendez<br>2025–2027</small>",
        unsafe_allow_html=True,
    )

dff = df[
    (df[YEAR_COL] >= year_range[0]) &
    (df[YEAR_COL] <= year_range[1]) &
    (df[COUNTRY_COL].isin(sel_countries))
].copy()

section = section.split("  ")[-1].strip()

if dff.empty:
    st.warning("No data for the selected filters. Adjust the year range or countries in the sidebar.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if section == "Overview":
    st.markdown("# Convergence for Whom?")
    st.markdown("**Club Formation and Persistent Inequality in the Post-Yugoslav Space**")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)

    latest_year = dff[YEAR_COL].max()
    latest = dff[dff[YEAR_COL] == latest_year]
    mean_gdp = latest[GDP_RAW].mean()
    ratio = latest[GDP_RAW].max() / latest[GDP_RAW].min()

    card_row([
        (str(dff[ID_COL].nunique()), "Regions"),
        (str(dff[COUNTRY_COL].nunique()), "Countries"),
        (f"{year_range[0]}–{year_range[1]}", "Period"),
        (f"€{mean_gdp:,.0f}", f"Mean GDP pc, PPP ({int(latest_year)})"),
        (f"{ratio:.1f}×", "Richest / Poorest"),
    ])

    st.markdown("")
    left, right = st.columns([1, 1.8])

    with left:
        st.markdown("## Panel coverage")
        cov = dff.groupby(YEAR_COL)[ID_COL].count().reset_index()
        cov.columns = ["Year", "Regions"]
        fig = px.area(cov, x="Year", y="Regions", color_discrete_sequence=[TEAL])
        fig.update_traces(line_color=TEAL, fillcolor="rgba(13,148,136,.12)")
        fig.update_layout(
            height=220, margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor="#fff", paper_bgcolor="#fff",
            yaxis=dict(range=[0, 80], gridcolor="#F1F5F9", title=""),
            xaxis=dict(gridcolor="#F1F5F9", title=""),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown("## Regions per country")
        ctry = dff.groupby(COUNTRY_COL)[ID_COL].nunique().reset_index()
        ctry.columns = ["Country", "Regions"]
        ctry = ctry.sort_values("Regions", ascending=False)
        fig2 = px.bar(ctry, x="Regions", y="Country", orientation="h",
                      color="Country", color_discrete_map=COUNTRY_COLORS)
        fig2.update_layout(
            height=250, margin=dict(l=0, r=0, t=0, b=0),
            plot_bgcolor="#fff", paper_bgcolor="#fff",
            showlegend=False,
            xaxis=dict(gridcolor="#F1F5F9", title=""),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig2, width="stretch")

    with right:
        st.markdown("## GDP per capita map")
        map_year = st.slider("Map year", y0, yT, yT, key="map_year")
        map_df = df[(df[YEAR_COL] == map_year) & (df[COUNTRY_COL].isin(sel_countries))]
        region_map(
            map_df, GDP_RAW, height=480,
            colorscale=[[0.0, "#CCFBF1"], [0.35, "#0D9488"], [0.7, "#0F5942"], [1.0, "#0F2942"]],
            colorbar_title="GDP pc (PPP €)",
            hover="<b>%{text}</b><br>GDP pc: €%{z:,.0f} (PPP)<extra></extra>",
        )

    st.markdown("---")
    st.markdown("## GDP per capita distribution over time")
    st.markdown('<div class="intro">Box plots show the full cross-sectional distribution of GDP per capita across all 71 regions for each year, at 2015 purchasing power parity. Narrowing boxes signal σ-convergence.</div>', unsafe_allow_html=True)

    fig_box = px.box(
        dff, x=YEAR_COL, y=GDP_RAW,
        color=COUNTRY_COL,
        color_discrete_map=COUNTRY_COLORS,
        labels={GDP_RAW: "GDP per capita (PPP €)", YEAR_COL: "Year"},
        points=False,
    )
    fig_box.update_layout(
        height=380, plot_bgcolor="#fff", paper_bgcolor="#fff",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title=""),
        yaxis=dict(gridcolor="#F1F5F9", title="GDP per capita (PPP €)"),
        xaxis=dict(gridcolor="#F1F5F9", title="Year"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig_box, width="stretch")

# ─────────────────────────────────────────────────────────────────────────────
# CONVERGENCE CLUBS
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Convergence Clubs":
    st.markdown("# Convergence Clubs")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)
    st.markdown('<div class="intro">The Phillips and Sul (2007) log t test rejects convergence for the whole panel. Its clustering algorithm then finds groups of regions whose relative incomes move towards a common path. At purchasing power parity there are three clubs; at market exchange rates, four.</div>', unsafe_allow_html=True)

    basis = st.radio(
        "Price basis",
        ["Purchasing power parity (thesis baseline)", "Market exchange rates (robustness check)"],
        horizontal=True,
    )
    club_col = "club" if basis.startswith("Purchasing") else "club_er"
    rr = regions[regions[COUNTRY_COL].isin(sel_countries)].copy()
    rr["club_label"] = rr[club_col].astype(str)
    counts = rr["club_label"].value_counts().sort_index()

    card_row([(str(v), f"Club {k} regions") for k, v in counts.items()])
    st.caption(" · ".join(f"Club {k}: {v} regions" for k, v in counts.items()))

    st.markdown("")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("## Club map")
        region_map(rr, "club_label", height=460,
                   discrete={k: CLUB_COLORS[k] for k in counts.index})
    with right:
        st.markdown("## Relative transition paths")
        h = paths.loc[rr[ID_COL]]
        h = h.assign(club=rr.set_index(ID_COL)["club_label"])
        fig = go.Figure()
        for club, grp in h.groupby("club"):
            fig.add_trace(go.Scatter(
                x=years, y=grp[years].mean().values, mode="lines",
                name=f"Club {club} ({len(grp)})", line=dict(color=CLUB_COLORS[club], width=3),
            ))
        fig.add_hline(y=1, line=dict(color=GRAY, width=1, dash="dot"))
        fig.update_layout(
            height=420, plot_bgcolor="#fff", paper_bgcolor="#fff",
            xaxis=dict(title="Year", gridcolor="#F1F5F9", zeroline=False),
            yaxis=dict(title="Income relative to the panel average", gridcolor="#F1F5F9", zeroline=False),
            legend=dict(orientation="h", x=0, y=-0.2),
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("HP-filtered log income (λ = 400) divided by the cross-section average each year, "
                   "computed on all 71 regions.")

    st.markdown("---")
    st.markdown("## What separates the clubs")
    st.markdown('<div class="intro">Averages for each club. In the thesis\'s ordered logits, the share of employment in knowledge-intensive services is the most consistent correlate of the line between the two larger clubs.</div>', unsafe_allow_html=True)
    inc = df.pivot(index=ID_COL, columns=YEAR_COL, values=GDP_RAW)[[y0, yT]]
    prof = rr.set_index(ID_COL).join(inc)
    table = prof.groupby("club_label").agg(
        regions=(NAME_COL, "count"),
        gdp_first=(y0, "mean"),
        gdp_last=(yT, "mean"),
        kis=("kis_share", "mean"),
        industry=("industry_share", "mean"),
        tertiary=("edu_share", "mean"),
        urban=("urban_centre", "mean"),
    ).round(1)
    table["urban"] = (100 * table["urban"]).round(0)
    table.index = [f"Club {i}" for i in table.index]
    table.columns = ["Regions", f"GDP pc {y0} (PPP €)", f"GDP pc {yT} (PPP €)",
                     "Knowledge-intensive services, % of jobs", "Industry, % of jobs",
                     "Tertiary education, %", "Regions with an urban centre, %"]
    st.dataframe(table, width="stretch")

# ─────────────────────────────────────────────────────────────────────────────
# BETA CONVERGENCE
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Beta Convergence":
    st.markdown("# β-Convergence")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)
    st.markdown('<div class="intro">Do initially poorer regions grow faster? A negative slope (β &lt; 0) confirms unconditional β-convergence: the tendency for lagging regions to catch up to leaders.</div>', unsafe_allow_html=True)

    first = dff[dff[YEAR_COL] == dff[YEAR_COL].min()][[ID_COL, NAME_COL, COUNTRY_COL, GDP_COL]].rename(columns={GDP_COL: "y0"})
    last  = dff[dff[YEAR_COL] == dff[YEAR_COL].max()][[ID_COL, GDP_COL]].rename(columns={GDP_COL: "yT"})
    cs    = first.merge(last, on=ID_COL).dropna()
    periods = max(year_range[1] - year_range[0], 1)
    cs["growth"] = (cs["yT"] - cs["y0"]) / periods

    if len(cs) < 3:
        st.warning("Not enough regions with data in both the first and last selected year to run a regression.")
        st.stop()

    res = compute_beta_convergence(cs["y0"], cs["growth"], periods)
    slope, intercept, se, p = res.slope, res.intercept, res.std_err, res.p_value
    lam, half = res.lam, res.half_life

    card_row([
        (f"{slope:.4f}", "β coefficient"),
        (f"{se:.4f}", "Std. error"),
        (f"{res.r2:.3f}", "R²"),
        (f"{lam:.4f}" if not np.isnan(lam) else "—", "Speed λ"),
        (f"{half:.1f} yrs" if not np.isnan(half) else "—", "Half-life"),
    ])

    st.markdown("")
    xfit = np.linspace(cs["y0"].min(), cs["y0"].max(), 200)
    yfit = intercept + slope * xfit

    fig = go.Figure()
    for country in sorted(cs[COUNTRY_COL].unique()):
        sub = cs[cs[COUNTRY_COL] == country]
        fig.add_trace(go.Scatter(
            x=sub["y0"], y=sub["growth"], mode="markers",
            name=country,
            marker=dict(color=COUNTRY_COLORS.get(country, GRAY),
                        size=10, line=dict(width=1, color="white")),
            text=sub[NAME_COL],
            hovertemplate="<b>%{text}</b><br>Initial ln GDP pc: %{x:.3f}<br>Avg growth: %{y:.4f}<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=xfit, y=yfit, mode="lines",
        line=dict(color=NAVY, width=2.5),
        name=f"OLS  β = {slope:.4f}",
        hoverinfo="skip",
    ))
    fig.update_layout(
        height=480,
        plot_bgcolor="#fff", paper_bgcolor="#fff",
        xaxis=dict(title="Initial ln GDP per capita (PPP)", gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(title="Average annual growth", gridcolor="#F1F5F9", zeroline=False),
        legend=dict(x=1.01, y=1, bgcolor="rgba(255,255,255,.9)",
                    bordercolor="#E2E8F0", borderwidth=1),
        margin=dict(l=0, r=0, t=30, b=0),
        title=dict(
            text=f"Unconditional β-convergence  ·  N = {len(cs)}  ·  β = {slope:.4f}  ·  SE = {se:.4f}  ·  R² = {res.r2:.3f}  ·  p = {p:.2e}",
            font=dict(size=12, color=GRAY),
        ),
    )
    st.plotly_chart(fig, width="stretch")

    if slope < 0 and p < 0.05:
        st.success(f"β-convergence confirmed (β = {slope:.4f}, p = {p:.2e}). Implied half-life ≈ {half:.1f} years.")
    elif slope < 0:
        st.warning(f"Negative slope (β = {slope:.4f}) but not significant at 5% (p = {p:.3f}).")
    else:
        st.error("No β-convergence detected in the selected sample/period.")

# ─────────────────────────────────────────────────────────────────────────────
# SIGMA CONVERGENCE
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Sigma Convergence":
    st.markdown("# σ-Convergence")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)
    st.markdown('<div class="intro">Does cross-sectional dispersion in log GDP per capita shrink over time? A declining standard deviation and Gini index confirm σ-convergence.</div>', unsafe_allow_html=True)

    if dff[YEAR_COL].nunique() < 2:
        st.warning("Select at least two years to estimate a dispersion trend.")
        st.stop()

    sig = compute_sigma_convergence(dff, year_col=YEAR_COL, log_gdp_col=GDP_COL, level_gdp_col=GDP_RAW)
    sigma = sig.table
    slope_s, int_s, p_s = sig.std_slope, sig.std_intercept, sig.std_p
    slope_g, int_g, p_g = sig.gini_slope, sig.gini_intercept, sig.gini_p
    sample_y0, sample_yT = int(sigma[YEAR_COL].iloc[0]), int(sigma[YEAR_COL].iloc[-1])

    card_row([
        (f"{sigma['std'].iloc[0]:.4f}", f"Std dev ({sample_y0})"),
        (f"{sigma['std'].iloc[-1]:.4f}", f"Std dev ({sample_yT})"),
        (f"{slope_s:.4f}/yr", "Std trend"),
        (f"{p_s:.2e}", "p-value"),
    ], size="1.4rem")

    st.markdown("")
    xfit = np.array([sigma[YEAR_COL].min(), sigma[YEAR_COL].max()])
    left, right = st.columns(2)

    for col, y_col, label, color, sl, it in [
        (left,  "std",  "Standard deviation of ln GDP pc", TEAL,  slope_s, int_s),
        (right, "gini", "Gini index of GDP pc",             AMBER, slope_g, int_g),
    ]:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sigma[YEAR_COL], y=sigma[y_col],
            mode="lines+markers",
            line=dict(color=color, width=2.5),
            marker=dict(size=5, color=color),
            name=label,
            hovertemplate="Year: %{x}<br>" + label + ": %{y:.4f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=xfit, y=it + sl * xfit,
            mode="lines", line=dict(color=NAVY, dash="dash", width=1.5),
            name=f"Trend ({sl:+.4f}/yr)", hoverinfo="skip",
        ))
        fig.update_layout(
            height=320, plot_bgcolor="#fff", paper_bgcolor="#fff",
            xaxis=dict(title="Year", gridcolor="#F1F5F9", zeroline=False),
            yaxis=dict(title=label, gridcolor="#F1F5F9", zeroline=False),
            legend=dict(x=0, y=-0.28, orientation="h"),
            margin=dict(l=0, r=0, t=30, b=0),
            title=dict(text=label, font=dict(size=12, color=NAVY)),
        )
        col.plotly_chart(fig, width="stretch")

    if slope_s < 0 and p_s < 0.05:
        st.success(f"σ-convergence confirmed: std dev fell from {sigma['std'].iloc[0]:.4f} to {sigma['std'].iloc[-1]:.4f} ({slope_s:.4f}/yr, p = {p_s:.2e}).")
    else:
        st.warning("Dispersion trend not statistically significant at 5%.")

# ─────────────────────────────────────────────────────────────────────────────
# DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Descriptive Statistics":
    st.markdown("# Descriptive Statistics")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["By country", "By region"])

    with tab1:
        latest = dff[dff[YEAR_COL] == dff[YEAR_COL].max()]
        ctry_stats = (
            latest.groupby(COUNTRY_COL)[GDP_RAW]
            .agg(N="count", Mean="mean", Median="median", Min="min", Max="max", Std="std")
            .round(1).reset_index()
        )
        ctry_stats.columns = ["Country", "N", "Mean GDP pc", "Median", "Min", "Max", "Std dev"]
        st.dataframe(ctry_stats, width="stretch", hide_index=True)

        fig = px.bar(
            ctry_stats.sort_values("Mean GDP pc"),
            x="Mean GDP pc", y="Country", orientation="h",
            color="Country", color_discrete_map=COUNTRY_COLORS,
            text="Mean GDP pc",
        )
        fig.update_traces(texttemplate="€%{text:,.0f}", textposition="outside")
        fig.update_layout(
            height=320, showlegend=False,
            plot_bgcolor="#fff", paper_bgcolor="#fff",
            xaxis=dict(gridcolor="#F1F5F9", title="Mean GDP per capita (PPP €)"),
            yaxis=dict(title=""),
            margin=dict(l=0, r=100, t=10, b=0),
        )
        st.plotly_chart(fig, width="stretch")

    with tab2:
        latest2 = dff[dff[YEAR_COL] == dff[YEAR_COL].max()].sort_values(GDP_RAW, ascending=False)
        disp = latest2[[ID_COL, NAME_COL, COUNTRY_COL, GDP_RAW, GDP_COL]].merge(
            regions[[ID_COL, "club", "club_er"]], on=ID_COL, how="left"
        ).drop(columns=[ID_COL])
        disp.columns = ["Region", "Country", "GDP pc (PPP €)", "ln GDP pc", "Club (PPP)", "Club (exchange rates)"]
        disp["GDP pc (PPP €)"] = disp["GDP pc (PPP €)"].round(1)
        disp["ln GDP pc"] = disp["ln GDP pc"].round(3)
        st.dataframe(disp.reset_index(drop=True), width="stretch", height=520)
        st.download_button("Download the panel (CSV)", (DATA / "panel.csv").read_bytes(),
                           file_name="post_yugoslav_gdp_ppp_2000_2022.csv", mime="text/csv")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small style='color:#94A3B8'>Adin Mujkanovic · Graduate School of International Development, "
    "Nagoya University · Supervised by Prof. Carlos Mendez · 2025–2027 · "
    "<a href='https://github.com/mujkanovicadin/convergence-explorer' style='color:#0D9488'>GitHub</a></small>",
    unsafe_allow_html=True,
)
