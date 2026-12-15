import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go

from convergence import compute_beta_convergence, compute_sigma_convergence
from club import (
    annotate_clubs, transition_paths, CLUB_COLORS, CLUB_ORDER,
    FIRTH_TERMS, FIRTH_SUMMARY, KIS_ROBUSTNESS,
)
from esda import (
    polygon_centroids, knn_weights, moran_scatter, lisa_clusters,
    LISA_COLORS, LISA_ORDER,
)

st.set_page_config(
    page_title="Convergence for Whom?",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Palette (dark theme) ──────────────────────────────────────────────────────
BG          = "#000000"   # page background
PANEL       = "#0A0A0A"   # card / elevated-surface background
BORDER      = "#2A2A2A"   # thin card borders
GRID        = "#1F1F1F"   # chart gridlines
TEXT        = "#F2F2F2"   # primary text
MUTED       = "#9A9A9A"   # secondary/axis/label text
NAVY        = "#F2F2F2"   # bright neutral for trend lines / strong emphasis (was navy-on-white, now white-on-black)
TEAL        = "#2DD4BF"
AMBER       = "#FBBF24"
GRAY        = "#8A8A8A"
WHITE       = "#FFFFFF"
FONT_FAMILY = "'JetBrains Mono', 'IBM Plex Mono', monospace"

COUNTRY_COLORS = {
    "Slovenia":            "#94A3B8",
    "Croatia":             "#2DD4BF",
    "Bosnia & Herzegovina":"#FBBF24",
    "Serbia":              "#A78BFA",
    "Montenegro":          "#F87171",
    "North Macedonia":     "#38BDF8",
    "Kosovo":              "#A3E635",
}

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700;800&display=swap');

  html, body, [data-testid="stAppViewContainer"] * , [data-testid="stSidebar"] * {
    font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace !important;
  }
  /* Material icon glyphs (sidebar collapse arrow, expander chevrons, etc.) must
     keep their icon font — the wildcard override above would otherwise render
     them as their literal icon-name text (e.g. "keyboard_double_arrow_left"). */
  [data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded' !important;
  }

  /* Page */
  [data-testid="stAppViewContainer"] { background: #000000; }
  [data-testid="stHeader"] { background: rgba(0,0,0,0); }
  .main { background: #000000; }

  /* Sidebar */
  [data-testid="stSidebar"] { background: #000000 !important; border-right: 1px solid #1A1A1A; }
  [data-testid="stSidebar"] * { color: #F2F2F2 !important; }
  [data-testid="stSidebar"] .stRadio label { font-size: .95rem; }
  [data-testid="stSidebar"] hr { border-color: #1A1A1A; }
  [data-testid="stSidebar"] .stButton button {
    background: #0F0F0F; color: #F2F2F2 !important; border: 1px solid #2A2A2A;
    width: 100%; font-size: .8rem;
  }
  [data-testid="stSidebar"] .stButton button:hover { border-color: #2DD4BF; color: #2DD4BF !important; }

  .block-container { padding-top: 1.5rem; max-width: 1300px; }

  h1 { color: #F2F2F2; font-size: 1.8rem; font-weight: 700;
       border-bottom: 3px solid #2DD4BF; padding-bottom: .3rem; margin-bottom: .2rem; }
  h2 { color: #F2F2F2; font-size: 1.25rem; font-weight: 600; margin-top: 1.2rem; }
  h3 { color: #F2F2F2; font-size: 1rem; font-weight: 600; }
  p, span, label, div { color: #F2F2F2; }

  /* Metric cards */
  .card {
    background: #0A0A0A; border: 1px solid #2A2A2A; border-radius: 10px;
    padding: 1rem 1.2rem; text-align: center;
  }
  .card .val { font-size: 1.8rem; font-weight: 700; color: #2DD4BF; line-height: 1.1; }
  .card .lbl { font-size: .75rem; color: #9A9A9A; margin-top: .2rem; text-transform: uppercase; letter-spacing: .05em; }

  /* Section intro box */
  .intro {
    background: #071916; border-left: 4px solid #2DD4BF;
    padding: .7rem 1rem; border-radius: 0 8px 8px 0;
    font-size: .88rem; color: #E5E5E5; margin-bottom: 1rem;
  }

  /* Teal accent bar */
  .tbar { height: 3px; background: linear-gradient(90deg,#2DD4BF,#1A1A1A); border-radius: 2px; margin-bottom: 1rem; }

  /* Stat highlight */
  .stat-row { display: flex; gap: 1rem; margin: .8rem 0; }
  .stat-item { flex: 1; background: #0A0A0A; border: 1px solid #2A2A2A;
               border-radius: 8px; padding: .7rem; text-align: center; }
  .stat-item .n { font-size: 1.4rem; font-weight: 700; color: #F2F2F2; }
  .stat-item .l { font-size: .72rem; color: #9A9A9A; text-transform: uppercase; }

  /* Legend chips */
  .chip-row { display: flex; flex-wrap: wrap; gap: .5rem; margin: .5rem 0 1rem; }
  .chip { display: inline-flex; align-items: center; gap: .35rem; font-size: .78rem;
          color: #F2F2F2; background: #0A0A0A; border: 1px solid #2A2A2A;
          border-radius: 999px; padding: .2rem .7rem; }
  .chip .dot { width: .6rem; height: .6rem; border-radius: 50%; display: inline-block; }

  /* Finding cards on Overview */
  .finding-card { background: #0A0A0A; border: 1px solid #2A2A2A; border-radius: 10px;
                  padding: .9rem 1rem; height: 100%; }
  .finding-card .tag { font-size: .68rem; text-transform: uppercase; letter-spacing: .06em;
                        color: #2DD4BF; font-weight: 700; }
  .finding-card p { font-size: .84rem; color: #B8B8B8; margin: .3rem 0 0; }

  /* Section rhythm — generous, consistent spacing between major blocks
     (48px) and between a heading and its content (~20px), Stripe/Linear-style. */
  .section-heading { margin-top: 48px; margin-bottom: 20px; }
  .section-heading.tight-top { margin-top: 24px; }
  .section-heading h2 { margin: 0 0 4px 0; }
  .section-heading .section-subtitle { margin: 0; font-size: .85rem; color: #9A9A9A; font-weight: 400; }

  /* Premium map card — the map is the visual centerpiece, so it gets the
     only elevated surface on the page (rounded corners, soft glow, thin
     border) while every other chart stays flat so nothing competes with it. */
  div[data-testid="stVerticalBlock"]:has(.map-card-anchor) {
    border-radius: 20px;
    border: 1px solid #2A2A2A;
    box-shadow: 0 0 50px rgba(45,212,191,.06), 0 8px 24px rgba(0,0,0,.6);
    overflow: hidden;
    background: #0A0A0A;
    padding: 1.5rem 1.5rem .75rem;
  }
</style>
""", unsafe_allow_html=True)

def section_heading(title: str, subtitle: str = None, tight_top: bool = False):
    """Consistent heading + generous spacing above a visualization section."""
    cls = "section-heading tight-top" if tight_top else "section-heading"
    sub_html = f'<p class="section-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(f'<div class="{cls}"><h2>{title}</h2>{sub_html}</div>', unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df  = pd.read_csv("data/panel_full.csv")
    with open("data/regions.geojson", encoding="utf-8") as f:
        geo = json.load(f)
    membership = pd.read_csv("data/club_membership.csv")
    return df, geo, membership

df_raw, geo, membership = load_data()

YEAR_COL    = "year"
ID_COL      = "region_num"
GEO_ID      = "region_id"
GDP_COL     = "ln_gdp_pc"
GDP_RAW     = "gdp_per_capita"
NAME_COL    = "region_name"
COUNTRY_COL = "country"
CLUB_COL    = "club"

df = annotate_clubs(df_raw, membership, id_col=GEO_ID)

years = sorted(df[YEAR_COL].unique())
N     = df[ID_COL].nunique()
y0, yT = years[0], years[-1]
countries = sorted(df[COUNTRY_COL].unique())


SECTIONS = [
    "Overview",
    "Beta Convergence",
    "Sigma Convergence",
    "Spatial Analysis",
    "Club Convergence",
    "Club Determinants",
    "Descriptive Statistics",
]

if "section" not in st.session_state:
    st.session_state.section = SECTIONS[0]

def goto(label):
    # The radio widget below owns the "section" key once instantiated, so a
    # direct reassignment after that point raises StreamlitAPIException.
    # Stashing the target and applying it before the widget is (re)created
    # on the next run sidesteps that restriction.
    st.session_state["_goto_target"] = label
    st.rerun()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Explorer")
    st.markdown("**Convergence for Whom?**")
    st.markdown("Ex-Yugoslav Regions · 2000–2022")
    st.markdown("---")
    if "_goto_target" in st.session_state:
        st.session_state.section = st.session_state.pop("_goto_target")
    section = st.radio("", SECTIONS, key="section", label_visibility="collapsed")
    st.markdown("---")
    year_range = st.slider("Year range", int(y0), int(yT), (int(y0), int(yT)),
                            help="Filters Overview, Beta, Sigma, Club Convergence and Descriptive Statistics. Spatial Analysis uses all 71 regions and Club Determinants shows the published model.")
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

    # Stat cards — computed on the sidebar-filtered sample (dff) so they stay
    # consistent with the box plot and every other section, instead of always
    # reporting totals for the full unfiltered dataset.
    latest_year = dff[YEAR_COL].max()
    latest = dff[dff[YEAR_COL] == latest_year]
    n_regions = dff[ID_COL].nunique()
    n_countries = dff[COUNTRY_COL].nunique()
    mean_gdp = latest[GDP_RAW].mean()
    max_gdp  = latest[GDP_RAW].max()
    min_gdp  = latest[GDP_RAW].min()
    ratio    = max_gdp / min_gdp if min_gdp else np.nan

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, val, lbl in [
        (c1, str(n_regions), "Regions"),
        (c2, str(n_countries), "Countries"),
        (c3, f"{year_range[0]}–{year_range[1]}", "Period"),
        (c4, f"€{mean_gdp:,.0f}", f"Mean GDP pc ({int(latest_year)})"),
        (c5, f"{ratio:.1f}×" if pd.notna(ratio) else "—", "Richest / Poorest"),
    ]:
        col.markdown(
            f'<div class="card"><div class="val">{val}</div>'
            f'<div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

    # ── GDP per capita map — full-width visual centerpiece ───────────────
    # This is the primary visualization on the page: it gets its own
    # section, the full content width, and the only elevated "card" surface
    # so nothing else on the page competes with it for attention.
    section_heading("GDP per capita map", "Regional income levels across the ex-Yugoslav space")

    with st.container(border=True):
        st.markdown('<span class="map-card-anchor"></span>', unsafe_allow_html=True)
        map_year = st.slider("Map year", int(y0), int(yT), int(yT), key="map_year")
        map_df = df[(df[YEAR_COL]==map_year) & (df[COUNTRY_COL].isin(sel_countries))][
            [GEO_ID, NAME_COL, COUNTRY_COL, GDP_RAW]
        ].copy()

        fig_map = go.Figure(go.Choroplethmap(
            geojson=geo,
            locations=map_df[GEO_ID],
            featureidkey="properties.NUTS_ID",
            z=map_df[GDP_RAW],
            text=map_df[NAME_COL],
            colorscale=[
                [0.0, "#042F2B"],
                [0.35, "#0F766E"],
                [0.7, "#2DD4BF"],
                [1.0, "#CCFBF1"],
            ],
            colorbar=dict(
                title=dict(text="GDP pc (PPP €)", font=dict(color=MUTED)),
                thickness=14,
                tickformat=",.0f",
                tickfont=dict(color=MUTED),
                outlinewidth=0,
            ),
            marker_opacity=0.9,
            marker_line_width=0.6,
            marker_line_color="#000000",
            hovertemplate="<b>%{text}</b><br>GDP pc: €%{z:,.0f}<extra></extra>",
        ))
        fig_map.update_layout(
            map_style="carto-darkmatter",
            map_zoom=5.4,
            map_center={"lat": 44.0, "lon": 18.0},
            margin=dict(l=0, r=0, t=6, b=0),
            height=700,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, color=MUTED),
        )
        st.plotly_chart(fig_map, use_container_width=True)

    # ── Supporting analysis — secondary charts, deliberately flat (no card,
    # no shadow) and placed below the fold so they read as context rather
    # than compete with the map above. ──────────────────────────────────
    grid_left, grid_right = st.columns(2, gap="large")

    with grid_left:
        section_heading("Panel structure", tight_top=True)
        cov = dff.groupby(YEAR_COL)[ID_COL].count().reset_index()
        cov.columns = ["Year", "Regions"]
        fig = px.area(cov, x="Year", y="Regions",
                      color_discrete_sequence=[TEAL])
        fig.update_traces(line_color=TEAL, fillcolor="rgba(13,148,136,.12)")
        fig.update_layout(
            height=280, margin=dict(l=0,r=0,t=10,b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
            yaxis=dict(range=[0,80], gridcolor="#1F1F1F", title=""),
            xaxis=dict(gridcolor="#1F1F1F", title=""),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    with grid_right:
        section_heading("Regional composition", tight_top=True)
        ctry = dff.groupby(COUNTRY_COL)[ID_COL].nunique().reset_index()
        ctry.columns = ["Country", "Regions"]
        ctry = ctry.sort_values("Regions", ascending=False)
        fig2 = px.bar(ctry, x="Regions", y="Country", orientation="h",
                      color="Country", color_discrete_map=COUNTRY_COLORS)
        fig2.update_layout(
            height=280, margin=dict(l=0,r=0,t=10,b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
            showlegend=False,
            xaxis=dict(gridcolor="#1F1F1F", title=""),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # GDP distribution
    section_heading("GDP per capita distribution over time")
    st.markdown('<div class="intro">Box plots show the full cross-sectional distribution of GDP per capita across all 71 regions for each year. Narrowing boxes signal σ-convergence.</div>', unsafe_allow_html=True)

    fig_box = px.box(
        dff, x=YEAR_COL, y=GDP_RAW,
        color=COUNTRY_COL,
        color_discrete_map=COUNTRY_COLORS,
        labels={GDP_RAW: "GDP per capita (PPP €)", YEAR_COL: "Year"},
        points=False,
    )
    fig_box.update_layout(
        height=380, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title=""),
        yaxis=dict(gridcolor="#1F1F1F", title="GDP per capita (PPP €)"),
        xaxis=dict(gridcolor="#1F1F1F", title="Year"),
        margin=dict(l=0,r=0,t=40,b=0),
    )
    st.plotly_chart(fig_box, use_container_width=True)

    # Key findings — quick-jump cards summarizing the thesis's four headline results
    section_heading("Key findings — jump to the evidence")
    f1, f2, f3, f4 = st.columns(4)
    findings = [
        (f1, "σ-Convergence", "Dispersion fell 20% from 2000 to 2022, but rose until 2007 before declining. After 2007 almost all of the fall is between countries.", "Sigma Convergence"),
        (f2, "β-Convergence", "Poorer regions grew faster (1.6% a year), but slowly: a 44-year half-life. Country effects shorten it to 26 years.", "Beta Convergence"),
        (f3, "Club Convergence", "Regions form 3 clubs of 48, 20 and 3, each on its own path. Club membership crosses national borders.", "Club Convergence"),
        (f4, "Club Determinants", "The share of jobs in knowledge-intensive services is the only covariate with a noticeable link to Club 1 (p = 0.086).", "Club Determinants"),
    ]
    for col, tag, text, target in findings:
        with col:
            st.markdown(
                f'<div class="finding-card"><div class="tag">{tag}</div><p>{text}</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("Explore →", key=f"goto_{tag}", use_container_width=True):
                goto(target)

# ─────────────────────────────────────────────────────────────────────────────
# BETA CONVERGENCE
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Beta Convergence":
    st.markdown("# β-Convergence")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)
    st.markdown('<div class="intro">Do initially poorer regions grow faster? A negative slope (β &lt; 0) confirms unconditional β-convergence — the tendency for lagging regions to catch up to leaders.</div>', unsafe_allow_html=True)

    first = dff[dff[YEAR_COL]==dff[YEAR_COL].min()][[ID_COL, NAME_COL, COUNTRY_COL, GDP_COL]].rename(columns={GDP_COL:"y0"})
    last  = dff[dff[YEAR_COL]==dff[YEAR_COL].max()][[ID_COL, GDP_COL]].rename(columns={GDP_COL:"yT"})
    cs    = first.merge(last, on=ID_COL).dropna()
    periods = max(year_range[1] - year_range[0], 1)
    cs["growth"] = (cs["yT"] - cs["y0"]) / periods

    if len(cs) < 2:
        st.warning("Not enough regions with data in both the first and last selected year to run a regression.")
        st.stop()

    res = compute_beta_convergence(cs["y0"], cs["growth"], periods)
    slope, intercept, se, p = res.slope, res.intercept, res.std_err, res.p_value
    lam, half = res.lam, res.half_life

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, val, lbl in [
        (c1, f"{slope:.4f}", "β coefficient"),
        (c2, f"{se:.4f}",   "Std. error"),
        (c3, f"{res.r2:.3f}", "R²"),
        (c4, f"{lam:.4f}" if not np.isnan(lam) else "—", "Speed λ"),
        (c5, f"{half:.1f} yrs" if not np.isnan(half) else "—", "Half-life"),
    ]:
        col.markdown(
            f'<div class="card"><div class="val">{val}</div>'
            f'<div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    xfit = np.linspace(cs["y0"].min(), cs["y0"].max(), 200)
    yfit = intercept + slope * xfit

    fig = go.Figure()
    for country in sorted(cs[COUNTRY_COL].unique()):
        sub = cs[cs[COUNTRY_COL]==country]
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
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
        xaxis=dict(title="Initial ln GDP per capita", gridcolor="#1F1F1F", zeroline=False),
        yaxis=dict(title="Average annual growth", gridcolor="#1F1F1F", zeroline=False),
        legend=dict(x=1.01, y=1, bgcolor="rgba(10,10,10,.85)",
                    bordercolor="#2A2A2A", borderwidth=1),
        margin=dict(l=0,r=0,t=30,b=0),
        title=dict(
            text=f"Unconditional β-convergence  ·  N = {len(cs)}  ·  β = {slope:.4f}  ·  SE = {se:.4f}  ·  R² = {res.r2:.3f}  ·  p = {p:.2e}",
            font=dict(size=12, color=GRAY),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)

    if slope < 0 and p < 0.05:
        st.success(f"β-convergence confirmed (β = {slope:.4f}, p = {p:.2e}). Implied half-life ≈ {half:.1f} years.")
    elif slope < 0:
        st.warning(f"Negative slope (β = {slope:.4f}) but not significant at 5% (p = {p:.3f}).")
    else:
        st.error("No β-convergence detected in the selected sample/period.")

    with st.expander("What does this chart show? (methodology)"):
        st.markdown(
            "Each point is one NUTS3 region: its **initial** log GDP per capita (x-axis) against its "
            "**average annual growth rate** over the selected period (y-axis). A downward-sloping fit line "
            "means poorer regions grew faster — the classic Solow/Barro catch-up prediction. The thesis "
            "finds a convergence speed of 1.57% a year over 2000–2022 on GDP per capita at PPP, a half-life "
            "of 44 years; narrowing the year range above re-estimates β on that sub-period live."
        )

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

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, f"{sigma['std'].iloc[0]:.4f}",  f"Std dev ({sample_y0})"),
        (c2, f"{sigma['std'].iloc[-1]:.4f}", f"Std dev ({sample_yT})"),
        (c3, f"{slope_s:.4f}/yr", "Std trend"),
        (c4, f"{p_s:.2e}", "p-value"),
    ]:
        col.markdown(
            f'<div class="card"><div class="val" style="font-size:1.4rem">{val}</div>'
            f'<div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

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
            x=xfit, y=it + sl*xfit,
            mode="lines", line=dict(color=NAVY, dash="dash", width=1.5),
            name=f"Trend ({sl:+.4f}/yr)", hoverinfo="skip",
        ))
        fig.update_layout(
            height=320, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
            xaxis=dict(title="Year", gridcolor="#1F1F1F", zeroline=False),
            yaxis=dict(title=label, gridcolor="#1F1F1F", zeroline=False),
            legend=dict(x=0, y=-0.28, orientation="h"),
            margin=dict(l=0,r=0,t=30,b=0),
            title=dict(text=label, font=dict(size=12, color=NAVY)),
        )
        col.plotly_chart(fig, use_container_width=True)

    if slope_s < 0 and p_s < 0.05:
        st.success(f"σ-convergence confirmed: std dev fell from {sigma['std'].iloc[0]:.4f} to {sigma['std'].iloc[-1]:.4f} ({slope_s:.4f}/yr, p = {p_s:.2e}).")
    else:
        st.warning("Dispersion trend not statistically significant at 5%.")

    with st.expander("Why does the full-period trend hide a two-phase pattern?"):
        st.markdown(
            "The thesis shows dispersion actually **widened** from 2000–2007 (rapid EU-pre-accession growth in "
            "Slovenia/coastal Croatia outpacing the rest) before declining steadily from 2008 onward. Try setting "
            "the sidebar year range to 2000–2007 and then 2008–2022 to see both phases separately."
        )

# ─────────────────────────────────────────────────────────────────────────────
# SPATIAL ANALYSIS (ESDA)
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Spatial Analysis":
    st.markdown("# Spatial Analysis — ESDA")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="intro">Regional incomes are not distributed randomly across geography. '
        'Global Moran\'s <i>I</i> measures how strongly similar income levels cluster in space, and LISA '
        '(Local Indicators of Spatial Association, Anselin 1995) identifies which specific regions form '
        'statistically significant High-High or Low-Low clusters. Both use a k = 5 nearest-neighbour '
        'scheme with 999 permutations. This section always uses the full 71-region panel — neighbours are '
        'meaningless on a filtered subset, so the sidebar country filter does not apply here.</div>',
        unsafe_allow_html=True,
    )

    @st.cache_data
    def load_moran_table():
        return pd.read_csv("data/moran_i_by_year.csv")

    @st.cache_data
    def esda_for_year(year: int):
        """Moran scatter + LISA clusters for one year on the full region set."""
        d = df[df[YEAR_COL] == year].dropna(subset=[GDP_COL]).sort_values(GEO_ID)
        cents = polygon_centroids(geo)
        d = d[d[GEO_ID].isin(cents)]
        coords = np.array([cents[i] for i in d[GEO_ID]])
        W = knn_weights(coords, k=5)
        scatter = moran_scatter(d[GDP_COL].to_numpy(), W)
        lisa = lisa_clusters(d[GDP_COL].to_numpy(), W, permutations=999)
        out = d[[GEO_ID, NAME_COL, COUNTRY_COL, GDP_RAW]].copy()
        out["z"] = scatter.z
        out["lag"] = scatter.lag
        out["cluster"] = lisa.cluster
        out["p"] = lisa.p_value
        return out, scatter.moran_i

    moran_tbl = load_moran_table()
    i_first, i_last = moran_tbl["I"].iloc[0], moran_tbl["I"].iloc[-1]
    y_first, y_last = int(moran_tbl["year"].iloc[0]), int(moran_tbl["year"].iloc[-1])

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, f"{i_first:.3f}", f"Moran's I ({y_first})"),
        (c2, f"{i_last:.3f}", f"Moran's I ({y_last})"),
        (c3, f"{100*(i_last-i_first)/i_first:+.1f}%", "Change"),
        (c4, "p = 0.001", "All years (999 perms)"),
    ]:
        col.markdown(
            f'<div class="card"><div class="val" style="font-size:1.4rem">{val}</div>'
            f'<div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

    section_heading("Global Moran's I, 2000–2022", "Computed from the PPP panel: k = 5 nearest neighbours, 999 permutations")
    fig_mi = go.Figure()
    fig_mi.add_trace(go.Scatter(
        x=moran_tbl["year"], y=moran_tbl["I"],
        mode="lines+markers",
        line=dict(color=TEAL, width=2.5), marker=dict(size=6),
        customdata=moran_tbl[["z", "p"]],
        hovertemplate="Year: %{x}<br>Moran's I: %{y:.4f}<br>z: %{customdata[0]:.2f}<br>p: %{customdata[1]:.3f}<extra></extra>",
    ))
    fig_mi.update_layout(
        height=340, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color=MUTED),
        xaxis=dict(title="Year", gridcolor="#1F1F1F"),
        yaxis=dict(title="Global Moran's I", gridcolor="#1F1F1F"),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    st.plotly_chart(fig_mi, use_container_width=True)
    st.caption(
        "Spatial autocorrelation stays high (I ≥ 0.54 in every year, p = 0.001 throughout) but falls by "
        "about 29% over the period. The thesis reports 0.763 in 2000 and 0.539 in 2022; the small gap here "
        "comes from the centroid approximation."
    )

    # ── LISA cluster map — full-width centerpiece with year slider ────────
    section_heading("LISA cluster map", "Statistically significant local clusters of log GDP per capita (p < 0.05)")

    with st.container(border=True):
        st.markdown('<span class="map-card-anchor"></span>', unsafe_allow_html=True)
        esda_year = st.slider("ESDA year", int(y0), int(yT), int(yT), key="esda_year")
        esda_df, live_i = esda_for_year(esda_year)

        fig_lisa = go.Figure()
        for label in LISA_ORDER:
            sub = esda_df[esda_df["cluster"] == label]
            if sub.empty:
                continue
            fig_lisa.add_trace(go.Choroplethmap(
                geojson=geo,
                locations=sub[GEO_ID],
                z=[1] * len(sub),
                featureidkey="properties.NUTS_ID",
                colorscale=[[0, LISA_COLORS[label]], [1, LISA_COLORS[label]]],
                showscale=False,
                marker_opacity=0.92,
                marker_line_width=0.8,
                marker_line_color="#0A0A0A",
                text=sub[NAME_COL],
                customdata=sub[["p"]],
                name=label,
                showlegend=False,
                hovertemplate=f"<b>%{{text}}</b><br>{label}<br>pseudo p: %{{customdata[0]:.3f}}<extra></extra>",
            ))
            fig_lisa.add_trace(go.Scattermap(
                lat=[None], lon=[None], mode="markers",
                marker=dict(size=12, color=LISA_COLORS[label]),
                name=label, showlegend=True, hoverinfo="skip",
            ))
        fig_lisa.update_layout(
            map_style="carto-darkmatter",
            map_zoom=5.4,
            map_center={"lat": 44.0, "lon": 18.0},
            margin=dict(l=0, r=0, t=6, b=0),
            height=700,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, color=MUTED),
            legend=dict(
                title=dict(text="LISA cluster", font=dict(color=TEXT)),
                x=0.01, y=0.99, xanchor="left", yanchor="top",
                bgcolor="rgba(10,10,10,.85)", bordercolor="#2A2A2A", borderwidth=1,
                font=dict(color=TEXT, size=12),
            ),
        )
        st.plotly_chart(fig_lisa, use_container_width=True)
        st.caption(
            f"Computed live: k = 5 nearest neighbours, 999 conditional permutations, live Global I = {live_i:.3f}. "
            "May differ from the thesis by about 0.01 because of the centroid approximation."
        )

    # ── Supporting analysis: Moran scatterplot + cluster counts ──────────
    grid_left, grid_right = st.columns([1.4, 1], gap="large")

    with grid_left:
        section_heading(f"Moran scatterplot, {esda_year}", tight_top=True)
        fig_sc = go.Figure()
        for label in LISA_ORDER:
            sub = esda_df[esda_df["cluster"] == label]
            if sub.empty:
                continue
            fig_sc.add_trace(go.Scatter(
                x=sub["z"], y=sub["lag"], mode="markers", name=label,
                marker=dict(color=LISA_COLORS[label], size=9,
                            line=dict(width=1, color="#0A0A0A")),
                text=sub[NAME_COL],
                hovertemplate="<b>%{text}</b><br>z: %{x:.2f}<br>Spatial lag: %{y:.2f}<br>" + label + "<extra></extra>",
            ))
        zline = np.array([esda_df["z"].min(), esda_df["z"].max()])
        fig_sc.add_trace(go.Scatter(
            x=zline, y=live_i * zline, mode="lines",
            line=dict(color=TEXT, width=2),
            name=f"Slope = I = {live_i:.3f}", hoverinfo="skip",
        ))
        fig_sc.add_hline(y=0, line_dash="dot", line_color=GRAY, line_width=1)
        fig_sc.add_vline(x=0, line_dash="dot", line_color=GRAY, line_width=1)
        fig_sc.update_layout(
            height=440, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, color=MUTED),
            xaxis=dict(title="Standardized ln GDP per capita", gridcolor="#1F1F1F", zeroline=False),
            yaxis=dict(title="Spatial lag of neighbours", gridcolor="#1F1F1F", zeroline=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                        font=dict(size=10)),
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with grid_right:
        section_heading("Regions per cluster", tight_top=True)
        counts = esda_df["cluster"].value_counts().reindex(LISA_ORDER).dropna().astype(int)
        fig_ct = go.Figure(go.Bar(
            x=counts.index, y=counts.values,
            marker_color=[LISA_COLORS[c] for c in counts.index],
            text=counts.values, textposition="outside",
        ))
        fig_ct.update_layout(
            height=440, showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, color=MUTED),
            xaxis=dict(title="", tickangle=-15),
            yaxis=dict(title="Regions", gridcolor="#1F1F1F"),
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_ct, use_container_width=True)

    st.info(
        "**Finding**: the structure is bipartite and persistent. In 2000, 19 regions form a High-High "
        "cluster in the northwest (most of Slovenia and Croatian counties around Zagreb and on the upper "
        "Adriatic) and 16 form a Low-Low cluster in southern Serbia and Kosovo. In 2022 there are 16 "
        "High-High and 14 Low-Low regions, and the Low-Low zone now takes in three North Macedonian regions. "
        "The clustering reflects differences between countries: within them it is close to zero."
    )

# ─────────────────────────────────────────────────────────────────────────────
# CLUB CONVERGENCE
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Club Convergence":
    st.markdown("# Club Convergence")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="intro">Sigma and beta convergence assume regions head toward a single common income level. '
        'The Phillips–Sul (2007) log <i>t</i>-regression test on GDP per capita at PPP rejects that: it identifies '
        '<b>3 convergence clubs</b> of 48, 20 and 3 regions, each following its own long-run growth path. '
        'The club numbers order the clubs\' 2022 transition paths, not their initial income.</div>',
        unsafe_allow_html=True,
    )

    region_level = dff.drop_duplicates(subset=[ID_COL])[[ID_COL, NAME_COL, COUNTRY_COL, CLUB_COL]]
    club_counts = region_level.groupby(CLUB_COL).size().reindex(
        [c for c in CLUB_ORDER if c in region_level[CLUB_COL].unique()]
    ).dropna().astype(int)

    # Legend chips
    chips = "".join(
        f'<span class="chip"><span class="dot" style="background:{CLUB_COLORS[c]}"></span>{c} ({int(n)})</span>'
        for c, n in club_counts.items()
    )
    st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)

    # ── Club map — full-width visual centerpiece, mirroring the Overview
    # layout: the map gets the whole content width and the premium card,
    # with the composition table/chart as supporting analysis below. ─────
    section_heading("Club map", "Phillips–Sul convergence club of each NUTS3 region")

    with st.container(border=True):
        st.markdown('<span class="map-card-anchor"></span>', unsafe_allow_html=True)
        map_region_level = df[df[COUNTRY_COL].isin(sel_countries)].drop_duplicates(subset=[ID_COL])
        fig_map = go.Figure()
        for c in CLUB_ORDER:
            sub = map_region_level[map_region_level[CLUB_COL] == c]
            if sub.empty:
                continue
            fig_map.add_trace(go.Choroplethmap(
                geojson=geo,
                locations=sub[GEO_ID],
                z=[1] * len(sub),
                featureidkey="properties.NUTS_ID",
                colorscale=[[0, CLUB_COLORS.get(c, GRAY)], [1, CLUB_COLORS.get(c, GRAY)]],
                showscale=False,
                marker_opacity=0.92,
                marker_line_width=0.8,
                marker_line_color="#0A0A0A",
                text=sub[NAME_COL],
                name=c,
                showlegend=False,
                hovertemplate=f"<b>%{{text}}</b><br>{c}<extra></extra>",
            ))
            # Choropleth layers don't produce colored legend swatches, so pair
            # each club with an empty marker trace that exists only to put a
            # colored dot + label in the legend.
            fig_map.add_trace(go.Scattermap(
                lat=[None], lon=[None], mode="markers",
                marker=dict(size=12, color=CLUB_COLORS.get(c, GRAY)),
                name=c, showlegend=True, hoverinfo="skip",
            ))
        fig_map.update_layout(
            map_style="carto-darkmatter",
            map_zoom=5.4,
            map_center={"lat": 44.0, "lon": 18.0},
            margin=dict(l=0, r=0, t=6, b=0),
            height=700,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, color=MUTED),
            legend=dict(
                title=dict(text="Club", font=dict(color=TEXT)),
                x=0.01, y=0.99, xanchor="left", yanchor="top",
                bgcolor="rgba(10,10,10,.85)", bordercolor="#2A2A2A", borderwidth=1,
                font=dict(color=TEXT, size=12),
            ),
        )
        st.plotly_chart(fig_map, use_container_width=True)

    # ── Supporting analysis below the map ────────────────────────────────
    grid_left, grid_right = st.columns(2, gap="large")

    with grid_left:
        section_heading("Club composition", tight_top=True)
        top_countries = (
            region_level.groupby(CLUB_COL)[COUNTRY_COL]
            .apply(lambda s: ", ".join(s.value_counts().head(3).index))
        )
        summary = pd.DataFrame({
            "N": club_counts,
            "Share (%)": (100 * club_counts / club_counts.sum()).round(1),
            "Predominant economies": top_countries.reindex(club_counts.index),
        })
        st.dataframe(summary, use_container_width=True)

    with grid_right:
        section_heading("Regions per club", tight_top=True)
        fig_bar = go.Figure(go.Bar(
            x=club_counts.index, y=club_counts.values,
            marker_color=[CLUB_COLORS.get(c, GRAY) for c in club_counts.index],
            text=club_counts.values, textposition="outside",
        ))
        fig_bar.update_layout(
            height=280, showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
            xaxis=dict(title="", tickangle=-15),
            yaxis=dict(title="Regions", gridcolor="#1F1F1F"),
            margin=dict(l=0,r=0,t=10,b=0),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    section_heading("Average transition paths, 2000–2022")
    st.markdown(
        '<div class="intro">Each line is the club-average relative transition parameter '
        '<i>h</i><sub>it</sub> = GDP pc<sub>it</sub> / (cross-sectional mean GDP pc<sub>t</sub>), following '
        'Phillips &amp; Sul (2007). Values above 1 sit above the ex-Yugoslav average for that year; values below 1 '
        'sit below it. This is always computed against the full 71-region average, regardless of the country filter.</div>',
        unsafe_allow_html=True,
    )

    tp_source = df[(df[YEAR_COL] >= year_range[0]) & (df[YEAR_COL] <= year_range[1])]
    tp = transition_paths(tp_source, YEAR_COL, GDP_RAW, CLUB_COL)
    available_clubs = [c for c in CLUB_ORDER if c in tp[CLUB_COL].unique()]
    chosen_clubs = st.multiselect("Clubs to display", available_clubs, default=available_clubs)

    fig_tp = go.Figure()
    for c in chosen_clubs:
        sub = tp[tp[CLUB_COL] == c].sort_values(YEAR_COL)
        fig_tp.add_trace(go.Scatter(
            x=sub[YEAR_COL], y=sub["relative_transition"],
            mode="lines+markers", name=c,
            line=dict(color=CLUB_COLORS.get(c, GRAY), width=2.5),
            marker=dict(size=4),
            hovertemplate="Year: %{x}<br>Relative transition: %{y:.3f}<extra>" + c + "</extra>",
        ))
    fig_tp.add_hline(y=1.0, line_dash="dash", line_color=GRAY, annotation_text="ex-Yugoslav average")
    fig_tp.update_layout(
        height=420, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
        xaxis=dict(title="Year", gridcolor="#1F1F1F"),
        yaxis=dict(title="Relative transition parameter (h)", gridcolor="#1F1F1F"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0,r=0,t=30,b=0),
    )
    st.plotly_chart(fig_tp, use_container_width=True)

    st.info(
        "**Finding**: club membership crosses national borders. Club 1 holds Slovenia except Zasavska, "
        "Zagreb and the Adriatic counties, Belgrade, Bosnia and Herzegovina, Montenegro and Kosovo, and also "
        "poorer regions on a rising path such as Toplica and Pirot. Club 2 holds the Croatian interior, the "
        "Morava valley and eastern Serbia, and Pelagonia and northeast North Macedonia. Club 3 is Raška, "
        "Pčinja and Polog. Average growth falls from 3.1% a year in Club 1 to 2.5% in Clubs 2 and 3."
    )

# ─────────────────────────────────────────────────────────────────────────────
# CLUB DETERMINANTS (FIRTH LOGIT, CLUB 1 AGAINST CLUB 2)
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Club Determinants":
    st.markdown("# Club Determinants: Club 1 against Club 2")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="intro">What separates the two large clubs? The thesis\'s main model is a Firth penalised '
        'logit of membership in Club 1 against Club 2, using each region\'s structure around 2000. It is '
        f'estimated once on the {FIRTH_SUMMARY["n"]} regions of those two clubs (the three regions of Club 3 '
        'are left out), so it does not respond to the sidebar filters. Estimates are the published ones '
        '(thesis Chapter 5).</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, val, lbl in [
        (c1, str(FIRTH_SUMMARY["n"]), "Regions (N)"),
        (c2, str(FIRTH_SUMMARY["n_club1"]), "In Club 1"),
        (c3, str(FIRTH_SUMMARY["n_club2"]), "In Club 2"),
        (c4, f'{FIRTH_SUMMARY["joint_chi2"]:.2f}', "Joint LR χ², 6 slopes"),
        (c5, f'{FIRTH_SUMMARY["joint_p"]:.3f}', "Joint test p"),
    ]:
        col.markdown(
            f'<div class="card"><div class="val" style="font-size:1.4rem">{val}</div>'
            f'<div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    left, right = st.columns([1.3, 1])
    coefs = FIRTH_TERMS

    with left:
        st.markdown("## Coefficient plot")
        fig_coef = go.Figure()
        fig_coef.add_trace(go.Scatter(
            x=[c.coef for c in coefs], y=[c.short for c in coefs], customdata=[c.label for c in coefs],
            mode="markers",
            marker=dict(
                size=12,
                color=[TEAL if c.stars else GRAY for c in coefs],
                line=dict(width=1, color="white"),
            ),
            error_x=dict(
                type="data", symmetric=False,
                array=[c.ci_high - c.coef for c in coefs],
                arrayminus=[c.coef - c.ci_low for c in coefs],
                color=GRAY, thickness=1.5,
            ),
            text=[f"{c.coef:+.3f}{c.stars}  (PLR p = {c.p:.3f})" for c in coefs],
            hovertemplate="%{customdata}<br>%{text}<extra></extra>",
        ))
        fig_coef.add_vline(x=0, line_dash="dash", line_color=GRAY)
        fig_coef.update_layout(
            height=90 + 55 * len(coefs),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
            xaxis=dict(title="Coefficient (95% profile CI)", gridcolor="#1F1F1F", zeroline=False),
            yaxis=dict(title="", autorange="reversed"),
            margin=dict(l=0,r=0,t=10,b=0),
        )
        st.plotly_chart(fig_coef, use_container_width=True)
        st.caption("Dependent variable: membership in Club 1 (1) rather than Club 2 (0). A **positive** coefficient means a higher probability of Club 1. Teal markers are significant at 10% or better.")

    with right:
        st.markdown("## Coefficient table")
        tbl = pd.DataFrame([
            {"Variable": c.short, "Coef.": f"{c.coef:.3f}{c.stars}", "PLR p": f"{c.p:.3f}",
             "AME": f"{c.ame:+.3f}"}
            for c in coefs
        ])
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        st.caption("KIS: knowledge-intensive services. Infrastructure index: critical infrastructure spatial index, 2021. *** p<0.01, ** p<0.05, * p<0.10. Penalised likelihood-ratio tests and profile confidence intervals (Firth 1993; Heinze and Schemper 2002).")

    st.markdown("---")
    st.markdown("## Marginal effects on P(Club 1)")
    st.markdown('<div class="intro">How much the probability of Club 1 changes, on average, for a one-unit increase in each variable. Bars show ±1.96 delta-method standard errors.</div>', unsafe_allow_html=True)

    fig_ame = go.Figure(go.Bar(
        x=[c.ame for c in coefs], y=[c.short for c in coefs], orientation="h",
        customdata=[c.label for c in coefs], hovertemplate="%{customdata}<br>AME %{x:+.3f}<extra></extra>",
        marker_color=[TEAL if c.stars else GRAY for c in coefs],
        error_x=dict(type="data", array=[1.96 * c.ame_se for c in coefs], color=MUTED),
    ))
    fig_ame.add_vline(x=0, line_color=GRAY, line_width=1)
    fig_ame.update_layout(
        height=90 + 55 * len(coefs), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
        xaxis=dict(title="Average marginal effect on P(Club 1)", gridcolor="#1F1F1F", zeroline=False),
        yaxis=dict(title="", autorange="reversed"),
        margin=dict(l=0,r=0,t=10,b=0),
        showlegend=False,
    )
    st.plotly_chart(fig_ame, use_container_width=True)

    st.markdown("---")
    st.markdown("## The KIS share across model variants")
    rob = pd.DataFrame(
        [{"Variant": v, "N": n, "Coef.": f"{c:.3f}", "95% CI": f"[{lo:.3f}, {hi:.3f}]", "PLR p": f"{pp:.3f}"}
         for v, n, c, lo, hi, pp in KIS_ROBUSTNESS]
    )
    st.dataframe(rob, use_container_width=True, hide_index=True)

    st.info(
        "**Finding**: the share of employment in knowledge-intensive services (KIS) is the only covariate "
        "with a noticeable association. A share one point higher raises the probability of Club 1 by 0.08 "
        "on average (p = 0.086). Initial income, the industry and routine service shares, tertiary "
        "attainment and infrastructure density all have p-values above 0.39, and the six covariates "
        "together are significant only at the 10% level (p = 0.068)."
    )

# ─────────────────────────────────────────────────────────────────────────────
# DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
elif section == "Descriptive Statistics":
    st.markdown("# Descriptive Statistics")
    st.markdown('<div class="tbar"></div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["By country", "By region"])

    with tab1:
        latest = dff[dff[YEAR_COL]==dff[YEAR_COL].max()]
        ctry_stats = (
            latest.groupby(COUNTRY_COL)[GDP_RAW]
            .agg(N="count", Mean="mean", Median="median", Min="min", Max="max", Std="std")
            .round(1).reset_index()
        )
        ctry_stats.columns = ["Country","N","Mean GDP pc","Median","Min","Max","Std dev"]
        st.dataframe(ctry_stats, use_container_width=True, hide_index=True)

        fig = px.bar(
            ctry_stats.sort_values("Mean GDP pc"),
            x="Mean GDP pc", y="Country", orientation="h",
            color="Country", color_discrete_map=COUNTRY_COLORS,
            text="Mean GDP pc",
        )
        fig.update_traces(texttemplate="€%{text:,.0f}", textposition="outside")
        fig.update_layout(
            height=320, showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_FAMILY, color=MUTED),
            xaxis=dict(gridcolor="#1F1F1F", title="Mean GDP per capita (PPP €)"),
            yaxis=dict(title=""),
            margin=dict(l=0,r=100,t=10,b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        latest2 = dff[dff[YEAR_COL]==dff[YEAR_COL].max()].sort_values(GDP_RAW, ascending=False)
        disp = latest2[[NAME_COL, COUNTRY_COL, CLUB_COL, GDP_RAW, GDP_COL]].copy()
        disp.columns = ["Region", "Country", "Club", "GDP pc (PPP €)", "ln GDP pc"]
        disp["GDP pc (PPP €)"] = disp["GDP pc (PPP €)"].round(1)
        disp["ln GDP pc"]  = disp["ln GDP pc"].round(3)

        search = st.text_input("Search region or country", "")
        if search:
            mask = (
                disp["Region"].str.contains(search, case=False, na=False) |
                disp["Country"].str.contains(search, case=False, na=False)
            )
            disp = disp[mask]

        st.dataframe(disp.reset_index(drop=True), use_container_width=True, height=460)
        st.download_button(
            "Download this table as CSV",
            disp.to_csv(index=False).encode("utf-8"),
            file_name=f"regions_{int(dff[YEAR_COL].max())}.csv",
            mime="text/csv",
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small style='color:#94A3B8'>Adin Mujkanovic · Graduate School of International Development, "
    "Nagoya University · Supervised by Prof. Carlos Mendez · 2025–2027 · "
    "<a href='https://github.com/mujkanovicadin/convergence-explorer' style='color:#2DD4BF'>GitHub</a></small>",
    unsafe_allow_html=True,
)
