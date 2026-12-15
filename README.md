# Convergence explorer

Interactive companion to the master's thesis *Convergence for Whom? Club Formation and Persistent Inequality in the Post-Yugoslav Space* (Adin Mujkanovic, Graduate School of International Development, Nagoya University, supervised by Carlos Mendez, 2027).

**Open the app:** https://mujkanovicadin.github.io/convergence-explorer/

It covers 71 NUTS3-level regions in Slovenia, Croatia, Bosnia and Herzegovina, Serbia, Montenegro, North Macedonia and Kosovo, 2000 to 2022, with GDP per person at 2015 purchasing power parity.

## What it shows

The design is the thesis app's dark theme (black, teal, JetBrains Mono), on the current PPP data.

- **Overview:** headline numbers, a GDP per capita map for any year, the yearly distribution by country, and the four key findings.
- **Beta and sigma convergence:** both tests rerun on any set of countries and years.
- **Spatial analysis:** Global Moran's I for every year, a LISA cluster map and Moran scatterplot (k = 5 nearest neighbours, 999 permutations).
- **Club convergence:** the three Phillips and Sul clubs (48, 20 and 3 regions), a club map and the clubs' relative transition paths.
- **Club determinants:** the thesis's main model, a Firth logit of Club 1 against Club 2, with coefficients, marginal effects and the KIS share across model variants.
- **Descriptive statistics:** country and region tables.

## How it runs

The app is a Streamlit app that runs in the visitor's browser through [stlite](https://github.com/whitphx/stlite) (Pyodide). GitHub Pages serves it as static files, so there is no server to sleep or restart. The first visit loads Python into the browser in 10 to 20 seconds; later visits use the cache.

It also runs as a normal Streamlit app:

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest
```

## Data

- `data/panel_full.csv`: the thesis panel, with GDP per capita replaced by the v3 PPP series in `data/panel.csv`.
- `data/club_membership.csv`: the PPP clubs from `data/regions.csv`.
- `data/moran_i_by_year.csv`: Global Moran's I computed from the PPP panel with `esda.py`.

`data/panel.csv` and `data/regions.csv` are built from the thesis replication package (`Replication/02_data`, the v3 PPP files) with:

```bash
python scripts/build_data.py "<Replication/02_data>" "<regions.geojson>"
```

The tests check that the app's data reproduces the thesis results: clubs of 48, 20 and 3 regions, a 20% fall in dispersion from 2000 to 2022, and a convergence half-life of about 44 years. The club-determinants estimates are copied from the thesis (Chapter 5) and tested against it.

Income: ARDECO for 67 regions; World Bank and IMF national accounts, on the same basis, for Kosovo and the three Bosnian units.
