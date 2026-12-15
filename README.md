# Convergence explorer

Interactive companion to the master's thesis *Convergence for Whom? Club Formation and Persistent Inequality in the Post-Yugoslav Space* (Adin Mujkanovic, Graduate School of International Development, Nagoya University, supervised by Carlos Mendez, 2027).

**Open the app:** https://mujkanovicadin.github.io/convergence-explorer/

It covers 71 NUTS3-level regions in Slovenia, Croatia, Bosnia and Herzegovina, Serbia, Montenegro, North Macedonia and Kosovo, 2000 to 2022, with GDP per person at 2015 purchasing power parity.

## What it shows

- **Overview:** income by region on a map for any year, and by country over time.
- **Convergence clubs:** the three Phillips and Sul clubs (48, 20 and 3 regions), their relative transition paths, and what separates them. A switch shows the four clubs found at market exchange rates.
- **Region profile:** one region's income, rank, club and path against its club.
- **Beta and sigma convergence:** both tests rerun on any set of countries and years.
- **Data:** the panel and region table as CSV downloads.

## How it runs

The app is a Streamlit app that runs in the visitor's browser through [stlite](https://github.com/whitphx/stlite) (Pyodide). GitHub Pages serves it as static files, so there is no server to sleep or restart. The first visit loads Python into the browser in 10 to 20 seconds; later visits use the cache.

It also runs as a normal Streamlit app:

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest
```

## Data

`data/` is built from the thesis replication package (`Replication/02_data`, the v3 PPP files) with:

```bash
python scripts/build_data.py "<Replication/02_data>" "<regions.geojson>"
```

The tests check that the app's data reproduces the thesis results: clubs of 48, 20 and 3 regions, a 20% fall in dispersion from 2000 to 2022, and a convergence half-life of about 44 years.

Income: ARDECO for 67 regions; World Bank and IMF national accounts, on the same basis, for Kosovo and the three Bosnian units.
