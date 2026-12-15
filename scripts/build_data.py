"""Build the app's data files from the thesis replication package.

Reads 02_data of the replication package (the v3, PPP-baseline files) and
writes the three small files the app loads:

    data/panel.csv     region_id, region_name, country, year, gdp_pc (2015 PPP)
    data/regions.csv   region_id, region_name, country, club (PPP clubs),
                       club_er (clubs at market exchange rates),
                       kis_share, industry_share, routine_share, edu_share, urban_centre
    data/regions.geojson  copied unchanged (WGS84, NUTS_ID per feature)

Run from the repository root:
    python scripts/build_data.py "<path to Replication/02_data>" "<path to regions.geojson>"
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

COUNTRIES = {
    "SI": "Slovenia",
    "HR": "Croatia",
    "BA": "Bosnia and Herzegovina",
    "RS": "Serbia",
    "ME": "Montenegro",
    "MK": "North Macedonia",
    "XK": "Kosovo",
}

# typo in the source file's region name
NAME_FIXES = {"Repuplika Srpska": "Republika Srpska"}


def main(src: Path, geojson: Path, out: Path) -> None:
    out.mkdir(exist_ok=True)

    gdp = pd.read_csv(src / "gdp_long_ppp_v3.csv", encoding="utf-8")
    gdp = gdp.rename(columns={"territory_id": "region_id", "gdp_per_capita": "gdp_pc"})
    gdp["region_name"] = gdp["region_name"].replace(NAME_FIXES)
    gdp["country"] = gdp["region_id"].str[:2].map(COUNTRIES)
    assert gdp["country"].notna().all(), "unknown country prefix"
    assert gdp["region_id"].nunique() == 71
    gdp = gdp[["region_id", "region_name", "country", "year", "gdp_pc"]]
    gdp["gdp_pc"] = gdp["gdp_pc"].round(2)
    gdp.sort_values(["region_id", "year"]).to_csv(out / "panel.csv", index=False)

    clubs = pd.read_csv(src / "clubs_ppp_v3.csv").rename(columns={"territory_id": "region_id"})
    cs = pd.read_csv(src / "ologit_ppp_v3.csv", encoding="utf-8")
    regions = (
        gdp.drop_duplicates("region_id")[["region_id", "region_name", "country"]]
        .merge(clubs[["region_id", "club_ppp"]], on="region_id", validate="1:1")
        .merge(
            cs[["region_id", "club_er", "kis_share", "industry_share", "routine_share",
                "edu_share", "uc_dummy"]],
            on="region_id", validate="1:1",
        )
        .rename(columns={"club_ppp": "club", "uc_dummy": "urban_centre"})
    )
    for col in ["kis_share", "industry_share", "routine_share", "edu_share"]:
        regions[col] = regions[col].round(2)
    regions.sort_values("region_id").to_csv(out / "regions.csv", index=False)

    shutil.copyfile(geojson, out / "regions.geojson")
    print("clubs:", regions["club"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path("data"))
