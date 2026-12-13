"""
dust_margin.py  -  how much sunlight absorption each material can gain (e.g. from dust)
=======================================================================================
Run from the repository root:   python dust_margin.py

For each material and station, using the same hours as the main analysis (June-August,
GHI > 600 W/m2, verified clear sky) and the material's own emissivity, finds the highest
solar absorptance alpha* at which the median surface temperature still equals air
temperature. The "dust margin" is alpha* - alpha (the material's clean value): how much
extra absorptance, for example from dust, the coating can take before it stops cooling
below air temperature in the typical clear summer hour.

Like the reflectance threshold, the margin does not depend on plate length or wind: at alpha*
the surface equals the air, so convection is zero (checked: L = 0.1, 1 and 10 m give the same alpha*).

No soiling rate is assumed: the result is a margin, not a prediction of how fast dust
builds up. Reported for both sky models (main: Berdahl & Martin 1984).

Output: results_dust/dust_margin.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import PRC  # noqa: E402
import analysis_summer as A  # noqa: E402

LENGTH = 1.0
SKIES = ["bf1982", "bm1984"]


def main():
    out = os.path.join(HERE, "results_dust")
    os.makedirs(out, exist_ok=True)
    materials = PRC.load_material_database("materials_verified.csv")
    rows = []
    for c in PRC.city_profiles:
        hrs = A.select_hours(PRC.load_epw_weather(c), 600.0, [6, 7, 8], sky="clear")
        station = c.split(" (")[0].split(" /")[0]
        for m in materials:
            for sky in SKIES:
                def f(a):
                    return np.median(A.delta_t(hrs, a, m["epsilon"], LENGTH, sky))
                a_star = brentq(f, 0.0, 0.5, xtol=1e-4)
                rows.append(dict(station=station, material=m["name"], sky_model=sky,
                                 alpha_clean=m["alpha"], epsilon=m["epsilon"],
                                 alpha_max=round(a_star, 4),
                                 reflectance_min_pct=round(100 * (1 - a_star), 1),
                                 dust_margin=round(a_star - m["alpha"], 4)))
        print(f"{station}: done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "dust_margin.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df[df.sky_model == PRC.MAIN_SKY].to_string(index=False))


if __name__ == "__main__":
    main()
