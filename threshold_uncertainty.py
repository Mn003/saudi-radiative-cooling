"""threshold_uncertainty.py - range of the reflectance threshold.
For a surface with eps = 0.95 (and 0.93, 0.97), the largest alpha that keeps the median
surface-minus-air temperature at or below zero, for both sky models (Berdahl & Fromberg 1982;
Berdahl & Martin 1984). Same clear-sky summer hours as analysis_summer.py.

Plate length is NOT part of the range: at the threshold the surface equals the air, so convection
is zero and the threshold cannot depend on the convection length (or on wind). This is checked
below by recomputing every case at L = 0.1, 1 and 10 m; the script stops if they differ by more
than the solver tolerance.
Output: results_uncertainty/threshold_range.csv, results_uncertainty/threshold_length_check.csv"""
import itertools, os, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import PRC, analysis_summer as A
TOL = 1e-4
rows, chk = [], []
for c in PRC.city_profiles:
    hrs = A.select_hours(PRC.load_epw_weather(c), 600.0, [6, 7, 8], sky="clear")
    st = c.split(" (")[0].split(" /")[0]
    for eps, sky in itertools.product([0.93, 0.95, 0.97], ["bf1982", "bm1984"]):
        a = {}
        for L in (0.1, 1.0, 10.0):
            f = lambda x: np.median(A.delta_t(hrs, x, eps, L, sky))
            a[L] = brentq(f, 0.0, 0.5, xtol=TOL) if f(0.0) < 0 else float("nan")
        spread = max(a.values()) - min(a.values())
        chk.append(dict(station=st, epsilon=eps, sky=sky, alpha_L0_1=a[0.1], alpha_L1=a[1.0], alpha_L10=a[10.0], spread=spread))
        rows.append(dict(station=st, epsilon=eps, sky=sky, max_alpha=a[1.0]))
chk = pd.DataFrame(chk)
assert (chk.spread <= 2 * TOL).all(), "threshold depends on plate length"
df = pd.DataFrame(rows)
os.makedirs(os.path.join(HERE, "results_uncertainty"), exist_ok=True)
df.round(4).to_csv(os.path.join(HERE, "results_uncertainty", "threshold_range.csv"), index=False)
chk.round(5).to_csv(os.path.join(HERE, "results_uncertainty", "threshold_length_check.csv"), index=False)
print(f"Plate-length check: largest spread over L = 0.1, 1, 10 m is {chk.spread.max():.5f} (solver tolerance {TOL})")
g = df.groupby("station").max_alpha.agg(["min", "max"])
g["reflectance_needed_low"] = 1 - g["max"]; g["reflectance_needed_high"] = 1 - g["min"]
print(g.round(3))
print(df[df.epsilon == 0.95].groupby("station").max_alpha.agg(["min", "max"]).round(3))
