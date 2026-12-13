"""
validate_solar_village.py  -  check the two sky models against measured sky radiation
=====================================================================================
Run from the repository root (the folder with PRC.py):

    python validate_solar_village.py SOV_2000-07.tab [more .tab files ...]

Input: one or more monthly BSRN files for station Solar Village (KACST, near Riyadh,
24.91 N, 46.41 E, 650 m), downloaded from PANGAEA as "tab-delimited text":
    Al-Abbadi N. (2021) Basic measurements of radiation at station Solar Village
    (1998-09 to 2002-12). doi:10.1594/PANGAEA.932870

What it does (nothing in the model is changed or fitted):
  1. Reads the one-minute measurements: short-wave downward (SWD), diffuse (DIF),
     long-wave downward (LWD), 2 m air temperature (T2) and relative humidity (RH).
  2. Averages them to hours (local time, UTC+3), keeping hours with >= 50 valid minutes.
  3. Keeps clear, sunny hours, using rules fixed before looking at the results:
       - mean SWD > 600 W/m2 (the same sunlight limit as the main analysis)
       - diffuse fraction DIF/SWD below a limit (main: 0.20; also reported: 0.15, 0.25)
       - LWD steady within the hour (standard deviation of the minutes < 5 W/m2),
         because passing clouds make the sky's infrared jump.
  4. Measured sky emissivity  = LWD / (sigma * T_air^4).
     Predicted sky emissivity = PRC.calculate_sky_emissivity(T2, RH, model, solar_hour),
     i.e. exactly the function the main model uses, for both "bf1982" and "bm1984".
  5. Reports, for each model: number of hours, mean bias and RMSE of the emissivity and of
     the sky's infrared (W/m2), and saves an hourly table and a measured-vs-predicted plot.

Outputs (folder results_validation/):
  sky_hours.csv        every selected hour with measured and predicted values
  sky_summary.csv      bias and RMSE per sky model and diffuse-fraction limit
  sky_validation.png   measured vs predicted sky infrared, with the 1:1 line

Limits: the data are from 1998-2002 at one inland station (650 m), not the four study
stations; "clear" is judged from the radiation itself because the files have no cloud
observations; heavy dust raises the diffuse fraction and is therefore mostly excluded.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import PRC  # noqa: E402

SIGMA = 5.670374419e-8
UTC_OFFSET_H = 3          # Saudi Arabia, no daylight saving
LONGITUDE = 46.41         # Solar Village, degrees east
SWD_MIN = 600.0           # W/m2, same as the main analysis
DIFF_FRAC_MAIN = 0.20
DIFF_FRAC_ALL = [0.15, 0.20, 0.25]
LWD_STD_MAX = 5.0         # W/m2
MIN_MINUTES = 50
MODELS = ["bf1982", "bm1984"]


def _find_col(columns, names):
    """Return the main value column whose name starts with one of `names` (not std/min/max)."""
    for c in columns:
        low = c.lower()
        if any(w in low for w in ("std dev", " min ", " max ", "min [", "max [")):
            continue
        for n in names:
            if re.match(rf"^{re.escape(n.lower())}(\s|\[|$)", low):
                return c
    raise KeyError(f"none of {names} found in columns: {list(columns)}")


def read_pangaea_tab(path):
    """Read a PANGAEA tab-delimited file (metadata block between /* and */)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith("*/"):
            start = i + 1
            break
    from io import StringIO
    df = pd.read_csv(StringIO("".join(lines[start:])), sep="\t")
    cols = df.columns
    out = pd.DataFrame({
        "time_utc": pd.to_datetime(df[_find_col(cols, ["Date/Time"])], errors="coerce"),
        "swd": pd.to_numeric(df[_find_col(cols, ["SWD", "Short-wave downward"])], errors="coerce"),
        "dif": pd.to_numeric(df[_find_col(cols, ["DIF", "Diffuse radiation"])], errors="coerce"),
        "lwd": pd.to_numeric(df[_find_col(cols, ["LWD", "Long-wave downward"])], errors="coerce"),
        "t2": pd.to_numeric(df[_find_col(cols, ["T2", "Temperature, air", "TTT"])], errors="coerce"),
        "rh": pd.to_numeric(df[_find_col(cols, ["RH", "Humidity, relative"])], errors="coerce"),
    })
    return out.dropna(subset=["time_utc"])


def hourly(minutes):
    m = minutes.copy()
    m["local"] = m["time_utc"] + pd.Timedelta(hours=UTC_OFFSET_H)
    m["hour_start"] = m["local"].dt.floor("h")
    ok = m.dropna(subset=["swd", "dif", "lwd", "t2", "rh"])
    g = ok.groupby("hour_start")
    h = g[["swd", "dif", "lwd", "t2", "rh"]].mean()
    h["lwd_std"] = g["lwd"].std()
    h["n_min"] = g.size()
    h = h[h["n_min"] >= MIN_MINUTES].reset_index()
    h["solar_hour"] = PRC.solar_time(h["hour_start"].dt.hour + 0.5, h["hour_start"].dt.dayofyear,
                                     LONGITUDE, UTC_OFFSET_H)   # apparent solar time at mid-hour
    h["month"] = h["hour_start"].dt.month
    h["diff_frac"] = h["dif"] / h["swd"]
    return h


def add_predictions(h):
    t_k = h["t2"] + 273.15
    h["eps_meas"] = h["lwd"] / (SIGMA * t_k ** 4)
    for mdl in MODELS:
        eps = [PRC.calculate_sky_emissivity(t, rh, mdl, sh)
               for t, rh, sh in zip(h["t2"], h["rh"], h["solar_hour"])]
        h[f"eps_{mdl}"] = eps
        h[f"lwd_{mdl}"] = np.array(eps) * SIGMA * t_k ** 4
    return h


def summarise(sel, limit):
    rows = []
    for mdl in MODELS:
        d_eps = sel[f"eps_{mdl}"] - sel["eps_meas"]
        d_lw = sel[f"lwd_{mdl}"] - sel["lwd"]
        rows.append(dict(diffuse_fraction_limit=limit, sky_model=mdl, n_hours=len(sel),
                         eps_measured_mean=sel["eps_meas"].mean(),
                         eps_bias=d_eps.mean(), eps_rmse=np.sqrt((d_eps ** 2).mean()),
                         lw_bias_Wm2=d_lw.mean(), lw_rmse_Wm2=np.sqrt((d_lw ** 2).mean())))
    return rows


def main(paths):
    out = os.path.join(HERE, "results_validation")
    os.makedirs(out, exist_ok=True)
    minutes = pd.concat([read_pangaea_tab(p) for p in paths], ignore_index=True)
    h = add_predictions(hourly(minutes))
    base = h[(h["swd"] > SWD_MIN) & (h["lwd_std"] < LWD_STD_MAX)]

    rows = []
    for lim in DIFF_FRAC_ALL:
        sel = base[base["diff_frac"] < lim]
        if len(sel):
            rows += summarise(sel, lim)
    summary = pd.DataFrame(rows)
    main_sel = base[base["diff_frac"] < DIFF_FRAC_MAIN]
    main_sel.to_csv(os.path.join(out, "sky_hours.csv"), index=False, float_format="%.4f")
    summary.round(4).to_csv(os.path.join(out, "sky_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    print(f"Hours with data: {len(h)}; sunny and steady: {len(base)}; "
          f"selected (diffuse fraction < {DIFF_FRAC_MAIN}): {len(main_sel)}")
    print(f"Months covered: {sorted(h['month'].unique().tolist())}")
    print(summary.round(3).to_string(index=False))

    if len(main_sel):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        lo = min(main_sel["lwd"].min(), main_sel[["lwd_bf1982", "lwd_bm1984"]].min().min()) - 10
        hi = max(main_sel["lwd"].max(), main_sel[["lwd_bf1982", "lwd_bm1984"]].max().max()) + 10
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=1, label="perfect agreement")
        ax.scatter(main_sel["lwd"], main_sel["lwd_bf1982"], s=14, label="Berdahl & Fromberg 1982")
        ax.scatter(main_sel["lwd"], main_sel["lwd_bm1984"], s=14, marker="^", label="Berdahl & Martin 1984")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Measured sky infrared (W/m²)")
        ax.set_ylabel("Predicted sky infrared (W/m²)")
        ax.set_title(f"Solar Village, clear sunny hours (n = {len(main_sel)})")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "sky_validation.png"), dpi=200)
        print("Saved results_validation/sky_validation.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
