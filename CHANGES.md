# Changes made on 23 Oct 2026 (code review for Ibdaa 2027)

PRC.py
- Convection: replaced the logistic blending factor with the standard flat-plate
  correlations (Incropera): laminar Nu = 0.664 Re^0.5 Pr^(1/3) below Re = 5e5, mixed
  boundary layer Nu = (0.037 Re^0.8 - 871) Pr^(1/3) above. These are continuous at 5e5.
  The old blend mixed in a negative turbulent term at low wind.
- Station pressure: humidity ratio and air density now use the hourly station pressure
  from EPW field 9 (default 101325 Pa if none is given). Matters at Al Baha (~83 kPa).
- Solver: fsolve replaced by brentq (bracketed, guaranteed to converge; the energy
  balance has exactly one root).
- Loaders: no more silent fallbacks. A missing/invalid weather file or material file
  now stops with a clear error instead of switching to synthetic weather or a
  6-material preset list.
- Sky emissivity: formula unchanged (0.741 + 0.0062 Tdp); docstring now credits
  Berdahl & Fromberg (1982) instead of Berdahl & Martin, and flags that the
  day/night form of the correlation must be confirmed in the original paper.

app.py
- All solver calls now pass the station pressure of the selected weather hour.

New files
- materials_verified.csv: the materials whose alpha and epsilon were checked in the
  original papers (source and page recorded). materials_database.csv is unchanged.
- analysis_summer.py: Objectives 2-3 (summer-midday distributions, ranking by station,
  threshold robustness 400/600/800 W/m2, sensitivity, alpha-epsilon trade-off,
  alpha threshold). Writes results/ CSV files.
- reproduce_last_year.py, climate_summary.py: reproducibility and weather summary.

## Added 23 Oct 2026
- materials_verified.csv: commercial white paint control (Dutch Boy Maxbond UltraWhite, solar reflectance 87.2% from Li et al. 2020, p.5), run at assumed emissivity 0.90 and 0.95 because no number is reported.
- PRC.py: sky-emissivity docstring now credits Berdahl & Fromberg (1982) and states what was and was not checked.
- make_figures.py: draws Figures 1-5 of the Qalib from results/ and the EPW files (run after analysis_summer.py).

## App and labels (23 Oct 2026, evening; to be reviewed with the student)
- Station "Tabuk / Wajh" renamed "Al Wajh (Northern Red Sea Coast, Tabuk Province)" everywhere; results files now say "Al Wajh". Same weather file, same numbers.
- Station descriptions in PRC.py replaced with values computed from the weather files (elevation, maximum temperature, June–August dew point). The old text had unsourced claims (e.g. "often >90% RH", "~1,700m+").
- app.py:
  - Default materials are now the verified ones (BaSO4 paint, CaCO3 paint, commercial white paint control), matching the Qalib. The old defaults (an unsourced TiO2 paint and the Stanford cooler, which has no reported epsilon value) are no longer used.
  - The material library shows the 6 verified entries by default; the 60 older entries are labelled "Not yet verified" and only shown if the user ticks a box. The "60+ literature materials" label is gone.
  - The results table is recalculated automatically whenever the city, hour, plate length or materials change, so it can no longer show results from a previous selection. The "Run" button is no longer needed and was removed.
  - "Absolute Hottest Day" / "Maximum Solar Peak Day" renamed "Hottest hour of the year" / "Sunniest hour of the year"; the date and hour are shown.
  - Daily-plot hour labels every 3 hours; deprecated use_container_width replaced by width="stretch".
- Physics unchanged: analysis_summer.py gives identical results before and after these changes.

## Control emissivity and solver check (24 Oct 2026, reviewed with the student)
- materials_verified.csv: the control's emissivity is now DERIVED, not assumed. Li et al. (2020) give the figure of merit RC = eps_sky - r(1 - R_solar) (Eq. 3, p.7, r = 10) and RC = -0.33 for the commercial white paint (p.8), with R_solar = 0.872 (p.5). So eps_sky = -0.33 + 10 x 0.128 = 0.95 (+/- about 0.01: RC is rounded to 2 decimals and R to 0.1%, each giving +/- 0.005). The same calculation gives 0.94 for their CaCO3 paint, matching the value they report. The two assumed rows (0.90, 0.95) are replaced by one row (0.95).
- check_solver.py: compares the July 2026 solver (fsolve) with the current one (brentq) on every hour of all four weather files for every verified material. Result: fsolve never failed; largest difference 2.5e-7 K.


## October 31, 2026: clear-sky hours and combined uncertainty
- `analysis_summer.py` now uses only verified clear-sky hours by default: hours in which BOTH the total and the opaque sky-cover fields are zero. The two fields contradict each other in many hours (opaque > total in 193 Jeddah and 383 Al Wajh hours), and the model assumes a clear sky. `--sky all` restores the old selection.
- `PRC.py`: optional second sky model (`sky_model="bm1984"`, Berdahl & Martin 1984, with the diurnal term). The default is unchanged, so the app and `check_solver.py` give the same results as before.
- New `uncertainty.py`: medians for all 54 combinations of alpha and epsilon (+/-0.02), plate length (0.1, 1, 10 m) and sky model; reports robust sub-ambient predictions and which material pairs are distinguishable.
- New `threshold_uncertainty.py`: range of the reflectance threshold over the same uncertainties.
- `make_figures.py`: Figure 4 shows the uncertainty range; Figure 5 shows the threshold range; the flowchart shows the uncertainty analysis and the rooftop test.

## December 2026 (after the electronic stage)
- `validate_solar_village.py`: compares both sky models with measured sky infrared at KACST's Solar Village
  (BSRN, PANGAEA doi:10.1594/PANGAEA.932870), June–August 1999–2002. Clear, sunny hours chosen by fixed rules
  (SWD > 600 W/m2, diffuse fraction < 0.20, LWD std < 5 W/m2): 936 hours. Eq. 2 (Berdahl & Fromberg) bias
  +22 W/m2, RMSE 23; Berdahl & Martin bias about 0, RMSE 5. Nothing in the model was changed.
- `dust_margin.py`: extra absorptance each material can take before its median surface reaches air temperature.
- `make_figures.py`: Figure 7 (sky validation); flowchart validation box updated.

## 2 December 2026: main sky model switched to Berdahl & Martin (1984)
- Why: the Solar Village check above (Berdahl & Fromberg 1982 bias +22 W/m2; Berdahl & Martin 1984 bias about 0),
  and the mentor's advice (Dr. Binash Imteyaz). Because the Solar Village data guided this choice, that check is
  no longer independent; the cooling-power comparison will be.
- `PRC.py`: `MAIN_SKY = "bm1984"`. The 24-hour fit eps = 0.711 + 0.56(Tdp/100) + 0.73(Tdp/100)^2 + 0.013 cos(2 pi t/24),
  t = apparent solar time (new `solar_time()`, equation of time + longitude). Tdp limited to the fitted range
  (-20 to 30 C); no clip on the output. No pressure correction. `bf1982` kept as the alternative (still clipped 0.70-0.95).
- `load_epw_weather` stores latitude, longitude, time zone and elevation from the EPW header (`df.attrs`).
- `analysis_summer.py`, `uncertainty.py`, `dust_margin.py`, `validate_solar_village.py`: use solar time; central
  values use `PRC.MAIN_SKY`. The 54-combination uncertainty set is unchanged (both sky models are still in it).
- `app.py`: passes solar time to the solver.
- All results and Figures 3, 4, 5 and 7 regenerated. Nothing was fitted or tuned.
- Backup of the previous version: folder fixed_bf1982_backup (not in the zip).
- make_fig6b.py: redraws the tool's daily-profile chart (Figure 6, lower panel) with the current model, using app.py's own plotting code.

## 4 December 2026: checks requested by the mentor (Dr. Binash Imteyaz)
- Sky-emissivity floor: the 1982 correlation was limited to 0.70-0.95; this limit never applied to any
  selected hour (Solar Village 936 hours, four stations 1,209 hours), so it was removed and both
  correlations are now applied as published. The 1984 correlation (Eq. 2) never had an output limit; it
  gives values below 0.70 in 101 Solar Village hours and 45 Al Baha hours, which were always used as they are.
  All results are identical (re-run: envelope, pairs, dust margin and Solar Village summary unchanged).
- Plate length and the reflectance threshold: recomputed at L = 0.1, 1 and 10 m; largest difference
  0.00004 in alpha (solver tolerance 0.0001). At the threshold the surface equals the air, so convection is
  zero. L is no longer part of the threshold range (threshold_uncertainty.py now checks this and saves
  results_uncertainty/threshold_length_check.csv). The dust margin is independent of L for the same reason.
- Alpha uncertainty: the sources give solar reflectance to 0.5% (Li et al. 2021, 2020) and +/-0.03
  (Mandal et al. 2018); emissivity to +/-0.02 in all three. uncertainty.py keeps +/-0.02 for alpha as a
  cautious bound and accepts ALPHA_DELTA for tighter cases:
    ALPHA_DELTA=0.01  UNC_OUT=results_uncertainty_a001  python uncertainty.py
    ALPHA_DELTA=0.005 UNC_OUT=results_uncertainty_a0005 python uncertainty.py
  At +/-0.01, BaSO4 paint stays cooler than CaCO3 paint in every combination at all four stations
  (smallest gap 0.04-0.07 C); no other pair of PDRC materials separates.
