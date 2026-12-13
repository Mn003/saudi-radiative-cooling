"""Re-draw the tool's daily-profile chart (Figure 6, lower panel) with the current model.
Runs the plotting code copied from app.py (Streamlit is not needed). Jeddah, day containing 3 Jul, L = 1 m."""
import re, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import PRC
from PRC import solve_equilibrium_temperature, epwDryBulbTempCol, epwGhiCol, epwWindSpeedCol, epwRelHumidityCol, epwPressureCol
src = open('app.py', encoding='utf8').read()
block = src[src.index('        start_idx = (climate_scenarios'):src.index('        st.pyplot(fig)')]
block = '\n'.join(l[8:] for l in block.splitlines())
current_city = "Jeddah (Red Sea Coast)"
weather_df = PRC.load_epw_weather(current_city)
row = weather_df[(weather_df[1] == 7) & (weather_df[2] == 3) & (weather_df[3] == 14)].index[0]
climate_scenarios = {"x": weather_df.index.get_loc(row)}; current_scenario = "x"
surface_length = 1.0
def _solar_hour(r):
    doy = pd.Timestamp(2001, int(r[1]), int(r[2])).dayofyear
    return PRC.solar_time(float(r[3]) - 0.5, doy, weather_df.attrs["longitude"], weather_df.attrs["utc_offset"])
materials_mat = [dict(name="BaSO4-acrylic paint (Li et al. 2021)", eps=0.95, alp=0.019),
                 dict(name="CaCO3-acrylic paint (Li et al. 2020)", eps=0.94, alp=0.045),
                 dict(name="Commercial white paint, control (Li et al. 2020)", eps=0.95, alp=0.128)]
exec(block)
fig.savefig('figures/fig_tool_daily_profile.png', dpi=220, bbox_inches='tight', facecolor='white')
print('saved')
