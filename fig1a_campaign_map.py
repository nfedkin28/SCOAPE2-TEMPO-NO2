"""
Figure 1a: SCOAPE-II study domain. R/V Point Sur track colored by date, one GCAS flight track
(black line), platforms of interest (black squares), and the LUMCON, Cameron and New Orleans
airport sites.

Edit SETTINGS, then run.
"""
import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from mpl_toolkits.basemap import Basemap

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['figure.figsize'] = (10, 6)

# ============================== SETTINGS ==============================
SHIP_1MIN = '/Users/nfedkin_1/Documents/scripts_satdata/SCOAPE-II-InSitu-O3-NO2-Piccaro_WX_20240602_RA_thru20240613_v4.ict'
SHIP_SKIPROWS = 61
SHIP_START, SHIP_END = '2024-06-02 00:30:00', '2024-06-13 18:00:00'

GCAS_FILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_data/GCAS_NO2/scoape2-GCAS-NO2_LaRC-B200_20241013_R0.nc'

PLATFORM_CSVS = ['CH4_target_list_20240530_with_whiskeyareas.csv',                       # columns Lat, Lon
                 '/Users/nfedkin_1/Documents/BOEM/emissions/SCOAPE2_GCAS_Targets.csv']

SITES = {   # label: (lon, lat, marker color, label lon, label lat)
    'LUMCON': (-90.66333, 29.25333, 'y', -90.66333, 29.30333),
    'Cameron, LA Pandora': (-93.1072, 29.7881, 'm', -93.1072, 29.8381),
    'KNEW Airport': (-90.02833, 30.0425, 'r', -90.15, 30.2),
}

LON_RANGE, LAT_RANGE = (-93.5, -87.7), (26.5, 31.2)
OUTFILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Paper_figures_2026/Fig1a_map.png'
# =====================================================================

# ship track
ship = pd.read_csv(SHIP_1MIN, sep=',', skiprows=SHIP_SKIPROWS, header=0)
ship.columns = ship.columns.str.strip()
ship.index = pd.Timestamp('2024-01-01') + pd.to_timedelta(ship['DOY_UTC'] - 1, unit='D')
ship = ship.loc[SHIP_START:SHIP_END]
date_num = mdates.date2num(ship.index)

# GCAS flight track: mean position of each cross-track line
g = nc.Dataset(GCAS_FILE)
track_lat = np.nanmean(g['lat'][:], axis=1)
track_lon = np.nanmean(g['lon'][:], axis=1)
g.close()

m = Basemap(llcrnrlon=LON_RANGE[0], llcrnrlat=LAT_RANGE[0], urcrnrlon=LON_RANGE[1], urcrnrlat=LAT_RANGE[1],
            projection='cyl', resolution='l')
m.drawcoastlines(linewidth=0.5)
m.drawparallels(np.arange(-90, 90, 2), labels=[1, 0, 0, 0], size=14)
m.drawmeridians(np.arange(-180, 180, 2), labels=[0, 0, 0, 1], size=14)

m.scatter(ship['Longitude'], ship['Latitude'], c=date_num, cmap=plt.cm.jet, s=10)
m.plot(track_lon, track_lat, '-k')
for path in PLATFORM_CSVS:
    t = pd.read_csv(path)
    m.plot(t['Lon'], t['Lat'], 'ks', markersize=3)
for label, (lon, lat, color, tlon, tlat) in SITES.items():
    m.plot(lon, lat, color + '*', markeredgecolor='black', markeredgewidth=0.5, markersize=13)
    plt.text(tlon, tlat, label, fontsize=12)

ticks = np.linspace(date_num.min(), date_num.max(), 11)
cbar = m.colorbar(location='right', pad='5%')
cbar.set_ticks(ticks)
cbar.set_ticklabels([mdates.num2date(d).strftime('%b %d') for d in ticks])
cbar.set_label('Date (UTC)', fontsize=14)
cbar.ax.tick_params(labelsize=14)
plt.title('SCOAPE-II Campaign Ship and Aircraft Track', fontsize=16)
plt.savefig(OUTFILE, dpi=300)
plt.show()
