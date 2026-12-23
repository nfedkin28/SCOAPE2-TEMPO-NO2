"""
Figures 10 and 11: maps of GCAS below-aircraft NO2 columns, alone (Figure 10) or drawn over the
TEMPO V4 tropospheric column from one scan (Figure 11). Each panel is saved as its own file;
the multi-panel figures were put together afterwards.

GCAS pixels flagged for cloud or sun glint (cloud_glint_flag = 1) are removed, and TEMPO pixels
with cloud fraction > 0.15 are removed. For Figure 11 the TEMPO scan is either given by name or,
if TEMPO_FILE is None, picked as the scan whose start time is closest to the mean time of the
GCAS lines inside the map. The script prints which scan it used for each panel.

Edit SETTINGS (one entry in PANELS per map), then run.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from mpl_toolkits.basemap import Basemap

plt.rcParams['figure.figsize'] = (10, 5)
plt.rcParams['font.family'] = 'Arial'

# ============================== SETTINGS ==============================
GCAS_FILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_data/GCAS_NO2/scoape2-GCAS-NO2_LaRC-B200_202410{day}_R0.nc'
TEMPO_DIR = '/Users/nfedkin_1/Documents/scripts_satdata/satellite/SCOAPE-II/TEMPO_scoape2_flights/V4/'
TEMPO_IN_DU = True            # the TEMPO subset files are in DU; converted to molecules cm-2 below
TEMPO_CF_MAX = 0.15
TARGETS_CSV = '/Users/nfedkin_1/Documents/BOEM/emissions/SCOAPE2_GCAS_Targets.csv'
OUT_DIR = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/'

# Map areas used in the paper: (lat_min, lat_max, lon_min, lon_max)
REGIONS = {
    'Mars/Olympus/Ursa': (27.9, 28.26, -89.4, -89.0),
    'Thunder Horse': (28.0, 28.3, -88.7, -88.3),
    'Atlantis/Mad Dog': (26.90, 27.3, -90.6, -90.0),
    'Appomattox': (28.45, 28.62, -88.10, -87.85),
    'Gulf view': (26.8, 29.0, -91.4, -87.7),
}

# One entry per panel.
#   day: flight day in October 2024
#   region: a name from REGIONS
#   rows: (first, last) GCAS scan lines to draw, or None for all lines inside the map
#   tempo: False for GCAS only (Figure 10), True to draw TEMPO under GCAS (Figure 11)
#   tempo_file: TEMPO file name, or None to use the scan closest in time to GCAS
PANELS = [
    dict(day='13', region='Mars/Olympus/Ursa', rows=None, tempo=False, tempo_file=None,
         title='October 13th', out='GCAS_Oct13_MarsOlympusUrsa.png'),
    dict(day='13', region='Atlantis/Mad Dog', rows=None, tempo=True, tempo_file=None,
         title='October 13th @ ~17:30 UTC', out='GCAS_TEMPO_Oct13_MadDog.png'),
]
GRID = 0.1                    # map grid spacing (degrees)
VMIN, VMAX = 0.5e15, 4e15     # molecules cm-2, both instruments
# =====================================================================

DU_TO_MOLEC = 2.687e16


def load_gcas(day, rows):
    g = nc.Dataset(GCAS_FILE.format(day=day))
    sl = slice(*rows) if rows else slice(None)
    no2 = np.ma.filled(np.ma.asarray(g['no2_vertical_column_below_aircraft'][sl], dtype=float), np.nan)
    cgf = g['cloud_glint_flag'][sl]
    lat, lon = g['lat'][sl, :], g['lon'][sl, :]
    hours = np.ma.filled(np.ma.asarray(g['time'][sl], dtype=float), np.nan) / 3600.
    g.close()
    no2[cgf == 1] = np.nan
    return lat, lon, no2, hours


def mean_hour_in_extent(lat, lon, hours, extent):
    """Mean time (UTC hours) of the GCAS lines whose center falls inside the map."""
    la0, la1, lo0, lo1 = extent
    clat = np.nanmean(np.ma.filled(lat, np.nan), axis=1)
    clon = np.nanmean(np.ma.filled(lon, np.nan), axis=1)
    inside = (clat >= la0) & (clat <= la1) & (clon >= lo0) & (clon <= lo1)
    return np.nanmean(hours[inside])


def scan_time(fname):
    return datetime.strptime(re.search(r'(\d{8}T\d{6})Z', fname).group(1), '%Y%m%dT%H%M%S')


def closest_scan(day, gcas_hour):
    files = sorted(glob.glob(os.path.join(TEMPO_DIR, f'*202410{day}T*.nc')))
    target = datetime(2024, 10, int(day)) + timedelta(hours=float(gcas_hour))
    return os.path.basename(min(files, key=lambda f: abs(scan_time(os.path.basename(f)) - target)))


def load_tempo(fname):
    d = nc.Dataset(os.path.join(TEMPO_DIR, fname))
    no2 = np.ma.filled(np.ma.asarray(d['vertical_column_troposphere'][:], dtype=float), np.nan)
    cf = d['cloud_fraction'][:].filled(np.nan)
    lat, lon = d['latitude'][:], d['longitude'][:]
    d.close()
    if TEMPO_IN_DU:
        no2 = no2 * DU_TO_MOLEC
    no2[cf > TEMPO_CF_MAX] = np.nan
    return lat, lon, np.squeeze(no2)


targets = pd.read_csv(TARGETS_CSV)

for p in PANELS:
    lat, lon, no2, hours = load_gcas(p['day'], p['rows'])
    gcas_hour = mean_hour_in_extent(lat, lon, hours, REGIONS[p['region']])

    plt.figure()
    la0, la1, lo0, lo1 = REGIONS[p['region']]
    m = Basemap(projection='cyl', resolution='i', llcrnrlat=la0, urcrnrlat=la1, llcrnrlon=lo0, urcrnrlon=lo1)
    m.drawcoastlines(linewidth=1.25)
    m.drawparallels(np.arange(-90, 90, GRID), labels=[1, 0, 0, 0], fontsize=12)
    m.drawmeridians(np.arange(-180, 180, GRID), labels=[0, 0, 0, 1], fontsize=12)

    if p['tempo']:
        fname = p['tempo_file'] or closest_scan(p['day'], gcas_hour)
        print(p['out'], ': GCAS mean time', f'{gcas_hour:.2f} UTC', '| TEMPO scan', fname)
        tlat, tlon, tno2 = load_tempo(fname)
        m.pcolormesh(tlon, tlat, tno2, vmin=VMIN, vmax=VMAX, cmap='jet', alpha=0.9)
    cs = m.pcolor(lon, lat, no2, vmin=VMIN, vmax=VMAX, cmap='jet', alpha=0.6, edgecolors=None)

    m.scatter(targets['Lon'], targets['Lat'], s=40, alpha=1, facecolors='black', edgecolors='white')
    cbar = m.colorbar(cs, location='right', pad='5%')
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label(r'molecules $\mathregular{cm^{-2}}$', fontsize=12)
    plt.title(p['title'], fontsize=14)
    plt.savefig(os.path.join(OUT_DIR, p['out']), dpi=250)
    plt.show()
