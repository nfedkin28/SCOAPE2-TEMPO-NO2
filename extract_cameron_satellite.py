"""
TEMPO and TROPOMI total column NO2 at the Cameron, LA, Pandora site (inputs to Figures 3, 7, 8 and 9).

For every satellite file, takes the pixel nearest to Cameron and writes one row per scan or overpass:
  tempo_TC_Aug2023_Dec2024_V4.txt     Datetime, TEMPO_NO2_TC   (DU)
  tempo_TC_Aug2023_Dec2024_V3.txt     Datetime, TEMPO_NO2_TC   (DU)
  tropomi_TC_Aug2023_Dec2024.txt      Datetime, TROPOMI_NO2_TC (DU)

TEMPO total column = tropospheric + stratospheric column. The TEMPO time is the scan start time
in the file name; the TROPOMI time is the middle of the orbit's time array.

Edit SETTINGS, then run. This is slow (one pass over every file); the figure scripts
only read the text files it writes.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import netCDF4 as nc
from datetime import datetime

# ============================== SETTINGS ==============================
CAMERON = (-93.1072, 29.7881)   # lon, lat

TEMPO_RUNS = {   # output file: folder with TEMPO L3 files for Aug 2023 - Dec 2024
    'tempo_TC_Aug2023_Dec2024_V4.txt': '/Users/nfedkin_1/Documents/scripts_satdata/satellite_TEMPO/V4/All/',
    'tempo_TC_Aug2023_Dec2024_V3.txt': '/Users/nfedkin_1/Documents/scripts_satdata/satellite_TEMPO/All_2024/',
}
TEMPO_CF_MAX = 0.15              # cloud fraction limit

TROPOMI_DIR = '/Users/nfedkin_1/Documents/scripts_satdata/satellite/TROPOMI/All2024/'
TROPOMI_PATTERN = '*.nc4'
TROPOMI_QA_MIN = 0.70
TROPOMI_OUT = 'tropomi_TC_Aug2023_Dec2024.txt'
# =====================================================================

MOLM2_TO_DU = 2242
DU_TO_MOLEC = 2.687e16


def nearest(lon, lat, field, point):
    """Value of field at the grid cell closest to point (lon, lat), by great-circle distance."""
    lon0, lat0 = np.radians(point[0]), np.radians(point[1])
    lo, la = np.radians(lon), np.radians(lat)
    a = np.sin((la - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2
    d = np.ma.masked_invalid(2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))
    i, j = np.unravel_index(d.argmin(), d.shape)
    return field[i, j]


def tempo_series(folder):
    times, values = [], []
    files = sorted(glob.glob(os.path.join(folder, '*.nc')))
    for n, f in enumerate(files):
        try:
            d = nc.Dataset(f)
            trop = d['vertical_column_troposphere'][:]
            strat = d['vertical_column_stratosphere'][:]
            cf = d['cloud_fraction'][:].filled(np.nan)
            lon, lat = d['longitude'][:], d['latitude'][:]
            d.close()
        except (OSError, IndexError, KeyError):
            print('variable not found, skipping', f)
            continue
        total = (trop + strat.filled(np.nan)).filled(np.nan)
        total[cf > TEMPO_CF_MAX] = np.nan
        total[np.ma.filled(trop, np.nan) < 0.0] = np.nan
        if np.nanmean(total) > 1:              # file in molecules cm-2 rather than DU
            total = total / DU_TO_MOLEC

        xx, yy = np.meshgrid(lon, lat)
        stamp = datetime.strptime(re.search(r'(\d{8}T\d{6})', os.path.basename(f)).group(1), '%Y%m%dT%H%M%S')
        values.append(nearest(xx, yy, np.squeeze(total), CAMERON))
        times.append(stamp.strftime('%Y-%m-%d %H:%M:%S'))
        print(f'TEMPO file {n + 1} of {len(files)} done')
    return pd.DataFrame({'Datetime': times, 'TEMPO_NO2_TC': values})


def tropomi_series():
    times, values = [], []
    fill = 9.96920997e+36
    files = sorted(glob.glob(os.path.join(TROPOMI_DIR, TROPOMI_PATTERN)))
    for n, f in enumerate(files):
        try:
            d = nc.Dataset(f)
            tc = np.asarray(d['/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/nitrogendioxide_total_column'][:][0])
            t = np.asarray(d['PRODUCT/time_utc'][:][0])
            lat = np.asarray(d['PRODUCT/latitude'][:][0])
            lon = np.asarray(d['PRODUCT/longitude'][:][0])
            qa = np.asarray(d['PRODUCT/qa_value'][:][0])
            d.close()
        except (OSError, IndexError, KeyError):
            continue
        tc[tc == fill] = np.nan
        lat[lat == fill] = np.nan
        lon[lon == fill] = np.nan
        tc = tc * MOLM2_TO_DU
        tc[qa < TROPOMI_QA_MIN] = np.nan

        overpass = pd.to_datetime(t[int(np.round(len(t) / 2))])
        values.append(nearest(lon, lat, tc, CAMERON))
        times.append(overpass.strftime('%Y-%m-%d %H:%M:%S'))
        print(f'TROPOMI file {n + 1} of {len(files)} done')
    return pd.DataFrame({'Datetime': times, 'TROPOMI_NO2_TC': values})


for outfile, folder in TEMPO_RUNS.items():
    tempo_series(folder).to_csv(outfile, index=False)
tropomi_series().to_csv(TROPOMI_OUT, index=False)
