"""
TEMPO V4 L3 tropospheric NO2 averages for 2024 (inputs to Figure 5).

Writes two netCDF files read by fig5_tempo_tropomi.py:
  TEMPO_V4_2024_allscans_average.nc   all scans starting 12:00-23:59 UTC
  TEMPO_V4_2024_1720_average.nc       scans starting 17:00-20:00 UTC

Each grid cell is the mean of all valid values (cloud fraction <= 0.15, -0.1 <= NO2 <= 100).
The input files are TEMPO L3 subsets with 1-D latitude/longitude and the tropospheric
column already in DU.

Edit SETTINGS, then run.
"""
import os
import re
import glob
import numpy as np
import netCDF4 as nc
import xarray as xr

# ============================== SETTINGS ==============================
TEMPO_DIR = '/Users/nfedkin_1/Documents/scripts_satdata/satellite_TEMPO/V4/All2024/'  # <- TEMPO V4 L3 files for 2024
OUT_DIR = '/Users/nfedkin_1/Documents/scripts_satdata/satellite_TEMPO/TEMPO_averages/'

CF_MAX = 0.15            # cloud fraction limit
NO2_MIN, NO2_MAX = -0.1, 100

# output file name: (first HHMM, last HHMM) of the scan start times to include
WINDOWS = {
    'TEMPO_V4_2024_allscans_average.nc': (1200, 2359),
    'TEMPO_V4_2024_1720_average.nc': (1700, 2000),
}
# =====================================================================


def scan_hhmm(fname):
    """Scan start time as HHMM from names like ..._20240601T171234Z_..."""
    m = re.search(r'T(\d{6})Z', fname)
    return int(m.group(1)[:4]) if m else None


def tempo_average(files):
    total = count = lat = lon = None
    for i, f in enumerate(files):
        d = nc.Dataset(f)
        no2 = np.ma.filled(np.ma.asarray(d['vertical_column_troposphere'][:], dtype=float), np.nan)
        cf = np.ma.filled(np.ma.asarray(d['cloud_fraction'][:], dtype=float), np.nan)
        lat, lon = d['latitude'][:], d['longitude'][:]
        d.close()
        no2, cf = np.squeeze(no2), np.squeeze(cf)

        no2[cf > CF_MAX] = np.nan
        no2[(no2 > NO2_MAX) | (no2 < NO2_MIN)] = np.nan

        if total is None:
            total = np.zeros(no2.shape)
            count = np.zeros(no2.shape)
        ok = np.isfinite(no2)
        total[ok] += no2[ok]
        count[ok] += 1
        print(f'file {i + 1} of {len(files)} done')

    avg = np.full(total.shape, np.nan)
    avg[count > 0] = total[count > 0] / count[count > 0]
    return lat, lon, avg


all_files = sorted(f for f in glob.glob(os.path.join(TEMPO_DIR, '*.nc'))
                   if not os.path.basename(f).startswith('._'))

for outname, (t0, t1) in WINDOWS.items():
    files = [f for f in all_files if scan_hhmm(f) is not None and t0 <= scan_hhmm(f) <= t1]
    print(f'{outname}: {len(files)} files')
    lat, lon, avg = tempo_average(files)
    ds = xr.Dataset({'NO2_average': (['lat', 'lon'], avg)},
                    coords={'latitude': ('lat', np.asarray(lat)), 'longitude': ('lon', np.asarray(lon))})
    ds.to_netcdf(os.path.join(OUT_DIR, outname), format='NETCDF4', engine='netcdf4')
