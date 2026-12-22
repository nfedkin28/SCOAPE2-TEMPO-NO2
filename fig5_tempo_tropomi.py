"""
Figure 5: TEMPO V4 vs TROPOMI tropospheric NO2, 2024 averages.
  (a) TROPOMI average   (b) TEMPO 17:00-20:00 UTC average
  (c) % difference TEMPO 17-20 UTC vs TROPOMI   (d) % difference TEMPO all scans vs TROPOMI
Also prints the regional numbers used in Section 3.2 and the Conclusions.

Edit SETTINGS, then run. The TROPOMI average is slow, so it is saved to a netCDF file
the first time and read back on later runs (delete that file to recompute).
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from mpl_toolkits.basemap import Basemap, maskoceans

plt.rcParams["font.family"] = "Arial"

# ============================== SETTINGS ==============================
TEMPO_DIR = '/Users/nfedkin_1/Documents/scripts_satdata/satellite_TEMPO/TEMPO_averages/'           # <- folder with the TEMPO average files
TEMPO_1720_FILE = 'TEMPO_V4_2024_1700_2100_average.nc'                       # <- your 17-20 UTC file name
TEMPO_ALL_FILE = 'TEMPO_V4_2024_allscans_average.nc'
TEMPO_IN_DU = True        # True if NO2_average is in DU; False if in molecules cm-2

TROPOMI_DIR = '/Users/nfedkin_1/Documents/scripts_satdata/satellite/TROPOMI/All2024/'
TROPOMI_PATTERN = '*.nc4'
TROPOMI_QA_MIN = 0.75
TROPOMI_CACHE = 'TROPOMI_2024_average_on_TEMPO_grid.nc'

TARGETS_CSV = '/Users/nfedkin_1/Documents/BOEM/emissions/SCOAPE2_GCAS_Targets.csv'

# map / analysis domain
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 26.8, 30.5, -94.0, -87.5

# regions for the numbers in the text
SOURCE_RADIUS_KM = 10     # "offshore sources": ocean pixels within this distance of a GCAS target
BACKGROUND_MIN_KM = 30    # "offshore background": ocean pixels farther than this from every target
COAST_BUFFER_DEG = 0.15   # drop ocean pixels this close to land from both offshore groups (coastal mixing)
NEW_ORLEANS = (29.95, -90.07, 25)   # lat, lon, radius km for the urban example
FIG_HEIGHT = 10.5         # inches; lower it to pull the rows closer (maps keep their shape)
NO2_VMAX = 0.06          # color scale maximum for panels (a) and (b), DU
OUTFILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Fig5_TEMPOV4_TROPOMI.png'
# =====================================================================

DU_TO_MOLEC = 2.687e16
MOLM2_TO_DU = 2241.15


def read_tempo(path):
    d = nc.Dataset(path)
    no2 = np.asarray(d['NO2_average'][:], dtype=float)
    lat = np.asarray(d['latitude'][:], dtype=float)
    lon = np.asarray(d['longitude'][:], dtype=float)
    d.close()
    if not TEMPO_IN_DU:
        no2 = no2 / DU_TO_MOLEC
    no2[no2 == 0] = np.nan
    return lat, lon, no2


def crop(lat, lon, field):
    i = (lat >= LAT_MIN - 0.1) & (lat <= LAT_MAX + 0.1)
    j = (lon >= LON_MIN - 0.1) & (lon <= LON_MAX + 0.1)
    return lat[i], lon[j], field[np.ix_(i, j)]


def tropomi_average_on_grid(lat_t, lon_t):
    """Average TROPOMI L2 tropospheric NO2 (DU) onto the TEMPO grid, orbit by orbit, linear interpolation."""
    files = sorted(glob.glob(os.path.join(TROPOMI_DIR, TROPOMI_PATTERN)))
    lon2d, lat2d = np.meshgrid(lon_t, lat_t)
    ssum = np.zeros(lon2d.shape)
    count = np.zeros(lon2d.shape)
    for n, f in enumerate(files):
        try:
            d = nc.Dataset(f)
            no2 = np.asarray(d['PRODUCT/nitrogendioxide_tropospheric_column'][0], dtype=float)
            lat = np.asarray(d['PRODUCT/latitude'][0], dtype=float)
            lon = np.asarray(d['PRODUCT/longitude'][0], dtype=float)
            qa = np.asarray(d['PRODUCT/qa_value'][0], dtype=float)
            d.close()
        except Exception as e:
            print('skipped', os.path.basename(f), e)
            continue
        no2[(qa < TROPOMI_QA_MIN) | (np.abs(no2) > 1e30)] = np.nan
        # keep only pixels near the domain: much faster, and avoids interpolating across the whole orbit
        near = (lat > LAT_MIN - 0.5) & (lat < LAT_MAX + 0.5) & (lon > LON_MIN - 0.5) & (lon < LON_MAX + 0.5) \
            & (np.abs(lat) < 90) & (np.abs(lon) < 180)
        if near.sum() < 10:
            continue
        g = griddata(np.c_[lon[near], lat[near]], no2[near] * MOLM2_TO_DU, (lon2d, lat2d), method='linear')
        ok = np.isfinite(g)
        ssum[ok] += g[ok]
        count[ok] += 1
        if n % 50 == 0:
            print(f'TROPOMI {n}/{len(files)}')
    avg = np.where(count > 0, ssum / np.maximum(count, 1), np.nan)
    return avg, count


def load_or_make_tropomi(lat_t, lon_t):
    if os.path.exists(TROPOMI_CACHE):
        d = nc.Dataset(TROPOMI_CACHE)
        avg = np.asarray(d['NO2_average'][:], dtype=float)
        same = np.allclose(d['latitude'][:], lat_t) and np.allclose(d['longitude'][:], lon_t)
        d.close()
        if same:
            print('read TROPOMI average from', TROPOMI_CACHE)
            return avg
        print('cached TROPOMI grid differs from TEMPO grid; recomputing')
    avg, count = tropomi_average_on_grid(lat_t, lon_t)
    d = nc.Dataset(TROPOMI_CACHE, 'w')
    d.createDimension('lat', len(lat_t)); d.createDimension('lon', len(lon_t))
    d.createVariable('latitude', 'f8', ('lat',))[:] = lat_t
    d.createVariable('longitude', 'f8', ('lon',))[:] = lon_t
    v = d.createVariable('NO2_average', 'f8', ('lat', 'lon')); v[:] = avg; v.units = 'DU'
    d.createVariable('n_orbits', 'f8', ('lat', 'lon'))[:] = count
    d.close()
    return avg


def dist_km(lat2d, lon2d, plat, plon):
    """Distance from every grid cell to the nearest of the points (plat, plon)."""
    best = np.full(lat2d.shape, np.inf)
    for a, b in zip(plat, plon):
        dy = (lat2d - a) * 111.0
        dx = (lon2d - b) * 111.0 * np.cos(np.radians(a))
        best = np.minimum(best, np.hypot(dx, dy))
    return best


def region_masks(lat_t, lon_t, tlat, tlon):
    lon2d, lat2d = np.meshgrid(lon_t, lat_t)
    ones = np.ones(lat2d.shape)
    # maskoceans masks the ocean points, so its mask is True over water
    ocean = np.ma.getmaskarray(maskoceans(lon2d, lat2d, ones, inlands=False, resolution='i'))
    land = ~ocean
    # ocean pixels well away from the coast
    near_land = np.zeros_like(land)
    k = int(round(COAST_BUFFER_DEG / abs(lat_t[1] - lat_t[0])))
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            near_land |= np.roll(np.roll(land, di, 0), dj, 1)
    open_ocean = ocean & ~near_land
    d_t = dist_km(lat2d, lon2d, tlat, tlon)
    d_no = dist_km(lat2d, lon2d, [NEW_ORLEANS[0]], [NEW_ORLEANS[1]])
    inside = (lat2d >= LAT_MIN) & (lat2d <= LAT_MAX) & (lon2d >= LON_MIN) & (lon2d <= LON_MAX)
    return {
        'offshore background': open_ocean & (d_t > BACKGROUND_MIN_KM) & inside,
        'offshore sources': open_ocean & (d_t <= SOURCE_RADIUS_KM) & inside,
        'all land': land & inside,
        'New Orleans': land & (d_no <= NEW_ORLEANS[2]),
    }


def region_table(masks, fields):
    rows = []
    for name, m in masks.items():
        r = {'region': name, 'N pixels': int(m.sum())}
        for label, pd_ in fields.items():
            v = pd_[m & np.isfinite(pd_)]
            r[f'{label} median %'] = round(np.median(v), 1) if v.size else np.nan
            r[f'{label} IQR %'] = f'{np.percentile(v, 25):.0f} to {np.percentile(v, 75):.0f}' if v.size else ''
        rows.append(r)
    return pd.DataFrame(rows).set_index('region')


def draw(ax, lon_t, lat_t, field, cmap, vmin, vmax, label, title, tlat, tlon, panel=''):
    m = Basemap(projection='cyl', resolution='i', llcrnrlat=LAT_MIN, urcrnrlat=LAT_MAX,
                llcrnrlon=LON_MIN, urcrnrlon=LON_MAX, ax=ax)
    m.drawcoastlines(linewidth=1.0, color='black'); m.drawstates(color='black'); m.drawcountries()
    m.drawparallels(np.arange(-90, 90, 1), labels=[1, 0, 0, 0], fontsize=11)
    m.drawmeridians(np.arange(-180, 180, 1), labels=[0, 0, 0, 1], fontsize=11)
    lon2d, lat2d = np.meshgrid(lon_t, lat_t)
    pc = m.pcolormesh(lon2d, lat2d, np.ma.masked_invalid(field), cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    m.scatter(tlon, tlat, s=14, alpha=0.7, facecolors='none', edgecolors='white' if 'seismic' in str(cmap) else 'black')
    cb = m.colorbar(pc, location='bottom', pad='12%')
    cb.set_label(label, fontsize=12); cb.ax.tick_params(labelsize=11)
    ax.set_title(title, fontsize=13)
    if panel:
        # panel letter outside the map, above its top left corner
        ax.text(-0.06, 1.12, panel, transform=ax.transAxes, fontsize=20, fontweight='bold', va='top', ha='left')


# ============================== RUN ===================================
lat_t, lon_t, tempo_1720 = crop(*read_tempo(os.path.join(TEMPO_DIR, TEMPO_1720_FILE)))
lat_a, lon_a, tempo_all = crop(*read_tempo(os.path.join(TEMPO_DIR, TEMPO_ALL_FILE)))
assert np.allclose(lat_t, lat_a) and np.allclose(lon_t, lon_a), 'the two TEMPO files are on different grids'

tropomi = load_or_make_tropomi(lat_t, lon_t)

pd_1720 = (tempo_1720 - tropomi) / tropomi * 100
pd_all = (tempo_all - tropomi) / tropomi * 100
for f in (pd_1720, pd_all):
    f[~np.isfinite(f) | (tropomi <= 0)] = np.nan

targets = pd.read_csv(TARGETS_CSV)
tlat, tlon = targets['Lat'].values, targets['Lon'].values

masks = region_masks(lat_t, lon_t, tlat, tlon)
table = region_table(masks, {'17-20 UTC': pd_1720, 'all scans': pd_all})
pd.set_option('display.width', 200)
print('\nTEMPO V4 minus TROPOMI, percent of TROPOMI (median and interquartile range of grid cells):')
print(table.to_string())
table.to_csv(OUTFILE.replace('.png', '_regions.csv'))

hi = 0.06

fig, axes = plt.subplots(2, 2, figsize=(14, FIG_HEIGHT))
draw(axes[0, 0], lon_t, lat_t, tropomi, 'jet', 0.02, NO2_VMAX, 'TrC NO$_2$ (DU)', 'TROPOMI TrC $NO_2$ Average - 2024', tlat, tlon, '(a)')
draw(axes[0, 1], lon_t, lat_t, tempo_1720, 'jet', 0.02, NO2_VMAX, 'TrC NO$_2$ (DU)',
     'TEMPO V4 TrC $NO_2$ Average - 2024, 17:00–20:00 UTC', tlat, tlon, '(b)')
draw(axes[1, 0], lon_t, lat_t, pd_1720, 'seismic', -40, 40, 'Percent difference (%)',
     'TEMPO 17:00–20:00 UTC vs TROPOMI', tlat, tlon, '(c)')
draw(axes[1, 1], lon_t, lat_t, pd_all, 'seismic', -40, 40, 'Percent difference (%)',
     'TEMPO all scans vs TROPOMI', tlat, tlon, '(d)')
# fig.subplots_adjust(left=0.05, right=0.97, top=0.96, bottom=0.04, wspace=0.12, hspace=ROW_SPACE)
fig.savefig(OUTFILE, dpi=250)
plt.show()
