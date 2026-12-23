"""
Figure 4: average TROPOMI tropospheric NO2 during each ship campaign.
  (a) SCOAPE, May 10-18, 2019   (b) SCOAPE-II, June 2-13, 2024
Each orbit (qa_value >= 0.75) is interpolated to a 0.02 degree grid and the grids are averaged.
Circles mark the 30 largest NOx emitters in the MMA 2021 inventory. Saves one file per panel.

Edit SETTINGS, then run.
"""
import os
import glob
import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from mpl_toolkits.basemap import Basemap

plt.rcParams['figure.figsize'] = (8, 6)
plt.rcParams['font.family'] = 'Arial'

# ============================== SETTINGS ==============================
CAMPAIGNS = {   # output file: (folder with the TROPOMI L2 orbits for the campaign, title)
    '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Fig4a_tropomi_scoape1_average.png':
        ('/Users/nfedkin_1/Documents/scripts_satdata/satellite/TROPOMI/SCOAPE-I/',
         'TROPOMI Tropospheric Column $NO_2$ Average - May 10-18, 2019'),
    '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Fig4b_tropomi_scoape2_average.png':
        ('/Users/nfedkin_1/Documents/scripts_satdata/satellite/TROPOMI/SCOAPE-II/',      # <- check folder
         'TROPOMI Tropospheric Column $NO_2$ Average - June 2-13, 2024'),
}
FILE_PATTERN = '*.nc'
QA_MIN = 0.75

GRID_LON, GRID_LAT, DELTA = (-100, -80), (20, 35), 0.02      # interpolation grid
MAP_LON, MAP_LAT = (-91.5, -87.5), (27, 30)                  # map extent
VMIN, VMAX = 0.02, 0.06                                      # DU

INVENTORY_CSV = '/Users/nfedkin_1/Documents/BOEM/emissions/2021_annual_facility_nox_totals.csv'
N_EMITTERS = 30
# =====================================================================

FILL = 9.9692100e+36
MOLM2_TO_DU = 2241.15


def tropomi_average(files):
    xx, yy = np.meshgrid(np.arange(*GRID_LON, DELTA), np.arange(*GRID_LAT, DELTA))
    total = np.zeros(xx.shape)
    count = np.zeros(xx.shape)
    for f in files:
        try:
            d = nc.Dataset(f)
            no2 = np.asarray(d['PRODUCT/nitrogendioxide_tropospheric_column'][:][0])
            lat = np.asarray(d['PRODUCT/latitude'][:][0])
            lon = np.asarray(d['PRODUCT/longitude'][:][0])
            qa = np.asarray(d['PRODUCT/qa_value'][:][0])
            d.close()
        except (OSError, IndexError, KeyError):
            print('could not read', f)
            continue
        no2[qa < QA_MIN] = np.nan
        no2 = no2 * MOLM2_TO_DU

        pts = np.c_[lon.flatten(), lat.flatten()]
        keep = ~np.any(pts == FILL, axis=1)
        try:
            grid = griddata(pts[keep], no2.flatten()[keep], (xx, yy), method='linear')
        except Exception:
            print('interpolation failed, skipping', f)
            continue
        ok = np.isfinite(grid)
        total[ok] += grid[ok]
        count[ok] += 1
        print('done with', os.path.basename(f))

    avg = np.full(xx.shape, np.nan)
    avg[count > 0] = total[count > 0] / count[count > 0]
    return xx, yy, avg


# largest emitters: Location strings hold the latitude at characters 10-16 and longitude at 31-38
inv = pd.read_csv(INVENTORY_CSV).sort_values(by='AnnualEmission', ascending=False)
em_lat = [float(s[10:17]) for s in inv['Location']][:N_EMITTERS]
em_lon = [float(s[31:39]) for s in inv['Location']][:N_EMITTERS]

for outfile, (folder, title) in CAMPAIGNS.items():
    xx, yy, avg = tropomi_average(sorted(glob.glob(os.path.join(folder, FILE_PATTERN))))

    plt.figure()
    m = Basemap(projection='cyl', resolution='l', llcrnrlat=MAP_LAT[0], urcrnrlat=MAP_LAT[1],
                llcrnrlon=MAP_LON[0], urcrnrlon=MAP_LON[1])
    m.drawcoastlines(linewidth=0.5)
    m.drawparallels(np.arange(-90, 90, 1), labels=[1, 0, 0, 0])
    m.drawmeridians(np.arange(-180, 180, 2), labels=[0, 0, 0, 1])
    m.drawstates()
    m.drawcountries()
    m.pcolormesh(xx, yy, avg, cmap=plt.get_cmap('jet'), vmin=VMIN, vmax=VMAX)
    cbar = m.colorbar(location='bottom', pad='10%')
    cbar.set_label('DU')
    m.scatter(em_lon, em_lat, s=20, alpha=1, facecolors='none', edgecolors='black')
    plt.title(title)
    plt.savefig(outfile, dpi=200)
    plt.show()
