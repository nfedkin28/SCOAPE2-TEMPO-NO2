"""
Figure 9: diurnal cycles, Aug 2023 - Dec 2024. One sampling method per panel:
  (a) TC NO2 at Cameron, matched TEMPO/Pandora pairs (same pairs as Figures 7 and 8)
  (b) TrC NO2 at Cameron, matched TEMPO/Pandora MAX-DOAS pairs
  (c) TEMPO TrC NO2 hourly climatology at Cameron and three offshore platforms (TEMPO only)
  (d) map of the four locations (replaces the small inset; Reviewer 2 asked for a larger one)
Prints every number used in Section 3.4.

Edit SETTINGS, then run.
"""
import re
import glob
import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap

plt.rcParams['font.family'] = 'Arial'

# ============================== SETTINGS ==============================
# TEMPO V4 hourly average files (one file per UTC hour), Aug 2023 - Dec 2024
TEMPO_HOURLY_GLOB = '/Users/nfedkin_1/Documents/scripts_satdata/satellite_TEMPO/TEMPO_averages/hourly_V4/*24.nc'  # <- V4 files
TEMPO_TRC_VAR = 'tropNO2_average'  # <- tropospheric column variable
TEMPO_IN_DU = True

HOURS = list(range(12, 24))       # UTC hours shown

# Matched pairs, CSV files with columns: time (UTC), tempo, pandora (DU)
#   (a) total column pairs, saved from the Figure 8 script, e.g.
#   pd.DataFrame({'time': tempofile_V4['Datetime'].values[mask], 'tempo': sat_clean, 'pandora': pand_clean}).to_csv('cameron_pairs_TC_V4.csv', index=False)
#   (b) tropospheric column pairs (TEMPO TrC vs Pandora MAX-DOAS), same format
TC_PAIRS_CSV = 'cameron_pairs_V4.csv'
TRC_PAIRS_CSV = 'cameron_pairs_V4_trc.csv'
MIN_PAIRS = 20                    # hours with fewer pairs are left out of (a) and (b)

SITES = {   # name: (lon, lat, color, marker, linestyle)
    'Cameron, LA':        (-93.1072, 29.7881, 'red',     'o', '-'),
    'Platform 22052-1':   (-90.9609, 28.9538, 'magenta', '^', '--'),
    'Mars/Olympus':       (-89.22,   28.15,   'blue',    'D', '-.'),
    'Atlantis':           (-90.0269, 27.1954, 'green',   's', ':'),
}

OUTFILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Paper_figures_2026/Revised_Figures/Fig9_diurnal_V4.png'
# =====================================================================


def hour_from_name(fname):
    """Hour from names like ..._2200_... or ...T22...; edit if your file names differ."""
    m = re.search(r'_(\d{2})00_', fname) or re.search(r'T(\d{2})\d{2}', fname)
    return int(m.group(1)) if m else None


def tempo_hourly(var):
    files = sorted(glob.glob(TEMPO_HOURLY_GLOB))
    out = {name: pd.Series(np.nan, index=HOURS) for name in SITES}
    for f in files:
        h = hour_from_name(f)
        if h not in HOURS:
            continue
        d = nc.Dataset(f)
        field = np.squeeze(np.ma.filled(np.ma.asarray(d[var][:], dtype=float), np.nan))
        lats = np.asarray(d['latitude'][:], dtype=float)
        lons = np.asarray(d['longitude'][:], dtype=float)
        d.close()
        if not TEMPO_IN_DU:
            field = field / 2.687e16
        for name, (lon, lat, *_) in SITES.items():
            i, j = np.abs(lats - lat).argmin(), np.abs(lons - lon).argmin()   # nearest grid cell
            out[name][h] = field[i, j]
    return out


# ------------------------------ data ---------------------------------
def paired_hourly(path):
    p = pd.read_csv(path, parse_dates=['time'])
    g = p.groupby(p['time'].dt.hour)
    out = pd.DataFrame({'pandora': g['pandora'].mean(), 'tempo': g['tempo'].mean(), 'N': g['pandora'].count()})
    out = out.reindex(HOURS)
    out.loc[out['N'] < MIN_PAIRS, ['pandora', 'tempo']] = np.nan
    return out, p


tc, tc_pairs = paired_hourly(TC_PAIRS_CSV)
trc, trc_pairs = paired_hourly(TRC_PAIRS_CSV)
tempo_trc = tempo_hourly(TEMPO_TRC_VAR)


# ------------------------------ numbers for Section 3.4 --------------
def report(name, h, pairs):
    print(f"\n{name}: {len(pairs)} pairs")
    print(h.round(4).to_string())
    bias = 100 * np.mean((pairs['tempo'] - pairs['pandora']) / pairs['pandora'])
    hb = (h['tempo'] - h['pandora']) / h['pandora'] * 100
    print(f"  mean percent bias over all pairs: {bias:+.1f}%  (hourly range {hb.min():+.0f}% to {hb.max():+.0f}%)")
    print(f"  diurnal amplitude (max - min of hourly means): Pandora {h['pandora'].max() - h['pandora'].min():.3f} DU, "
          f"TEMPO {h['tempo'].max() - h['tempo'].min():.3f} DU")
    print(f"  Pandora minimum at {h['pandora'].idxmin():02d} UTC, TEMPO minimum at {h['tempo'].idxmin():02d} UTC")


report('(a) TC at Cameron, matched pairs', tc, tc_pairs)
report('(b) TrC at Cameron, matched pairs', trc, trc_pairs)
print('\n(c) TEMPO TrC climatology (all valid data), DU:')
clim = pd.DataFrame(tempo_trc).round(4)
print(clim.to_string())
for name in SITES:
    s_ = tempo_trc[name]
    print(f"  {name}: daytime mean {s_.mean():.4f} DU (range {s_.min():.4f} to {s_.max():.4f})")

# ------------------------------ figure -------------------------------
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
ax_a, ax_b, ax_c, ax_d = axs.ravel()
xlabels = [f'{h:02d}\n{(h - 5) % 24:02d}' for h in HOURS]


def style(ax, letter, ylabel, title):
    ax.set_xticks(HOURS)
    ax.set_xticklabels(xlabels, fontsize=11)
    ax.set_xlim(HOURS[0] - 0.5, HOURS[-1] + 0.5)
    ax.set_xlabel('Hour (UTC, top; CDT, bottom)', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.tick_params(axis='y', labelsize=11)
    ax.grid(alpha=0.5)
    ax.text(-0.12, 1.1, letter, transform=ax.transAxes, fontsize=16, fontweight='bold')


def paired_panel(ax, h, letter, ylabel, title):
    ax.plot(HOURS, h['pandora'].values, color='black', marker='s', ms=7, lw=1.8, label='Pandora')
    ax.plot(HOURS, h['tempo'].values, color='red', marker='o', ms=7, lw=1.8, label='TEMPO V4')
    style(ax, letter, ylabel, title)
    ax.legend(fontsize=11, loc='best')


paired_panel(ax_a, tc, '(a)', 'TC NO$_2$ (DU)', 'Total column at Cameron (matched pairs)')
paired_panel(ax_b, trc, '(b)', 'TrC NO$_2$ (DU)', 'Tropospheric column at Cameron (matched pairs)')

for name, (lon, lat, col, mk, ls) in SITES.items():
    ax_c.plot(HOURS, tempo_trc[name].values, color=col, marker=mk, ms=7, lw=1.8, ls=ls, label=name)
style(ax_c, '(c)', 'TrC NO$_2$ (DU)', 'TEMPO V4 tropospheric column, all valid data')
ax_c.set_ylim(0, None)
ax_c.legend(fontsize=10, loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False)

m = Basemap(projection='cyl', resolution='i', llcrnrlat=26.6, urcrnrlat=30.4,
            llcrnrlon=-94.0, urcrnrlon=-88.3, ax=ax_d)
m.drawcoastlines(linewidth=0.8); m.drawstates(linewidth=0.5)
m.fillcontinents(color='0.9', lake_color='white')
m.drawparallels(np.arange(27, 31, 1), labels=[1, 0, 0, 0], fontsize=10)
m.drawmeridians(np.arange(-94, -88, 2), labels=[0, 0, 0, 1], fontsize=10)
for name, (lon, lat, col, mk, ls) in SITES.items():
    m.plot(lon, lat, marker=mk, color=col, markersize=11, markeredgecolor='black', linestyle='None')
    ax_d.annotate(name, (lon, lat), xytext=(6, 6), textcoords='offset points', fontsize=10)
ax_d.set_title('Locations', fontsize=13)
ax_d.text(-0.12, 1.1, '(d)', transform=ax_d.transAxes, fontsize=16, fontweight='bold')

fig.subplots_adjust(hspace=0.55, wspace=0.28)
fig.savefig(OUTFILE, dpi=250, bbox_inches='tight')
plt.show()