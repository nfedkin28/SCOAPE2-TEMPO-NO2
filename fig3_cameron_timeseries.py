"""
Figure 3: TEMPO V4 and Pandora total column NO2 at Cameron, LA, in 2024.
  (a) time series at 12, 15, 18 and 21 UTC   (b) box plots of paired values at those hours
Saves one file per panel and prints the numbers for panel (b).

Both records are averaged in 3-hour bins starting at 00 UTC, so the 12, 15, 18 and 21 UTC
points are the means of 12-15, 15-18, 18-21 and 21-24 UTC.

Edit SETTINGS, then run. Needs tempo_TC_Aug2023_Dec2024_V4.txt from extract_cameron_satellite.py
and the Pandora #260 L2 file (rnvs3) from the Pandonia Global Network.
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

mpl.rcParams['font.sans-serif'] = 'Arial'

# ============================== SETTINGS ==============================
TEMPO_TXT = '/Users/nfedkin_1/Documents/scripts_satdata/satellite/tempo_TC_Aug2023_Dec2024_V4.txt'
PANDORA_FILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/Pandora/Pandora260s1_CameronLA_L2_rnvs3p1-8.csv'
PANDORA_NO2_COL = 38        # column with the NO2 total vertical column (mol m-2), counted from 0
PANDORA_QF_COL = 35         # column with the NO2 L2 data quality flag, counted from 0
PANDORA_QF_MAX = 2          # keep quality flags 0-2 (assured high, medium and low quality)

START, END = '2024-01-01 01:00:00', '2024-12-31 23:59:00'
HOURS = [12, 15, 18, 21]    # UTC
UTC_TO_CDT = -5             # for the labels only
PAIRED_ONLY = True          # panel (b): only hours where both instruments have data

OUT = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Paper_figures_2026/'
OUT_A = OUT + 'Fig3a_CameronTS.png'
OUT_B = OUT + 'Fig3b_Cameron_box.png'
# =====================================================================

MOLM2_PER_DU = 4.4615e-4
COLORS = {12: 'tab:blue', 15: 'tab:green', 18: 'tab:orange', 21: 'tab:red'}
COL_TEMPO, COL_PAN = 'tab:blue', 'tab:gray'

# ------------------------------ data ---------------------------------
tempo = pd.read_csv(TEMPO_TXT, header=0)
tempo['Datetime'] = pd.to_datetime(tempo['Datetime']).dt.floor('h')
tempo = tempo.set_index('Datetime').loc[START:END, 'TEMPO_NO2_TC']
tempo = tempo.resample('3h', label='left', closed='left').mean()

p = pd.read_csv(PANDORA_FILE, sep=',', header=None)
p.index = pd.to_datetime(p[0], format='%Y%m%dT%H%M%S.%fZ')
p = p.loc[START:END]
pandora = p[PANDORA_NO2_COL].astype(float)
pandora[p[PANDORA_QF_COL] > PANDORA_QF_MAX] = np.nan
pandora = pandora.resample('3h', label='left', closed='left').mean() / MOLM2_PER_DU

# ------------------------------ (a) time series ------------------------------
plt.figure(figsize=(15, 4))
for h in HOURS:
    t = tempo[tempo.index.hour == h]
    plt.plot(t.index, t, '^', color=COLORS[h], markerfacecolor='none', markersize=7)
    q = pandora[pandora.index.hour == h]
    plt.plot(q.index, q, 'o', color=COLORS[h], markerfacecolor='none', markersize=4.5)

time_handles = [plt.Line2D([0], [0], color=COLORS[h], lw=2, label=f'{h} UTC') for h in HOURS]
inst_handles = [plt.Line2D([0], [0], marker='^', color='k', linestyle='None', markerfacecolor='none',
                           markersize=8, label='TEMPO'),
                plt.Line2D([0], [0], marker='o', color='k', linestyle='None', markerfacecolor='none',
                           markersize=6, label='Pandora')]
leg1 = plt.legend(handles=time_handles, title='Overpass time', loc='upper left')
plt.gca().add_artist(leg1)
plt.legend(handles=inst_handles, title='Instrument', loc='upper right')

plt.xlim(pandora.index.min(), pandora.index.max())
plt.ylim(0.05, 0.5)
plt.ylabel(r'TC $\mathregular{NO_2}$ (DU)', fontsize=12)
plt.title(r'Pandora & TEMPO TC $\mathregular{NO_2}$ at Cameron Site', fontsize=14)
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.grid()
plt.savefig(OUT_A, dpi=250)
plt.show()

# ------------------------------ (b) box plots ------------------------------
df = pd.concat([tempo.rename('TEMPO'), pandora.rename('Pandora')], axis=1,
               join='inner' if PAIRED_ONLY else 'outer')
df = df[df.index.hour.isin(HOURS)]
if PAIRED_ONLY:
    df = df.dropna()

fig, ax = plt.subplots(figsize=(14, 4.5))
x = np.arange(len(HOURS))
w = 0.34


def boxes(data, pos, color):
    bp = ax.boxplot(data, positions=pos, widths=w, patch_artist=True, whis=(5, 95), showfliers=True,
                    flierprops=dict(marker='o', markersize=4.5, markerfacecolor=color,
                                    markeredgecolor='none', alpha=0.7),
                    medianprops=dict(color='k', lw=1.5))
    for b in bp['boxes']:
        b.set_facecolor(color)
        b.set_alpha(0.75)


boxes([df.loc[df.index.hour == h, 'Pandora'].dropna() for h in HOURS], x - w / 2 - 0.02, COL_PAN)
boxes([df.loc[df.index.hour == h, 'TEMPO'].dropna() for h in HOURS], x + w / 2 + 0.02, COL_TEMPO)

labels = []
for h in HOURS:
    sub = df[df.index.hour == h]
    n = len(sub.dropna()) if PAIRED_ONLY else int(sub['TEMPO'].notna().sum())
    labels.append(f'{h:02d}:00 UTC\n({(h + UTC_TO_CDT) % 24:02d}:00 CDT)\nN = {n}')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylim(0.05, 0.4)
ax.set_ylabel(r'TC $\mathregular{NO_2}$ (DU)', fontsize=12)
ax.set_title(r'Pandora & TEMPO TC $\mathregular{NO_2}$ at Cameron by hour', fontsize=14)
ax.tick_params(axis='y', labelsize=12)
ax.grid(axis='y', alpha=0.4)
ax.legend(handles=[Patch(facecolor=COL_PAN, alpha=0.75, label='Pandora'),
                   Patch(facecolor=COL_TEMPO, alpha=0.75, label='TEMPO')], loc='upper center', fontsize=12)
plt.tight_layout()
plt.savefig(OUT_B, dpi=250)
plt.show()

# ------------------------------ numbers for the text ------------------------------
rows = []
for h in HOURS:
    sub = df[df.index.hour == h]
    r = {'hour_UTC': h, 'N': len(sub.dropna())}
    for c in ['Pandora', 'TEMPO']:
        r[f'{c}_median'] = sub[c].median()
        r[f'{c}_q25'] = sub[c].quantile(0.25)
        r[f'{c}_q75'] = sub[c].quantile(0.75)
    r['median_diff_DU'] = r['TEMPO_median'] - r['Pandora_median']
    r['median_diff_pct'] = 100 * r['median_diff_DU'] / r['Pandora_median']
    rows.append(r)
print(pd.DataFrame(rows).set_index('hour_UTC').round(3).to_string())
