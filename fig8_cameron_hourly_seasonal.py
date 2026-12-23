"""
Figure 8: TEMPO V4 vs Pandora total column NO2 at Cameron, LA, Aug 2023 - Dec 2024, by hour and season.
  (a) mean percent bias by hour   (b) correlation by hour
  (c) mean percent bias by season (d) correlation by season

Each TEMPO scan is paired with the mean Pandora value within +/-15 minutes of the scan time.
Also prints the overall statistics for these pairs (Figure 7a and Section 3.3) and saves the
pairs to cameron_pairs_TC_V4.csv, which fig9_diurnal.py reads for Figure 9a.

Edit SETTINGS, then run. Needs tempo_TC_Aug2023_Dec2024_V4.txt from extract_cameron_satellite.py
and the Pandora #260 L2 file (rnvs3) from the Pandonia Global Network.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

# ============================== SETTINGS ==============================
TEMPO_TXT = 'tempo_TC_Aug2023_Dec2024_V4.txt'
PANDORA_FILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/Pandora/Pandora260s1_CameronLA_L2_rnvs3p1-8.csv'
PANDORA_NO2_COL = 38        # NO2 total vertical column (mol m-2), counted from 0
PANDORA_QF_COL = 35         # NO2 L2 data quality flag, counted from 0
PANDORA_QF_MAX = 2          # keep quality flags 0-2 (assured high, medium and low quality)

START, END = '2023-08-01 00:00:00', '2024-12-31 23:59:00'
WINDOW_MIN = 15             # Pandora values within +/- this many minutes of the scan are averaged
MIN_N_HOUR = 11             # hours with fewer pairs are not shown
MIN_N_SEASON = 10           # seasons with fewer pairs are not shown

PAIRS_CSV = 'cameron_pairs_TC_V4.csv'
OUTFILE = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Paper_figures_2026/Revised_Figures/Fig8_hourly_seasonal_bias_R.png'
# =====================================================================

MOLM2_PER_DU = 4.4615e-4

# ------------------------------ data and pairs ------------------------------
tempo = pd.read_csv(TEMPO_TXT, header=0)
tempo['Datetime'] = pd.to_datetime(tempo['Datetime'])

p = pd.read_csv(PANDORA_FILE, sep=',', header=None)
p.index = pd.to_datetime(p[0], format='%Y%m%dT%H%M%S.%fZ')
p = p.loc[START:END]
pandora = p[PANDORA_NO2_COL].astype(float)
pandora[p[PANDORA_QF_COL] > PANDORA_QF_MAX] = np.nan
pandora = pandora / MOLM2_PER_DU


def match(pandora, times, minutes):
    w = pd.Timedelta(minutes=minutes)
    return np.array([pandora[(pandora.index >= t - w) & (pandora.index <= t + w)].mean() for t in times])


tempo['pandora'] = match(pandora, tempo['Datetime'], WINDOW_MIN)
pairs = tempo.dropna(subset=['TEMPO_NO2_TC', 'pandora'])
pairs = pairs.rename(columns={'Datetime': 'time', 'TEMPO_NO2_TC': 'tempo'})[['time', 'tempo', 'pandora']]
pairs.to_csv(PAIRS_CSV, index=False)

sat, pan = pairs['tempo'].values, pairs['pandora'].values
hours, months = pairs['time'].dt.hour.values, pairs['time'].dt.month.values

# ------------------------------ overall statistics ------------------------------
fit = linregress(sat, pan)
print(f'N = {len(sat)}')
print(f'r = {np.corrcoef(sat, pan)[0, 1]:.3f}')
print(f'fit: Pandora = {fit.slope:.3f} * TEMPO + {fit.intercept:.3f}')
print(f'mean bias = {np.mean(sat - pan):.3e} DU, {np.mean((sat - pan) / pan) * 100:.2f} %')
print(f'mean absolute bias = {np.mean(np.abs(sat - pan)):.3e} DU, MAPD = {np.mean(np.abs(sat - pan) / pan) * 100:.2f} %')


# ------------------------------ by hour and season ------------------------------
def group_stats(groups, keys, min_n):
    bias, r, n = [], [], []
    for k in keys:
        w = groups == k
        n.append(int(w.sum()))
        if w.sum() >= min_n:
            r.append(np.corrcoef(sat[w], pan[w])[0, 1])
            bias.append(np.mean((sat[w] - pan[w]) / pan[w] * 100))
        else:
            r.append(np.nan)
            bias.append(np.nan)
    return bias, r, n


valid_hours = list(range(11, 24)) + [0]
b_h, r_h, n_h = group_stats(hours, valid_hours, MIN_N_HOUR)
keep = [i for i, v in enumerate(b_h) if np.isfinite(v)]          # drop hours with no data
hrs = [valid_hours[i] for i in keep]
b_h, r_h, n_h = [b_h[i] for i in keep], [r_h[i] for i in keep], [n_h[i] for i in keep]

season_of_month = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
seasons = np.array([season_of_month[m] for m in months])
b_s, r_s, n_s = group_stats(seasons, range(4), MIN_N_SEASON)

print(pd.DataFrame({'hour_UTC': hrs, 'N': n_h, 'bias_pct': b_h, 'r': r_h}).round(3).to_string(index=False))
print(pd.DataFrame({'season': ['DJF', 'MAM', 'JJA', 'SON'], 'N': n_s, 'bias_pct': b_s, 'r': r_s}).round(3).to_string(index=False))

# ------------------------------ figure ------------------------------
xh, xs = np.arange(len(hrs)), np.arange(4)
hour_labels = [f'{h:02d}\n{(h - 5) % 24:02d}' for h in hrs]   # UTC on top, CDT below
all_b = np.r_[b_h, b_s]
bias_lim = (min(0, np.nanmin(all_b)) - 1.5, np.nanmax(all_b) + 1.5)
r_lim = (0, 0.8)


def label_n(ax, x, heights, counts):
    for i, (v, n) in enumerate(zip(heights, counts)):
        if np.isfinite(v):
            ax.text(x[i], v, str(n), ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)


def panel(ax, x, values, counts, color, letter, title, ylabel, ylim, xlabel, ticklabels, width=0.8, zero=False):
    ax.bar(x, values, color=color, width=width)
    if zero:
        ax.axhline(0, color='k', lw=0.8)
    label_n(ax, x, values, counts)
    ax.set_xticks(x)
    ax.set_xticklabels(ticklabels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_ylim(ylim)
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontsize=14, fontweight='bold')


hour_x = 'Hour (UTC, top; CDT, bottom)'
seasons_lbl = ['DJF', 'MAM', 'JJA', 'SON']
fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
panel(axs[0, 0], xh, b_h, n_h, 'blue', '(a)', 'TEMPO bias by hour', 'Mean percent bias (%)', bias_lim,
      hour_x, hour_labels, zero=True)
panel(axs[0, 1], xh, r_h, n_h, 'orange', '(b)', 'Correlation (r) by hour', 'Correlation coefficient (r)', r_lim,
      hour_x, hour_labels)
panel(axs[1, 0], xs, b_s, n_s, 'blue', '(c)', 'TEMPO bias by season', 'Mean percent bias (%)', bias_lim,
      'Season', seasons_lbl, width=0.6, zero=True)
panel(axs[1, 1], xs, r_s, n_s, 'orange', '(d)', 'Correlation (r) by season', 'Correlation coefficient (r)', r_lim,
      'Season', seasons_lbl, width=0.6)
fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.08, hspace=0.45, wspace=0.25)
plt.savefig(OUTFILE, dpi=250, bbox_inches='tight')
plt.show()
