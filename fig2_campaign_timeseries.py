"""
Figure 2: NO2 time series during the two ship campaigns.
  (a) SCOAPE-II, June 2-13, 2024   (b) SCOAPE, May 10-18, 2019
In-situ NO2 (left axis, ppb; plume-flagged minutes removed) with Pandora and satellite total
column NO2 (right axis, DU). Saves one file per panel.

Edit SETTINGS, then run. Data: SCOAPE and SCOAPE-II R/V Point Sur files from the NASA Langley
archive (see Open Research). The satellite values along the ship track are read from text files
or listed below.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.rcParams['font.family'] = 'Arial'
plt.rcParams.update({'axes.titlesize': 14, 'axes.labelsize': 14, 'xtick.labelsize': 13,
                     'ytick.labelsize': 13, 'legend.fontsize': 12})

# ============================== SETTINGS ==============================
DATA = '/Users/nfedkin_1/Documents/'
OUT = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_Data/2026_plots/Paper_figures_2026/'

# (a) SCOAPE-II
S2_INSITU = DATA + 'scripts_satdata/SCOAPE-II-InSitu-O3-NO2-Piccaro_WX_20240602_RA_thru20240613_v4.ict'
S2_INSITU_SKIPROWS = 61
S2_PANDORA = DATA + 'BOEM/SCOAPE-II_Data/Pandora/SCOAPE_pandora_full.csv'
S2_PANDORA_ATMVAR_MAX = 50          # Pandora points with atmospheric variability above this are removed
S2_TEMPO = DATA + 'scripts_satdata/satellite/tempov4_scoape2_ship.txt'
S2_TEMPO_MIN = 0.075                # DU; lower TEMPO values are removed
S2_START, S2_END = '2024-06-02 00:30:00', '2024-06-13 18:00:00'
# TROPOMI and OMI along the ship track: (day of year 2024, DU)
S2_TROPOMI = [(155.7805, 0.12307476), (156.7673, 0.12777919), (157.75409, 0.1450954), (158.74090, 0.13036452),
              (159.7982, 0.14743266), (160.785, 0.15037805), (161.77181712962962, np.nan), (162.7586, 0.12824269),
              (163.74543, 0.14289539), (164.8027, 0.14090239)]
S2_OMI = [(155.7908, 0.14727), (156.8, np.nan), (157.8489, 0.1281), (158.809, 0.13555), (158.9, np.nan),
          (159.838, 0.152014), (160.7985, 0.115), (161.8275, 0.13953), (162.787, 0.10705), (163.8168, np.nan),
          (164.7772, 0.13818187)]
S2_OUT = OUT + 'Fig2a_SCOAPE2_timeseries.jpg'

# (b) SCOAPE
S1_INSITU = DATA + 'BOEM/SCOAPE-II_Data/In_situ/scoape-InSituMetChem_RV-POINT-SUR_20190509_R0_thru20190518.ict'
S1_INSITU_SKIPROWS = 69
S1_PANDORA = DATA + 'BOEM/SCOAPE-II_Data/Pandora/scoape-NO2-P66-RVPointSur_Pandora_20190509_R0_thru20190518.ict'
S1_PANDORA_SKIPROWS = 48
S1_TROPOMI = DATA + 'scripts_satdata/satellite/tropomi_scoapeI.txt'
S1_OMI = DATA + 'scripts_satdata/satellite/omi_scoapeI.txt'
S1_START, S1_END = '2019-05-09 00:30:00', '2019-05-18 18:00:00'
S1_OUT = OUT + 'Fig2b_SCOAPE1_timeseries.jpg'
# =====================================================================

FILL = -99999


def from_doy(year, doy):
    """Day of year (1 = Jan 1 00:00), possibly fractional, to datetimes."""
    return pd.Timestamp(f'{year}-01-01') + pd.to_timedelta(np.asarray(doy, dtype=float) - 1, unit='D')


def read_ict(path, skiprows):
    d = pd.read_csv(path, sep=',', skiprows=skiprows, header=0)
    d.columns = d.columns.str.strip()
    return d


def insitu_no2(path, skiprows, year, start, end):
    d = read_ict(path, skiprows)
    d.index = from_doy(year, d['DOY_UTC'])
    d = d.sort_index().loc[start:end]
    no2 = d['NO2_ppbv'].astype(float).copy()
    no2[(d['Plume_flag_1'] == 1) | (d['Plume_flag_2'] == 1)] = np.nan
    no2[no2 == FILL] = np.nan
    return no2


def satellite_txt(path, column):
    s = pd.read_csv(path, header=0)
    return pd.Series(s[column].values, index=pd.to_datetime(s['Datetime']))


def doy_pairs(year, pairs):
    doy, val = zip(*pairs)
    return pd.Series(val, index=from_doy(year, doy))


def plot(no2, pandora, sats, title, legend_loc, outfile):
    """sats: list of (series, label, plot style kwargs)."""
    fig, ax1 = plt.subplots(figsize=(17, 5))
    ax1.set_xlabel('Date (UTC)')
    ax1.set_ylabel('In-situ NO$_2$ (ppb)')
    ax1.set_title(title)
    lines = ax1.plot(no2.index, no2, 'bo', markersize=2, label='In-Situ')

    ax2 = ax1.twinx()
    ax2.set_ylabel('NO$_2$ Total Column (DU)')
    lines += ax2.plot(pandora.index, pandora, 'ko', markersize=2, label='Pandora')
    for s, label, style in sats:
        lines += ax2.plot(s.index, s, linestyle='None', markersize=8, markeredgecolor='black', label=label, **style)

    ax1.set_ylim(0, 25)
    ax2.set_ylim(0.05, 0.30)
    ax1.set_xlim(no2.index.min(), no2.index.max())
    ax1.grid()
    ax1.legend(lines, [l.get_label() for l in lines], loc=legend_loc)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    fig.tight_layout()
    fig.savefig(outfile, dpi=250)
    plt.show()


# ------------------------------ (a) SCOAPE-II ------------------------------
no2 = insitu_no2(S2_INSITU, S2_INSITU_SKIPROWS, 2024, S2_START, S2_END)

p = pd.read_csv(S2_PANDORA, header=0)
pandora = pd.Series((p['NO2_col'] * 2242).values,                      # mol m-2 to DU
                    index=pd.Timestamp('2000-01-01') + pd.to_timedelta(p['Days'], unit='D'))
pandora[p['atm_var'].values > S2_PANDORA_ATMVAR_MAX] = np.nan

tempo = satellite_txt(S2_TEMPO, 'TEMPO_NO2_TC')
tempo[tempo < S2_TEMPO_MIN] = np.nan

plot(no2, pandora,
     [(tempo, 'TEMPO V4', dict(marker='^', color='lime')),
      (doy_pairs(2024, S2_TROPOMI), 'TROPOMI', dict(marker='^', color='r')),
      (doy_pairs(2024, S2_OMI), 'OMI', dict(marker='^', color='y'))],
     'SCOAPE-II NO$_2$ Time Series (In-Situ, Pandora, and TEMPO)', 'upper left', S2_OUT)

# ------------------------------ (b) SCOAPE ------------------------------
no2 = insitu_no2(S1_INSITU, S1_INSITU_SKIPROWS, 2019, S1_START, S1_END)

p = read_ict(S1_PANDORA, S1_PANDORA_SKIPROWS)
pandora = pd.Series(p['NO2_total_vertical_column'].values,             # Datetime = days since 2000-01-01
                    index=pd.Timestamp('2000-01-01') + pd.to_timedelta(p['Datetime'], unit='D'))

plot(no2, pandora,
     [(satellite_txt(S1_TROPOMI, 'TROPOMI_NO2_TC'), 'TROPOMI', dict(marker='^', color='r')),
      (satellite_txt(S1_OMI, 'OMI_NO2_TC'), 'OMI', dict(marker='^', color='y'))],
     'SCOAPE-I NO$_2$ Time Series (In-Situ, Pandora, and Satellite)', 'upper center', S1_OUT)
