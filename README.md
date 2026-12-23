# SCOAPE2-TEMPO-NO2

Python code for the figures and numbers in:

Fedkin, N., et al. Nitrogen Dioxide from Oil and Natural Gas Platforms along the Louisiana Gulf Coast:
Observations from Satellites and the SCOAPE-II Campaign. Submitted to *Journal of Geophysical Research: Atmospheres*.

Each script has a SETTINGS block at the top with the input files, output files and the filters
used in the paper. To use, edit the paths, then run the script with `python <script>.py`.

Any remaining code for figures and obtaining the results in the study will be uploaded before publication of the paper.
## Scripts

| Script | Produces | Main inputs |
|---|---|---|
| `make_tempo_averages.py` | 2024 TEMPO averages (all scans; 17–20 UTC) used in Figure 5 | TEMPO V4 L3 files |
| `extract_cameron_satellite.py` | TEMPO V3, TEMPO V4 and TROPOMI total column NO2 at Cameron, one row per scan or overpass (text files) | TEMPO V3 and V4 L3, TROPOMI L2 |
| `fig1a_campaign_map.py` | Figure 1a | SCOAPE-II ship data, GCAS flight file, platform lists |
| `fig2_campaign_timeseries.py` | Figure 2 (a) SCOAPE-II and (b) SCOAPE | SCOAPE and SCOAPE-II ship in-situ and Pandora data, satellite values along the ship track |
| `fig3_cameron_timeseries.py` | Figure 3 (a) time series and (b) box plots; prints the hourly medians | Cameron TEMPO text file, Pandora #260 L2 file |
| `fig4_tropomi_campaign_averages.py` | Figure 4 (a) SCOAPE and (b) SCOAPE-II | TROPOMI L2 orbits for each campaign, MMA 2021 inventory |
| `fig5_tempo_tropomi.py` | Figure 5; prints the regional numbers in Section 3.2 | TEMPO averages, TROPOMI L2 for 2024 |
| `fig8_cameron_hourly_seasonal.py` | Figure 8; prints the overall Cameron statistics; writes the matched pairs used in Figure 9a | Cameron TEMPO text file, Pandora #260 L2 file |
| `fig9_diurnal.py` | Figure 9; prints the numbers in Section 3.4 | TEMPO hourly averages, matched pairs |
| `fig10_fig11_gcas_tempo_maps.py` | Figure 10 and Figure 11 panels (one file per panel) | GCAS NO2 files, TEMPO V4 L3 scans during the flights |
| `gcas_tempo_scatter_all.py` | GCAS vs TEMPO pairs on the TEMPO grid and statistics (Section 4.2, Table S2) | GCAS NO2 files, TEMPO V4 L3 scans during the flights |
| `gcas_tempo_extra.py` | Plume detection, dilution and averaging tests for Section 4.2 and Table S2 (runs `gcas_tempo_scatter_all.py` first) | as above |

## Order

1. `make_tempo_averages.py` and `extract_cameron_satellite.py` (slow; they write the files the figure scripts read)
2. `fig8_cameron_hourly_seasonal.py` before `fig9_diurnal.py`
3. The other figure scripts in any order

## Data

All data are public; see the Open Research section of the paper for citations.
TEMPO, TROPOMI and OMI: NASA Earthdata. SCOAPE and SCOAPE-II ship data and GCAS data:
NASA Langley Atmospheric Science Data Center. Pandora #260 (Cameron, LA): Pandonia Global Network
(https://downloader.pandonia-global-network.org/). MMA 2021 OCS emissions inventory: MMA (Thé et al., 2023).

## Requirements

Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
The maps use Basemap.
