"""
GCAS vs TEMPO V4 scatter, all in one script (Reviewer 3, comment 3.5):
  1. load GCAS for each flight day and a list of TEMPO scans for that day;
     each GCAS scan line is matched to the TEMPO scan closest in time
  2. average GCAS onto the TEMPO L3 grid (degrade to TEMPO resolution)
  3. scatter plot with statistics, plus a CSV of every pair

Edit the SETTINGS block, then run.

"""

import re
import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

mpl.rcParams['font.sans-serif'] = "Arial"

# ============================== SETTINGS ==============================
GCAS_DIR = '/Users/nfedkin_1/Documents/BOEM/SCOAPE-II_data/GCAS_NO2/'
TEMPO_DIR = '/Users/nfedkin_1/Documents/scripts_satdata/satellite/SCOAPE-II/TEMPO_scoape2_flights/V4/'
DU = 2.687e16

# One entry per flight day: the GCAS rows to use (a1:a2, None = whole flight) and the
# TEMPO V4 scans to match. Each GCAS scan line goes to the TEMPO scan closest in time,
# so no GCAS data is used twice.
FLIGHTS = [
    dict(day='10', a1=None, a2=None, tempo_files=[
        'subset_TEMPO_NO2_L3_V04_20241010T155518Z_S007.nc', 'subset_TEMPO_NO2_L3_V04_20241010T165518Z_S008.nc',
        'subset_TEMPO_NO2_L3_V04_20241010T175518Z_S009.nc', 'subset_TEMPO_NO2_L3_V04_20241010T185518Z_S010.nc',
    ]),
    dict(day='11', a1=None, a2=None, tempo_files=[
        'subset_TEMPO_NO2_L3_V04_20241011T155503Z_S007.nc', 'subset_TEMPO_NO2_L3_V04_20241011T165503Z_S008.nc',
        'subset_TEMPO_NO2_L3_V04_20241011T175503Z_S009.nc', 'subset_TEMPO_NO2_L3_V04_20241011T185503Z_S010.nc',
    ]),
    dict(day='12', a1=None, a2=None, tempo_files=[
        'subset_TEMPO_NO2_L3_V04_20241012T155447Z_S007.nc', 'subset_TEMPO_NO2_L3_V04_20241012T165447Z_S008.nc',
        'subset_TEMPO_NO2_L3_V04_20241012T175447Z_S009.nc', 'subset_TEMPO_NO2_L3_V04_20241012T185447Z_S010.nc',
    ]),
    dict(day='13', a1=None, a2=None, tempo_files=[
        'subset_TEMPO_NO2_L3_V04_20241013T155433Z_S007.nc', 'subset_TEMPO_NO2_L3_V04_20241013T165433Z_S008.nc',
        'subset_TEMPO_NO2_L3_V04_20241013T175433Z_S009.nc', 'subset_TEMPO_NO2_L3_V04_20241013T185433Z_S010.nc',
    ]),
]
# Keep only offshore data at cruise altitude (drops takeoff, landing and transit over land)
BOX = dict(lat_min=27.0, lat_max=29.0, lon_min=-91.5, lon_max=-87.5)   # <- set to your offshore domain
MIN_ALT_M = 7000      # <- drop GCAS rows below this aircraft altitude (m); check the units in your file

TEMPO_OFFSET_MIN = 30  # minutes after scan start that TEMPO reaches the flight area
                       # (replace with per pixel time if your files have it
MIN_COVERAGE = 0.7     # keep TEMPO pixels at least 70% covered by GCAS pixels
MIN_GCAS_PIX = 10      # and with at least this many GCAS pixels inside
MAX_DT_MIN = 60        # drop pairs where TEMPO and GCAS are more than 60 min apart
SCALE = 1e15
COLOR_BY_DT = False    # True = color points by time difference (useful for checking, busier)           # plot in units of 10^15 molecules cm-2

# =====================================================================

rows = []


def _edges(c):
    """Cell edges from 1D cell centers (works for regular or slightly irregular grids)."""
    c = np.asarray(c, dtype=float)
    mid = (c[:-1] + c[1:]) / 2
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def add_segment(gcas_lat, gcas_lon, gcas_no2, gcas_time,
                tempo_lat, tempo_lon, tempo_no2, tempo_time, label=''):
    glat = np.ravel(gcas_lat); glon = np.ravel(gcas_lon); gno2 = np.ravel(gcas_no2)
    gtime = pd.to_datetime(np.ravel(gcas_time))
    ok = np.isfinite(glat) & np.isfinite(glon) & np.isfinite(gno2)
    glat, glon, gno2, gtime = glat[ok], glon[ok], gno2[ok], gtime[ok]
    if glat.size == 0:
        return 0

    lat_e, lon_e = _edges(tempo_lat), _edges(tempo_lon)
    # binned_statistic_2d needs increasing edges
    flip_lat = lat_e[0] > lat_e[-1]
    if flip_lat:
        lat_e = lat_e[::-1]

    mean, _, _, _ = stats.binned_statistic_2d(glat, glon, gno2, 'mean', bins=[lat_e, lon_e])
    count, _, _, _ = stats.binned_statistic_2d(glat, glon, gno2, 'count', bins=[lat_e, lon_e])
    tnum = gtime.values.astype('datetime64[s]').astype(float)
    tmean, _, _, _ = stats.binned_statistic_2d(glat, glon, tnum, 'mean', bins=[lat_e, lon_e])
    if flip_lat:
        mean, count, tmean = mean[::-1], count[::-1], tmean[::-1]

    # coverage: fraction of the TEMPO pixel area filled by GCAS pixels, estimated from pixel counts
    # (typical GCAS pixels per fully covered TEMPO pixel = 95th percentile of counts in this segment)
    full = np.nanpercentile(count[count > 0], 95) if np.any(count > 0) else np.nan
    coverage = count / full

    tempo_no2 = np.asarray(tempo_no2, dtype=float)
    t_tempo = pd.Timestamp(tempo_time).to_datetime64().astype('datetime64[s]').astype(float)
    dt_min = np.abs(tmean - t_tempo) / 60.0

    keep = (count >= MIN_GCAS_PIX) & (coverage >= MIN_COVERAGE) & np.isfinite(tempo_no2) \
        & np.isfinite(mean) & (dt_min <= MAX_DT_MIN)
    ii, jj = np.where(keep)
    for i, j in zip(ii, jj):
        rows.append(dict(label=label, lat=tempo_lat[i], lon=tempo_lon[j],
                         gcas=mean[i, j], tempo=tempo_no2[i, j],
                         n_gcas=int(count[i, j]), coverage=coverage[i, j], dt_min=dt_min[i, j],
                         i=int(i), j=int(j), scan=str(tempo_time)))
    return int(keep.sum())


def summary(df):
    s, g = df['tempo'].values, df['gcas'].values
    n = len(s)
    r = np.corrcoef(g, s)[0, 1]
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    slope, icpt = np.polyfit(g, s, 1)
    out = dict(N=n, r=round(r, 2), r_lo=round(np.tanh(z - 1.96 * se), 2), r_hi=round(np.tanh(z + 1.96 * se), 2),
               slope=round(slope, 2), intercept=round(icpt / SCALE, 2),
               bias=round(np.mean(s - g) / SCALE, 2),
               # relative bias of the means (the mean of pixel ratios blows up when GCAS is near zero)
               rel_bias_pct=round(100 * np.mean(s - g) / np.mean(g), 1))
    if 'label' in df and df['label'].nunique() > 1:
        # correlation after removing each day's mean from both instruments:
        # pixel-scale agreement only, without the day-to-day changes in background
        a = df.groupby('label')['gcas'].transform(lambda x: x - x.mean())
        b = df.groupby('label')['tempo'].transform(lambda x: x - x.mean())
        out['r_within_day'] = round(np.corrcoef(a, b)[0, 1], 2)
    return out


def make_plot(outfile='GCAS_TEMPO_regridded_scatter_final.png'):
    """One panel per flight day, each with its own statistics."""
    if not rows:
        print('No GCAS/TEMPO pairs kept: check BOX, MIN_ALT_M, TEMPO_OFFSET_MIN and MAX_DT_MIN.')
        return None
    df = pd.DataFrame(rows)
    df.to_csv(outfile.replace('.png', '.csv'), index=False)
    print('ALL DAYS (pooled, not for the figure):', summary(df))

    days = list(df.groupby('label'))
    ncol = 2 if len(days) > 1 else 1
    nrow = int(np.ceil(len(days) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.6 * nrow), squeeze=False,
                             sharex=True, sharey=True)
    # same limits in every panel, set from the data on each axis, so no point is hidden
    gv, tv = df['gcas'].values / SCALE, df['tempo'].values / SCALE
    xlo, xhi = np.floor(np.nanmin(gv) * 4) / 4 - 0.25, np.ceil(np.nanmax(gv) * 4) / 4 + 0.25
    # y range from the 0.1st to 99.9th percentile; the few points beyond it are drawn as
    # triangles on the panel edge, so they stay visible without zooming the panels out
    ylo = np.floor(np.nanpercentile(tv, 0.1) * 4) / 4 - 0.25
    yhi = np.ceil(np.nanpercentile(tv, 99.9) * 4) / 4 + 0.25
    lo, hi = min(xlo, ylo), max(xhi, yhi)
    x = np.array([lo, hi])

    for ax, (lab, sub) in zip(axes.flat, days):
        st = summary(sub)
        print(f'{lab}:', st)
        if COLOR_BY_DT:
            sc = ax.scatter(sub['gcas'] / SCALE, sub['tempo'] / SCALE, c=sub['dt_min'], cmap='viridis',
                            vmin=0, vmax=MAX_DT_MIN, s=14, edgecolor='none')
        else:
            ax.scatter(sub['gcas'] / SCALE, sub['tempo'] / SCALE, color='tab:green', s=14,
                       edgecolor='none', alpha=0.6)
        gx, ty = sub['gcas'].values / SCALE, sub['tempo'].values / SCALE
        for m, edge, mk in [(ty > yhi, yhi, '^'), (ty < ylo, ylo, 'v')]:
            if m.any():
                ax.scatter(gx[m], np.full(m.sum(), edge), marker=mk, s=40, color='tab:green',
                           edgecolor='k', lw=0.5, clip_on=False, zorder=5)
                print(f"{lab}: {m.sum()} point(s) outside the y range, drawn on the edge: "
                      + ', '.join(f'{v:.2f}' for v in ty[m]))
        ax.plot(x, x, 'k--', lw=1)
        ax.plot(x, st['slope'] * x + st['intercept'], color='tab:red', lw=1)
        ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
        ax.set_title(lab, fontsize=13)
        # statistics in the lower right, where there are no points (TEMPO low while GCAS high);
        # no box fill, so nothing is hidden
        ax.text(0.97, 0.04,
                f"N = {st['N']}\nr = {st['r']} ({st['r_lo']} to {st['r_hi']})\n"
                f"slope = {st['slope']}\nbias = {st['bias']}",
                transform=ax.transAxes, va='bottom', ha='right', fontsize=10)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.4)
    for ax in axes.flat[len(days):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.tick_params(labelbottom=True)
        ax.set_xlabel('GCAS averaged to TEMPO pixels\n(10$^{15}$ molecules cm$^{-2}$)', fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel('TEMPO V4 (10$^{15}$ molecules cm$^{-2}$)', fontsize=12)
    if COLOR_BY_DT:
        cb = fig.colorbar(sc, ax=axes.ravel().tolist())
        cb.set_label('|TEMPO time − GCAS time| (min)', fontsize=12)
    else:
        fig.tight_layout()
    fig.savefig(outfile, dpi=300)
    plt.show()
    return df


def make_single_plot(outfile='GCAS_TEMPO_V4_regridded_scatter_pooled_final.png', color_by_day=True):
    """All flights in one panel. Pooled statistics are shown, with the per-flight r in the legend."""
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    st = summary(df)
    g, t = df['gcas'] / SCALE, df['tempo'] / SCALE
    lo = np.floor(min(g.min(), np.nanpercentile(t, 0.1)) * 2) / 2 - 0.25
    hi = np.ceil(max(g.max(), np.nanpercentile(t, 99.9)) * 2) / 2 + 0.25
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']
    for k, (lab, sub) in enumerate(df.groupby('label')):
        sd = summary(sub)
        ax.scatter(sub['gcas'] / SCALE, sub['tempo'] / SCALE, s=10, edgecolor='none', alpha=0.5,
                   color=colors[k % len(colors)] if color_by_day else 'tab:green',
                   label=f"{lab} (r = {sd['r']})" if color_by_day else None)
    x = np.array([lo, hi])
    ax.plot(x, x, 'k--', lw=1)
    ax.plot(x, st['slope'] * x + st['intercept'], color='k', lw=1.2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('GCAS averaged to TEMPO pixels (10$^{15}$ molecules cm$^{-2}$)', fontsize=12)
    ax.set_ylabel('TEMPO V4 (10$^{15}$ molecules cm$^{-2}$)', fontsize=12)
    ax.grid(alpha=0.3)
    ax.text(0.97, 0.04, f"All flights: N = {st['N']}\nr = {st['r']} ({st['r_lo']} to {st['r_hi']})\n"
            f"slope = {st['slope']}\nbias = {st['bias']}", transform=ax.transAxes, ha='right', va='bottom', fontsize=10)
    if color_by_day:
        ax.legend(loc='upper left', fontsize=9, frameon=False, markerscale=2)
    fig.tight_layout()
    fig.savefig(outfile, dpi=300)
    plt.show()
    return df


# ============================== LOADING ===============================
def load_gcas(day, a1, a2):
    g = nc.Dataset(f'{GCAS_DIR}scoape2-GCAS-NO2_LaRC-B200_202410{day}_R0.nc')
    vc_below = g['no2_vertical_column_below_aircraft'][a1:a2].astype(float).filled(np.nan)
    cgf = g['cloud_glint_flag'][a1:a2]
    lat = g['lat'][a1:a2, :].astype(float).filled(np.nan)
    lon = g['lon'][a1:a2, :].astype(float).filled(np.nan)
    hours = g['time'][a1:a2].astype(float) / 3600.   # same rows as the other variables
    alt = np.asarray(g['aircraft_altitude'][a1:a2].astype(float).filled(np.nan))
    g.close()

    n0 = np.isfinite(vc_below).sum()
    vc_below[cgf == 1] = np.nan
    n1 = np.isfinite(vc_below).sum()
    # offshore box and cruise altitude
    out = (lat < BOX['lat_min']) | (lat > BOX['lat_max']) | (lon < BOX['lon_min']) | (lon > BOX['lon_max'])
    vc_below[out] = np.nan
    low = ~(alt >= MIN_ALT_M)
    if alt.ndim == 1:
        vc_below[low, :] = np.nan
    else:
        vc_below[low] = np.nan
    n3 = np.isfinite(vc_below).sum()
    print(f"Oct {day} GCAS pixels: {n0} valid, {n1} after cloud/glint flag, {n3} after box and altitude "
          f"(lat {np.nanmin(lat):.2f} to {np.nanmax(lat):.2f}, lon {np.nanmin(lon):.2f} to {np.nanmax(lon):.2f}, "
          f"altitude {np.nanmin(alt):.0f} to {np.nanmax(alt):.0f})")
    # time is one value per scan row; repeat it across the cross-track pixels
    t = pd.Timestamp(f'2024-10-{day}') + pd.to_timedelta(np.asarray(hours), unit='h')
    time2d = np.repeat(t.values[:, None], lat.shape[1], axis=1)
    return lat, lon, vc_below, time2d


def load_tempo(fname, offset_min):
    t = nc.Dataset(TEMPO_DIR + fname)
    trop = np.squeeze(t['vertical_column_troposphere'][:].astype(float).filled(np.nan)) * DU
    cf = np.squeeze(t['cloud_fraction'][:].astype(float).filled(np.nan))
    qa = np.squeeze(t['main_data_quality_flag'][:]) if 'main_data_quality_flag' in t.variables else None
    lat = np.asarray(t['latitude'][:]); lon = np.asarray(t['longitude'][:])
    t.close()

    trop[~(cf <= 0.15)] = np.nan           # also removes pixels with missing cloud fraction
    if qa is not None:
        trop[np.asarray(qa) != 0] = np.nan  # V4 recommended quality flag
    stamp = re.search(r'(\d{8}T\d{6})Z', fname).group(1)
    tt = pd.to_datetime(stamp, format='%Y%m%dT%H%M%S') + pd.Timedelta(minutes=offset_min)
    return lat, lon, trop, tt



for f in FLIGHTS:
    if not f['tempo_files']:
        print(f"Oct {f['day']}: no TEMPO files listed, skipped")
        continue
    glat, glon, gno2, gtime = load_gcas(f['day'], f['a1'], f['a2'])
    if not np.isfinite(gno2).any():
        print(f"Oct {f['day']}: no GCAS pixels left after filters, skipped")
        continue
    scans = [load_tempo(fn, TEMPO_OFFSET_MIN) for fn in f['tempo_files']]
    scan_times = np.array([sc[3].to_datetime64() for sc in scans])

    # assign every GCAS scan line (row) to the closest TEMPO scan in time
    row_time = gtime[:, 0]
    dt = np.abs(row_time[:, None] - scan_times[None, :]).astype('timedelta64[s]').astype(float) / 60
    nearest = np.argmin(dt, axis=1)

    for k, (tlat, tlon, tno2, ttime) in enumerate(scans):
        use = nearest == k
        if not use.any():
            continue
        n = add_segment(glat[use], glon[use], gno2[use], gtime[use], tlat, tlon, tno2, ttime,
                        label=f"Oct {f['day']}")
        t0, t1 = pd.Timestamp(row_time[use].min()), pd.Timestamp(row_time[use].max())
        print(f"Oct {f['day']}  TEMPO {ttime:%H:%M} UTC  <- GCAS {t0:%H:%M}-{t1:%H:%M} UTC: {n} pixels kept")

df = make_plot('GCAS_TEMPO_V4_regridded_scatter.png')          # four panels, one per flight
make_single_plot('GCAS_TEMPO_V4_regridded_scatter_pooled.png')  # all flights in one panel