# Extra GCAS vs TEMPO analyses for the R3 3.5 response.
# Run it from the folder that holds gcas_tempo_scatter_all.py.
# It re-runs that script, then adds:
#   1. Dilution: how much a GCAS plume peak drops when averaged to TEMPO pixels
#   2. Plume detection: GCAS plumes at TEMPO resolution, and whether TEMPO sees them
#   3. Averaging test: single TEMPO scans vs the average of all scans of the day
#   4. Map figure of the intermediate step: GCAS native, GCAS on TEMPO pixels, TEMPO
#
# No edits to gcas_tempo_scatter_all.py are needed; this script adds the fields it needs.
# Run it as a file (python gcas_tempo_extra.py) from the folder with the main script.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage

import os
MAIN = 'gcas_tempo_scatter_all.py'      # your main GCAS script; give the full path if it is in another folder
print('Reading', os.path.abspath(MAIN))
src = open(MAIN).read()
# add the pixel indices and scan time to each row, whether or not the main script already has them
if 'scan=str(tempo_time)' not in src:
    key = 'dt_min=dt_min[i, j]))'
    if key not in src:
        raise SystemExit('Could not find the rows.append(...) line in ' + MAIN + '. Send me that function and I will adjust this.')
    src = src.replace(key, 'dt_min=dt_min[i, j], i=int(i), j=int(j), scan=str(tempo_time)))')
exec(src)   # makes df, rows, FLIGHTS, load_gcas, load_tempo, add_segment
df_single = df.copy()
if not {'i', 'j', 'scan'} <= set(df_single.columns):
    raise SystemExit("gcas_tempo_scatter_all.py is missing the i, j and scan fields in rows.append(...) inside add_segment(); Check that MAIN points to your main script.")

# ----------------------------- settings ------------------------------
PLUME_MIN = 0.3e15     # a GCAS pixel (at TEMPO resolution) is "plume" if it is this far above the local background
PLUME_SIGMA = 3       # ... and at least this many background standard deviations above it
DETECT_SIGMA = 2       # TEMPO "sees" a plume pixel if its enhancement is above this many TEMPO noise standard deviations
MIN_PLUME_PIX = 2      # ignore single-pixel 'plumes' (usually noise)
NATIVE_PCT = 99.9      # percentile used as the "peak" of native GCAS (the true maximum is noisy)
MAP_PAD = 0.15         # degrees around the selected plume in the map figure
MAP_PLUME = ('Oct 11', 27.21, -90.85)
TEMPO_FULL = True      # True: whole TEMPO field in panel c; False: only the pixels compared with GCAS   # (flight, lat, lon) of the plume to map; None = largest detected plume
# ---------------------------------------------------------------------


def robust_std(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


# ===================== 1 and 2: dilution and plume detection =====================
plume_rows, seg_rows = [], []
for (lab, scan), seg in df_single.groupby(['label', 'scan']):
    g, t = seg['gcas'].values, seg['tempo'].values
    g_bg, g_sd = np.median(g), robust_std(g)
    thr = max(PLUME_MIN, PLUME_SIGMA * g_sd)
    is_bg = (g - g_bg) < g_sd                      # pixels with no GCAS plume
    t_bg, t_sd = np.median(t[is_bg]), robust_std(t[is_bg])   # TEMPO background and noise over clean water
    dG, dT = g - g_bg, t - t_bg

    # group neighboring plume pixels into plumes
    ni, nj = seg['i'].max() + 1, seg['j'].max() + 1
    mask = np.zeros((ni, nj), bool)
    mask[seg['i'], seg['j']] = dG > thr
    lab_arr, nplume = ndimage.label(mask, structure=np.ones((3, 3)))
    pid = lab_arr[seg['i'], seg['j']]
    for p in range(1, nplume + 1):
        k = pid == p
        if k.sum() < MIN_PLUME_PIX:
            continue
        top = np.argmax(dG[k])
        plume_rows.append(dict(
            flight=lab, scan=scan, n_pix=int(k.sum()),
            lat=float(seg['lat'].values[k][top]), lon=float(seg['lon'].values[k][top]),
            gcas_peak=g[k].max() / SCALE, gcas_bg=g_bg / SCALE,
            gcas_peak_to_bg=g[k].max() / g_bg if g_bg > 0 else np.nan,
            tempo_at_peak=t[k][top] / SCALE, tempo_bg=t_bg / SCALE,
            tempo_peak_to_bg=t[k][top] / t_bg if t_bg > 0 else np.nan,
            dG_mean=dG[k].mean() / SCALE, dT_mean=dT[k].mean() / SCALE,
            capture_pct=100 * dT[k].mean() / dG[k].mean(),       # share of the GCAS enhancement TEMPO shows
            detected=bool(dT[k].mean() > DETECT_SIGMA * t_sd / np.sqrt(k.sum())),  # mean over the plume, noise shrinks with sqrt(N)
            dt_min=float(seg['dt_min'].values[k].mean())))
    seg_rows.append(dict(flight=lab, scan=scan, N=len(seg), gcas_bg=g_bg / SCALE, gcas_sd=g_sd / SCALE,
                         tempo_bg=t_bg / SCALE, tempo_noise=t_sd / SCALE, plume_threshold=thr / SCALE,
                         n_plumes=int(sum((pid == p).sum() >= MIN_PLUME_PIX for p in range(1, nplume + 1)))))

plumes = pd.DataFrame(plume_rows)
segs = pd.DataFrame(seg_rows)
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
print('\n=== Background and TEMPO noise per segment (10^15 molecules cm-2) ===')
print(segs.round(2).to_string(index=False))
print('\n=== GCAS plumes at TEMPO resolution ===')
print(plumes.round(2).to_string(index=False))
if len(plumes):
    print(f"\nPlumes: {len(plumes)}, detected by TEMPO: {plumes['detected'].sum()} "
          f"({100 * plumes['detected'].mean():.0f}%)")
    print(f"Median share of the GCAS enhancement seen by TEMPO: {plumes['capture_pct'].median():.0f}% "
          f"(range {plumes['capture_pct'].min():.0f}% to {plumes['capture_pct'].max():.0f}%)")
    print(f"Median peak/background: GCAS {plumes['gcas_peak_to_bg'].median():.2f}, "
          f"TEMPO {plumes['tempo_peak_to_bg'].median():.2f}")
    print(f"Median TEMPO noise over clean water: {segs['tempo_noise'].median():.2f}e15; "
          f"median GCAS plume enhancement: {plumes['dG_mean'].median():.2f}e15")
plumes.to_csv('gcas_tempo_plumes.csv', index=False)
segs.to_csv('gcas_tempo_segments.csv', index=False)


# =========== 1 (cont.) native GCAS peak vs peak at TEMPO resolution, and data for the map ===========
native = {}
dil_rows = []
for f in FLIGHTS:
    if not f['tempo_files']:
        continue
    glat, glon, gno2, gtime = load_gcas(f['day'], f['a1'], f['a2'])
    native[f"Oct {f['day']}"] = (glat, glon, gno2, gtime)
    lab = f"Oct {f['day']}"
    sub = df_single[df_single['label'] == lab]
    if sub.empty:
        continue
    g_native = gno2[np.isfinite(gno2)]
    bg = np.median(g_native)
    pk_nat = np.percentile(g_native, NATIVE_PCT)
    pk_reg = np.percentile(sub['gcas'], NATIVE_PCT)
    bg_reg = np.median(sub['gcas'])
    dil_rows.append(dict(flight=lab, native_bg=bg / SCALE, native_peak=pk_nat / SCALE,
                         tempo_res_bg=bg_reg / SCALE, tempo_res_peak=pk_reg / SCALE,
                         enhancement_kept_pct=100 * (pk_reg - bg_reg) / (pk_nat - bg)))
dil = pd.DataFrame(dil_rows)
print(f'\n=== Plume dilution: GCAS {NATIVE_PCT}th percentile at native resolution vs at TEMPO pixels ===')
print(dil.round(2).to_string(index=False))


# ===================== 3: single scans vs the average of all scans =====================
# Same GCAS pixels as the single-scan comparison; only the TEMPO value changes to the
# average of all scans that day at that pixel, so the two results can be compared directly.
print('\n=== Single closest scan vs average of all scans that day (same pixels) ===')
out, avg_parts = [], []
for f in FLIGHTS:
    if not f['tempo_files']:
        continue
    lab = f"Oct {f['day']}"
    sub = df_single[df_single['label'] == lab].copy()
    if sub.empty:
        continue
    scans = [load_tempo(fn, TEMPO_OFFSET_MIN) for fn in f['tempo_files']]
    with np.errstate(all='ignore'):
        tavg = np.nanmean(np.stack([sc[2] for sc in scans]), axis=0)
    sub['tempo'] = tavg[sub['i'].values, sub['j'].values]
    sub = sub[np.isfinite(sub['tempo'])]
    avg_parts.append(sub)
    a_ = summary(df_single[df_single['label'] == lab]); b_ = summary(sub)
    out.append(dict(flight=lab, N=a_['N'], r_single=a_['r'], bias_single=a_['bias'],
                    N_avg=b_['N'], r_daily_avg=b_['r'], r_avg_lo=b_['r_lo'], r_avg_hi=b_['r_hi'], bias_daily_avg=b_['bias']))
print(pd.DataFrame(out).to_string(index=False))


# ===================== 4: map of the intermediate step =====================
# Whole flight area for one TEMPO scan, drawn as filled grid cells (no gaps).
def cells(lat_c, lon_c, val):
    """pcolormesh inputs from pixel centers on a regular grid."""
    lat_u, lon_u = np.unique(np.round(lat_c, 5)), np.unique(np.round(lon_c, 5))
    dlat = np.median(np.diff(lat_u)) if lat_u.size > 1 else 0.02
    dlon = np.median(np.diff(lon_u)) if lon_u.size > 1 else 0.02
    la = np.arange(lat_u.min(), lat_u.max() + dlat / 2, dlat)
    lo = np.arange(lon_u.min(), lon_u.max() + dlon / 2, dlon)
    grid = np.full((la.size, lo.size), np.nan)
    ii = np.rint((np.asarray(lat_c) - la[0]) / dlat).astype(int)
    jj = np.rint((np.asarray(lon_c) - lo[0]) / dlon).astype(int)
    grid[ii, jj] = val
    lae = np.r_[la - dlat / 2, la[-1] + dlat / 2]
    loe = np.r_[lo - dlon / 2, lo[-1] + dlon / 2]
    return loe, lae, grid

if len(plumes):
    if MAP_PLUME:
        cand = plumes[plumes['flight'] == MAP_PLUME[0]]
        best = cand.iloc[((cand['lat'] - MAP_PLUME[1])**2 + (cand['lon'] - MAP_PLUME[2])**2).values.argmin()]
    else:
        best = plumes[plumes['detected']].sort_values('n_pix', ascending=False).iloc[0]
    lab, scan = best['flight'], best['scan']
    seg = df_single[(df_single['label'] == lab) & (df_single['scan'] == scan)]
    pad = 0.05
    box = (seg['lon'].min() - pad, seg['lon'].max() + pad, seg['lat'].min() - pad, seg['lat'].max() + pad)

    # full TEMPO field for that scan inside the box
    f = [f for f in FLIGHTS if f"Oct {f['day']}" == lab][0]
    tsc = [load_tempo(fn, TEMPO_OFFSET_MIN) for fn in f['tempo_files']]
    tsc = [sc for sc in tsc if str(sc[3]) == scan][0]
    tlat, tlon, tno2 = np.asarray(tsc[0]), np.asarray(tsc[1]), np.asarray(tsc[2])
    ilat = (tlat >= box[2]) & (tlat <= box[3]); jlon = (tlon >= box[0]) & (tlon <= box[1])
    tbox = tno2[np.ix_(ilat, jlon)]
    LO, LA = np.meshgrid(tlon[jlon], tlat[ilat])

    glat, glon, gno2, gt = native[lab]
    glat, glon, gno2 = np.ravel(glat), np.ravel(glon), np.ravel(gno2)
    gdt = np.abs((pd.to_datetime(np.ravel(gt)) - pd.Timestamp(scan)).total_seconds().values) / 60
    inb = (glon >= box[0]) & (glon <= box[1]) & (glat >= box[2]) & (glat <= box[3]) & np.isfinite(gno2) \
        & (gdt <= MAX_DT_MIN)                     # only GCAS data used with this scan
    if not TEMPO_FULL:
        tbox = np.where(np.isin(np.round(LA, 5) * 1e6 + np.round(LO, 5), np.round(seg['lat'].values, 5) * 1e6 + np.round(seg['lon'].values, 5)), tbox, np.nan)
    vmax = np.nanpercentile(gno2[inb], 99) / SCALE

    loe, lae, gg = cells(seg['lat'].values, seg['lon'].values, seg['gcas'].values / SCALE)
    loe2, lae2, tt = cells(LA.ravel(), LO.ravel(), tbox.ravel() / SCALE)

    wide = (box[1] - box[0]) * np.cos(np.radians(np.mean(box[2:]))) / (box[3] - box[2])
    fig, ax = plt.subplots(1, 3, figsize=(3 * 4.2 * wide ** 0.5 + 1.2, 4.6 / wide ** 0.5 + 1.2),
                           sharex=True, sharey=True, constrained_layout=True)
    kw = dict(cmap='viridis', vmin=0, vmax=vmax)
    ax[0].scatter(glon[inb], glat[inb], c=gno2[inb] / SCALE, s=0.3, rasterized=True, **kw)
    ax[1].pcolormesh(loe, lae, gg, **kw)
    im = ax[2].pcolormesh(loe2, lae2, tt, **kw)
    # outline of the GCAS-covered TEMPO pixels on the TEMPO panel
    ax[2].contour(0.5 * (loe[:-1] + loe[1:]), 0.5 * (lae[:-1] + lae[1:]), np.isfinite(gg).astype(float),
                  levels=[0.5], colors='w', linewidths=0.8)
    titles = ['(a) GCAS, native resolution', '(b) GCAS averaged to TEMPO pixels',
              f'(c) TEMPO V4, {pd.Timestamp(scan):%H:%M} UTC']
    for a_, tt_ in zip(ax, titles):
        a_.set_title(tt_, fontsize=13)
        a_.set_xlim(box[0], box[1]); a_.set_ylim(box[2], box[3])
        a_.set_aspect(1 / np.cos(np.radians(np.mean(box[2:]))))
        a_.set_xlabel('Longitude (°)', fontsize=12); a_.grid(alpha=0.3)
    ax[0].set_ylabel('Latitude (°)', fontsize=12)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label('NO$_2$ (10$^{15}$ molecules cm$^{-2}$)', fontsize=12)
    fig.suptitle(f'{lab}, 2024', fontsize=14)
    fig.savefig('GCAS_TEMPO_V4_map_example.png', dpi=300)
    print(f"\nMap saved for {lab}, TEMPO scan {scan}, box {box}")