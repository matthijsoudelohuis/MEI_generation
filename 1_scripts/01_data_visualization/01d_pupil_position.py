"""
Pupil position (eye movements) during the natural images (IM), as the eye-movement analyses of the rf-geometry
repo (11a_run_eye_trials, 11b_ana_eye_stimulus) for the gratings.
Questions: how much does the eye move in response to an image (and is that image-specific), are saccades triggered
by image onset, and how is the pupil position distributed in x and y?

Pupil x, y are in camera pixels (face camera, one eye); how x / y map onto nasal-temporal / up-down is not stored
with the data. Images are on for ~0.76 s, every ~1.38 s.

Part 1 (run, cached): per session with pupil tracking, pupil x, y, area and running speed per trial on a common
time base (T_GRID around image onset, linear interpolation; NaN where the nearest video sample is > 2 frames away),
saccades (pupil speed > median + SACC_MAD x MAD, sessions with >= 14 Hz video), and the position of every frame.
Saved to 2_pipeline/01d_pupil_position/store/<session_id>.npz (local).
Part 2 (figures, 2_pipeline/01d_pupil_position/out/):
1. Example session: pupil x, y, area around image onset (single trials and mean)
2. All sessions: mean displacement traces (x, y), pupil speed around onset, speed during the image vs before
3. Image specificity: displacement per image on the first vs the second showing (correlation across images)
4. Saccades: rate around image onset, direction distribution
5. Position distributions: x and y per session, 2D occupancy (all / still / running frames), spread x vs y
"""

#%%
from utils.paths import goto_repo_root
goto_repo_root()
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
from scipy.stats import wilcoxon
from scipy.ndimage import gaussian_filter

from utils.session_info import filter_sessions
from utils.plot_lib import panel_figsize, my_savefig, shaded_error
from utils.paths import pipeline_dir

storedir    = pipeline_dir('01d_pupil_position', 'store')
savedir     = pipeline_dir('01d_pupil_position', 'out')

T_GRID      = np.arange(-1.0, 1.5 + 1e-9, 1 / 30)   # s relative to image onset, 30 Hz
SACC_MAD    = 6         # saccade threshold: pupil speed > median + SACC_MAD * MAD (px/s), per session
SACC_MIN_FS = 14        # Hz: saccades only detected with at least this video rate
SACC_MIN_AMP = 1        # px, minimum saccade amplitude used in the figures
WIN_BASE    = (-0.25, 0)    # s, baseline before image onset
WIN_LATE    = (0.5, 0.75)   # s, end of the image presentation
WIN_RUN     = (-0.5, 0.75)  # s, running speed of a trial
RUN_THR, STILL_THR = 2, 0.5 # cm/s
STIM_DUR    = 0.75          # s
example     = 'LPE11086_2023_12_16'
overwrite   = False

#%% Helpers (from rf-geometry 11a)
def interp_masked(t_src, y_src, t_new, max_gap):
    """Linear interpolation of the finite samples of y_src onto t_new; NaN where the nearest finite sample is more
    than max_gap (s) away."""
    ok      = np.isfinite(y_src)
    ts, ys  = t_src[ok], y_src[ok]
    out     = np.interp(t_new, ts, ys, left=np.nan, right=np.nan)
    idx     = np.clip(np.searchsorted(ts, t_new), 1, len(ts) - 1)
    gap     = np.minimum(np.abs(t_new - ts[idx - 1]), np.abs(ts[idx] - t_new))
    out[gap > max_gap] = np.nan
    return out

def detect_saccades(ts, x, y, k=SACC_MAD):
    """Saccades from raw video samples: speed (px/s) between consecutive frames above median + k * MAD; consecutive
    supra-threshold intervals are merged. Returns onset time, displacement dx, dy and peak speed, and the threshold."""
    dt      = np.diff(ts)
    sp      = np.hypot(np.diff(x) / dt, np.diff(y) / dt)
    med     = np.nanmedian(sp)
    thr     = med + k * 1.4826 * np.nanmedian(np.abs(sp - med))
    above   = np.nan_to_num(sp, nan=0) > thr
    d       = np.diff(np.r_[0, above.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    out     = dict(t=ts[starts], dx=x[ends] - x[starts], dy=y[ends] - y[starts],
                   peak=np.array([np.nanmax(sp[s:e]) for s, e in zip(starts, ends)]))
    return out, thr

#%% Part 1: per-trial eye traces, saccades and frame positions per session (cached)
sessions, nSessions = filter_sessions(protocols='IM')
for ses in sessions:
    sid = ses.sessiondata['session_id'][0]
    fn  = os.path.join(storedir, sid + '.npz')
    if os.path.exists(fn) and not overwrite:
        continue
    ses.load_data(load_behaviordata=True, load_videodata=True)
    v, b, td = ses.videodata, ses.behaviordata, ses.trialdata
    if 'pupil_xpos' not in v or v['pupil_xpos'].notna().mean() < 0.5:
        print('%s: no pupil tracking, skipped' % sid)
        continue
    tv      = v['ts'].to_numpy(float)
    fs      = 1 / np.median(np.diff(tv))
    px, py  = v['pupil_xpos'].to_numpy(float), v['pupil_ypos'].to_numpy(float)
    pa      = v['pupil_area'].to_numpy(float)
    tb, rs  = b['ts'].to_numpy(float), b['runspeed'].to_numpy(float)
    onsets  = td['tOnset'].to_numpy(float)
    tt      = onsets[:, None] + T_GRID[None, :]                     # trials x time
    traces  = {k: interp_masked(tv, s, tt.ravel(), 2 / fs).reshape(tt.shape)
               for k, s in [('x', px), ('y', py), ('area', pa)]}
    traces['run'] = np.interp(tt.ravel(), tb, rs).reshape(tt.shape)
    if fs >= SACC_MIN_FS:
        sacc, thr = detect_saccades(tv, px, py)
    else:
        sacc, thr = dict(t=np.array([]), dx=np.array([]), dy=np.array([]), peak=np.array([])), np.nan
    np.savez_compressed(fn, session_id=sid, fs=fs, t_grid=T_GRID, onset=onsets,
                        image=td['ImageNumber'].to_numpy(int),
                        repetition=td.groupby('ImageNumber').cumcount().to_numpy(int),
                        x=traces['x'].astype(np.float32), y=traces['y'].astype(np.float32),
                        area=traces['area'].astype(np.float32), run=traces['run'].astype(np.float32),
                        sacc_t=sacc['t'], sacc_dx=sacc['dx'], sacc_dy=sacc['dy'], sacc_peak=sacc['peak'], sacc_thr=thr,
                        frame_ts=tv, frame_x=px.astype(np.float32), frame_y=py.astype(np.float32),
                        frame_run=np.interp(tv, tb, rs).astype(np.float32))
    print('%s: %d trials, video %.1f Hz, %d saccades' % (sid, len(onsets), fs, len(sacc['t'])))
    del ses.videodata, ses.behaviordata

#%% Part 2: load the results and compute per-trial displacement
files = sorted(glob(os.path.join(storedir, '*.npz')))
R     = [dict(np.load(f)) for f in files]
nses  = len(R)
ids   = [str(r['session_id']) for r in R]
t     = R[0]['t_grid']
iex   = ids.index(example) if example in ids else 0
print('%d sessions with pupil tracking: %s' % (nses, ids))

def win(w):
    return (t >= w[0]) & (t < w[1])

def stim_patch(ax):
    ax.axvspan(0, STIM_DUR, color='grey', alpha=0.12, linewidth=0)

for r in R:
    for k in ['x', 'y', 'area']:
        r['d' + k + '_trace'] = r[k] - np.nanmean(r[k][:, win(WIN_BASE)], axis=1, keepdims=True)
        r['d' + k]            = np.nanmean(r['d' + k + '_trace'][:, win(WIN_LATE)], axis=1)
    # pupil speed (px/s) on the 30 Hz grid: how much the eye moves at each time, independent of a baseline
    dt              = np.diff(t)[0]
    r['speed_trace'] = np.c_[np.full(len(r['x']), np.nan),
                             np.hypot(np.diff(r['x'], axis=1), np.diff(r['y'], axis=1)) / dt]
    run             = np.nanmean(r['run'][:, win(WIN_RUN)], axis=1)
    r['running']    = run > RUN_THR
    r['still']      = run < STILL_THR

#%% Figure 1: example session, single trials and mean, pupil x, y and area around image onset
r   = R[iex]
rng = np.random.default_rng(0)
sub = rng.choice(len(r['onset']), size=60, replace=False)
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1), sharex=True)
for ax, k, lab in zip(axes, ['x', 'y', 'area'], ['$\\Delta$ pupil x (px)', '$\\Delta$ pupil y (px)',
                                                 '$\\Delta$ pupil area (px$^2$)']):
    stim_patch(ax)
    ax.plot(t, r['d%s_trace' % k][sub].T, color='grey', lw=0.3, alpha=0.5)
    ax.plot(t, np.nanmean(r['d%s_trace' % k], axis=0), color='k', lw=1.5)
    ax.axhline(0, color='k', lw=0.4, ls=':')
    lim = np.nanpercentile(np.abs(r['d%s_trace' % k][sub]), 98)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('Time from image onset (s)')
    ax.set_ylabel(lab)
fig.suptitle('%s: 60 random trials (grey) and mean of all %d trials (black); shaded: image on'
             % (ids[iex], len(r['onset'])))
sns.despine(fig=fig)
fig.tight_layout()
my_savefig(fig, savedir, 'Pupil_trials_%s' % ids[iex])

#%% Figure 2: average eye movement to the images, all sessions
fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
for ax, k, lab in zip(axes[:3], ['dx_trace', 'dy_trace', 'speed_trace'],
                      ['$\\Delta$ pupil x (px)', '$\\Delta$ pupil y (px)', 'Pupil speed (px/s)']):
    stim_patch(ax)
    M = np.array([np.nanmean(q[k], axis=0) for q in R])
    ax.plot(t, M.T, color='grey', lw=0.4, alpha=0.6)
    shaded_error(t, M, error='sem', ax=ax, color='k')
    if k != 'speed_trace':
        ax.axhline(0, color='k', lw=0.4, ls=':')
    ax.set_xlabel('Time from image onset (s)')
    ax.set_ylabel(lab)
axes[0].set_title('per session (grey), mean +- sem\nof %d sessions (black)' % nses, fontsize=7)
# per session: mean displacement at the end of the image (x, y), and mean pupil speed during the image vs before
summ = pd.DataFrame({'session_id': ids,
                     'dx': [np.nanmean(q['dx']) for q in R],
                     'dy': [np.nanmean(q['dy']) for q in R],
                     'speed_pre': [np.nanmean(q['speed_trace'][:, win((-0.5, 0))]) for q in R],
                     'speed_image': [np.nanmean(q['speed_trace'][:, win((0, STIM_DUR))]) for q in R]})
ax   = axes[3]
ax.plot([0, 1], summ[['speed_pre', 'speed_image']].to_numpy().T, color='grey', lw=0.6)
ax.scatter(np.zeros(nses), summ['speed_pre'], s=8, color='k')
ax.scatter(np.ones(nses), summ['speed_image'], s=8, color='k')
ax.set_xticks([0, 1], labels=['-0.5-0 s', 'image on'])
ax.set_xlim(-0.5, 1.5)
ax.set_ylabel('Mean pupil speed (px/s)')
ax.set_title('per session: Wilcoxon p=%.2g\n(mean $\\Delta$x p=%.2g, $\\Delta$y p=%.2g vs 0)'
             % (wilcoxon(summ['speed_pre'], summ['speed_image'])[1], wilcoxon(summ['dx'])[1],
                wilcoxon(summ['dy'])[1]), fontsize=7)
sns.despine(fig=fig)
fig.tight_layout()
my_savefig(fig, savedir, 'Pupil_movement_to_images')
summ.to_csv(os.path.join(savedir, 'Pupil_movement_per_session.csv'), index=False)
print(summ.round(3).to_string(index=False))

#%% Figure 3: is the eye movement image-specific? Displacement per image, first vs second showing
rows = []
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
for q in R:
    first, second = q['repetition'] == 0, q['repetition'] == 1
    o1 = np.where(first)[0][np.argsort(q['image'][first])]
    o2 = np.where(second)[0][np.argsort(q['image'][second])]
    common = np.intersect1d(q['image'][o1], q['image'][o2])
    o1, o2 = o1[np.isin(q['image'][o1], common)], o2[np.isin(q['image'][o2], common)]
    row = {'session_id': str(q['session_id'])}
    for k in ['dx', 'dy', 'darea']:
        ok      = np.isfinite(q[k][o1]) & np.isfinite(q[k][o2])
        row[k]  = np.corrcoef(q[k][o1][ok], q[k][o2][ok])[0, 1]
    rows.append(row)
    if str(q['session_id']) == ids[iex]:
        ex = (q['dx'][o1], q['dx'][o2])
specdf = pd.DataFrame(rows)
ax = axes[0]
ax.scatter(ex[0], ex[1], s=2, alpha=0.3, color='k', rasterized=True)
lim = np.nanpercentile(np.abs(np.r_[ex[0], ex[1]]), 99)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel('$\\Delta$ pupil x, 1st showing (px)')
ax.set_ylabel('$\\Delta$ pupil x, 2nd showing (px)')
ax.set_title('%s\nr = %.2f across images' % (ids[iex], specdf.loc[specdf['session_id'] == ids[iex], 'dx'].iloc[0]),
             fontsize=7)
ax = axes[1]
for i, k in enumerate(['dx', 'dy', 'darea']):
    ax.scatter(np.full(nses, i) + rng.uniform(-0.1, 0.1, nses), specdf[k], s=8, color='k')
    ax.plot([i - 0.25, i + 0.25], [specdf[k].mean()] * 2, color='r', lw=1.5)
ax.axhline(0, color='k', lw=0.4, ls=':')
ax.set_xticks([0, 1, 2], labels=['$\\Delta$x', '$\\Delta$y', '$\\Delta$area'])
ax.set_ylabel('Correlation 1st vs 2nd showing\n(across images)')
ax.set_title('per session; Wilcoxon vs 0:\n%s' % ', '.join(
    'p=%.2g' % wilcoxon(specdf[k].dropna())[1] for k in ['dx', 'dy', 'darea']), fontsize=7)
# mean displacement traces split by the image's displacement on the first showing (top vs bottom quintile of dx),
# plotted for the second showing: if eye movements are image-specific, the split carries over
ax = axes[2]
stim_patch(ax)
M_hi, M_lo = [], []
for q in R:
    first, second = q['repetition'] == 0, q['repetition'] == 1
    dx1  = pd.Series(q['dx'][first], index=q['image'][first])
    hi, lo = dx1.index[dx1 > dx1.quantile(0.8)], dx1.index[dx1 < dx1.quantile(0.2)]
    M_hi.append(np.nanmean(q['dx_trace'][second & np.isin(q['image'], hi)], axis=0))
    M_lo.append(np.nanmean(q['dx_trace'][second & np.isin(q['image'], lo)], axis=0))
shaded_error(t, np.array(M_hi), error='sem', ax=ax, color='tab:red', label='+x on 1st (top 20%)')
shaded_error(t, np.array(M_lo), error='sem', ax=ax, color='tab:blue', label='-x on 1st (bottom 20%)')
ax.axhline(0, color='k', lw=0.4, ls=':')
ax.legend(frameon=False, fontsize=6)
ax.set_xlabel('Time from image onset (s)')
ax.set_ylabel('$\\Delta$ pupil x, 2nd showing (px)')
ax.set_title('images split by $\\Delta$x on the 1st showing,\nshown for the 2nd showing', fontsize=7)
sns.despine(fig=fig)
fig.tight_layout()
my_savefig(fig, savedir, 'Pupil_image_specificity')
specdf.to_csv(os.path.join(savedir, 'Pupil_image_specificity_per_session.csv'), index=False)
print(specdf.round(3).to_string(index=False))

#%% Figure 4: saccades around image onset (sessions with >= 14 Hz video)
SR     = [q for q in R if np.isfinite(q['sacc_thr'])]
bins_s = np.arange(-1.0, 1.5 + 1e-9, 0.05)
rate, sdir, srate = [], [], []
for q in SR:
    big     = np.hypot(q['sacc_dx'], q['sacc_dy']) >= SACC_MIN_AMP
    st      = q['sacc_t'][big]
    rel     = st[None, :] - q['onset'][:, None]
    cnt     = np.array([np.histogram(rel[i][(rel[i] >= bins_s[0]) & (rel[i] < bins_s[-1])], bins_s)[0]
                        for i in range(len(q['onset']))])
    rate.append(cnt.mean(0) / np.diff(bins_s))
    sdir.append(np.arctan2(q['sacc_dy'][big], q['sacc_dx'][big]))
    srate.append(len(st) / (q['frame_ts'][-1] - q['frame_ts'][0]))
if SR:
    fig = plt.figure(figsize=panel_figsize(2, 1))
    ax  = fig.add_subplot(1, 2, 1)
    stim_patch(ax)
    bc  = bins_s[:-1] + np.diff(bins_s) / 2
    ax.plot(bc, np.array(rate).T, color='grey', lw=0.4, alpha=0.6)
    shaded_error(bc, np.array(rate), error='sem', ax=ax, color='k')
    ax.set_xlabel('Time from image onset (s)')
    ax.set_ylabel('Saccade rate (/s)')
    ax.set_title('%d sessions (>= %d Hz video); mean rate %.2f /s' % (len(SR), SACC_MIN_FS, np.mean(srate)),
                 fontsize=7)
    sns.despine(ax=ax)
    ax  = fig.add_subplot(1, 2, 2, projection='polar')
    hb  = np.linspace(-np.pi, np.pi, 25)
    Hs  = np.array([np.histogram(s, hb)[0] / max(len(s), 1) for s in sdir])
    ax.bar(hb[:-1] + np.diff(hb) / 2, Hs.mean(0), width=np.diff(hb), color='grey', edgecolor='k', linewidth=0.3)
    ax.set_title('saccade direction (camera coordinates,\n0 = +x, 90 = +y)', fontsize=7)
    ax.set_yticklabels([])
    fig.tight_layout()
    my_savefig(fig, savedir, 'Pupil_saccades')

#%% Figure 5: distribution of the pupil position in x and y
edges1  = np.arange(-10, 10 + 1e-9, 0.25)   # px, relative to the session median
edges2  = np.arange(-8, 8 + 1e-9, 0.25)
fig, axes = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
clrs_ses = sns.color_palette('husl', nses)
for i, q in enumerate(R):
    for ax, k in zip(axes[0, :2], ['frame_x', 'frame_y']):
        v = q[k][np.isfinite(q[k])]
        ax.hist(v - np.median(v), bins=edges1, density=True, histtype='step', color=clrs_ses[i], lw=0.6)
for ax, k in zip(axes[0, :2], ['x', 'y']):
    ax.set_xlabel('Pupil %s - session median (px)' % k)
    ax.set_ylabel('Density (video frames)')
    ax.set_title('per session (colors)', fontsize=7)
# absolute positions per session (camera placement differs between sessions)
ax = axes[0, 2]
pos = pd.DataFrame([{'session': i, 'x': v, 'y': w} for i, q in enumerate(R)
                    for v, w in [(np.nanmedian(q['frame_x']), np.nanmedian(q['frame_y']))]])
ax.scatter(pos['x'], pos['y'], c=[clrs_ses[i] for i in pos['session']], s=15)
ax.set_xlabel('Median pupil x (px)')
ax.set_ylabel('Median pupil y (px)')
ax.set_title('median position per session', fontsize=7)
# spread in x vs y per session
ax  = axes[0, 3]
sdx = np.array([np.nanstd(q['frame_x']) for q in R])
sdy = np.array([np.nanstd(q['frame_y']) for q in R])
ax.scatter(sdx, sdy, s=15, c=clrs_ses)
mx_ = max(sdx.max(), sdy.max()) * 1.1
ax.plot([0, mx_], [0, mx_], color='grey', lw=0.5, ls=':')
ax.set_xlim(0, mx_)
ax.set_ylim(0, mx_)
ax.set_xlabel('SD pupil x (px)')
ax.set_ylabel('SD pupil y (px)')
ax.set_title('spread x vs y: Wilcoxon p=%.2g' % wilcoxon(sdx, sdy)[1], fontsize=7)
# 2D occupancy relative to the session median, all / still / running frames (mean of sessions)
H = {cl: [] for cl in ['all', 'still', 'running']}
for q in R:
    fx, fy = q['frame_x'] - np.nanmedian(q['frame_x']), q['frame_y'] - np.nanmedian(q['frame_y'])
    fr     = q['frame_run']
    for cl, m in [('all', np.ones(len(fx), bool)), ('still', fr < STILL_THR), ('running', fr > RUN_THR)]:
        ok = m & np.isfinite(fx) & np.isfinite(fy)
        h  = np.histogram2d(fx[ok], fy[ok], bins=[edges2, edges2])[0]
        H[cl].append(h / max(h.sum(), 1))
ext = [edges2[0], edges2[-1], edges2[0], edges2[-1]]
for ax, cl in zip(axes[1, :3], ['all', 'still', 'running']):
    M = gaussian_filter(np.nanmean(H[cl], axis=0), 1)
    im = ax.imshow(np.log10(M.T + 1e-6), origin='lower', extent=ext, cmap='magma', vmin=-5)
    ax.set_title('%s frames (mean of %d sessions)' % (cl, nses), fontsize=7)
    ax.set_xlabel('Pupil x - median (px)')
    ax.set_ylabel('Pupil y - median (px)')
    ax.axhline(0, color='w', lw=0.3)
    ax.axvline(0, color='w', lw=0.3)
fig.colorbar(im, ax=axes[1, 2], label='log10 fraction of frames')
axes[1, 3].axis('off')
sns.despine(ax=axes[0, 0])
sns.despine(ax=axes[0, 1])
fig.tight_layout()
my_savefig(fig, savedir, 'Pupil_position_distribution')

# %%
