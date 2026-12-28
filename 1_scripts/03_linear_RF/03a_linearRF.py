"""
Fits linear receptive fields to the natural-image responses and checks them against sparse-noise RF mapping,
for the two IM sessions that also have RF mapping (LPE10885_2023_10_20 and LPE13959_2025_02_24).
For every neuron, ridge regression of the single-trial response on the image pixels gives the linear RF, and a 2D
Gaussian fit to it (the rf-geometry v2 sparse-noise procedure) gives its position in screen degrees.
Fits are tested against a shuffle null, and their reliability is the distance between the RFs fit on two halves
of the trials. Figures show two high-SNR example neurons and the linear RF centers against the sparse-noise RF
centers of the same neurons; per-neuron fits are cached in 2_pipeline/03a_linearRF/store/.
"""

#%%
from utils.paths import goto_repo_root
current_path = goto_repo_root()

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import zscore, wilcoxon

from utils.datasets import load_dataset
from utils.imagelib import load_natural_images
from utils.rf_lib import (linear_RF_cv, linear_rf_maps, fit_maps, im_grid_to_screen, map_extent, IM_EL_LIMS)
from utils.plot_lib import *  # colors, my_savefig
from utils.paths import pipeline_dir

# Method:
# 1. Linear RF: utils.rf_lib.linear_RF_cv on deconv responses (z-scored), right half of the image from azimuth 0,
#    subsampled NSUB x, each image scaled to unit norm, KFOLD-fold cross-validated; the RF is the mean of the fold
#    weights, r_cv the correlation of the held-out predictions with the responses.
# 2. Position as rfgeometry/preprocessing/locate_rf_v2.py: map = |weights|, Gaussian smoothed (1 pixel), scaled to
#    0-1; rf_lib.fit_rf_robust (2D Gaussian, data-driven start, bounded sigma); pixel centers -> screen degrees.
#    Significance: responses shuffled across trials, regression + fit rerun for NULL_NCELLS neurons NSHUF times,
#    threshold = (1 - ALPHA) quantile of the null r2. Split-half: odd vs even repetitions of each image.
# 3. Validation: distance to the sparse-noise RF of the same neuron (soma F fit, r2 > MAP_R2_THR) vs that of a
#    random other neuron of the same area and session.
# The sparse-noise fit itself needs the raw data and is not rerun; the mapped RF is the one in celldata. In LPE10885
# the natural-image RF of IMrfdata.csv overwrites rf_az_F/rf_el_F when loading; the mapped one is rf_az_F_old there.
# The sparse-noise elevation in celldata is upside down: it is flipped about the screen center here
# (el -> -16.7 + 50.2 - el, MAP_EL_FLIP). Before the flip the elevations were mirrored (V1 r = -0.89, median
# distance 25 deg); azimuth needs no correction.

figdir      = pipeline_dir('03a_linearRF', 'out')
storedir    = pipeline_dir('03a_linearRF', 'store')

# Sessions with sparse-noise RF mapping, and the celldata columns of the mapped RF center:
SESSIONS    = {'LPE10885_2023_10_20': ('rf_az_F_old', 'rf_el_F_old'),
               'LPE13959_2025_02_24': ('rf_az_F', 'rf_el_F')}
AREAS       = ['V1', 'PM']
CLR         = dict(zip(AREAS, get_clr_areas(AREAS)))

COL0        = 135       # first image column used: azimuth 0 (the right half, as the model input)
NSUB        = 3         # image subsampling (3 deg pixels)
LAM         = 0.05      # ridge penalty (images at unit norm; 0.01-0.1 give the best r_cv, larger is worse)
KFOLD       = 2
ALPHA       = 0.01      # false-positive rate of the r2 threshold
NSHUF       = 5
NULL_NCELLS = 200
MAP_R2_THR  = 0.2       # sparse-noise fit r2 to count the mapped RF as good (rf-geometry params rf_r2_thr)
MAP_EL_FLIP = True      # the sparse-noise elevation in celldata is upside down: flip it about the screen center
OVERWRITE   = False
np.random.seed(0)       # KFold(shuffle=True) in linear_RF_cv uses the global seed


#%% Load the two sessions (00a datasets) and the natural images
sessions, nSessions = load_dataset(list(SESSIONS))
natimgdata          = load_natural_images().astype(np.float32)        # (68, 270, 2800)
for ses in sessions:
    ses.sid = ses.sessiondata['session_id'][0]
    print('%s: %d neurons (%s), %d trials' % (ses.sid, len(ses.celldata),
          ', '.join('%s %d' % (a, n) for a, n in ses.celldata['roi_name'].value_counts().items()),
          ses.respmat.shape[1]))


#%% Linear RFs and Gaussian fits (per session ~5 min; cached in store/)
def fit_linrf(Y, IM):
    """Linear RFs of the columns of Y (trials x neurons) and their Gaussian fits in screen degrees."""
    cRF, Y_hat  = linear_RF_cv(Y, IM, lam=LAM, nsub=NSUB, kfold=KFOLD)
    fits        = fit_maps(linear_rf_maps(cRF))
    az, el, sx, sy = im_grid_to_screen(fits, col0=COL0, nsub=NSUB)
    return cRF, Y_hat, np.c_[az, el, sx, sy, fits[:, 4]]


def rowcorr(A, B):
    A = A - A.mean(axis=0)
    B = B - B.mean(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sum(A * B, axis=0) / np.sqrt(np.sum(A ** 2, axis=0) * np.sum(B ** 2, axis=0))


cRFs, nulls = {}, {}
for ses in sessions:
    fn      = os.path.join(storedir, 'linrf_%s.npz' % ses.sid)
    IM      = natimgdata[:, COL0:, ses.trialdata['ImageNumber'].to_numpy()]
    Y       = np.nan_to_num(zscore(ses.respmat.T, axis=0))         # trials x neurons
    if os.path.exists(fn) and not OVERWRITE:
        d   = np.load(fn)
        cRF, fit, fit_h, null, Y_hat = d['cRF'], d['fit'], d['fit_h'], d['null'], d['Y_hat']
    else:
        print('%s: linear RFs of %d neurons' % (ses.sid, Y.shape[1]))
        cRF, Y_hat, fit = fit_linrf(Y, IM)
        half    = (ses.trialdata['repetition'].to_numpy() % 2 == 0)
        fit_h   = np.stack([fit_linrf(Y[h], IM[:, :, h])[2] for h in [half, ~half]])
        rng     = np.random.default_rng(0)
        null    = []
        for _ in range(NSHUF):
            cells   = rng.choice(Y.shape[1], NULL_NCELLS, replace=False)
            null.append(fit_linrf(Y[rng.permutation(Y.shape[0])][:, cells], IM)[2][:, 4])
        null    = np.concatenate(null)
        np.savez(fn, cRF=cRF.astype(np.float32), fit=fit, fit_h=fit_h, null=null, Y_hat=Y_hat.astype(np.float32))

    thr     = np.nanquantile(null, 1 - ALPHA)
    cd      = ses.celldata
    cd[['linrf_az', 'linrf_el', 'linrf_sx', 'linrf_sy', 'linrf_r2']] = fit
    cd['linrf_r2thr']   = thr
    cd['linrf_sig']     = cd['linrf_r2'] > thr
    cd['linrf_split']   = np.hypot(fit_h[0, :, 0] - fit_h[1, :, 0], fit_h[0, :, 1] - fit_h[1, :, 1])
    cd['linrf_rcv']     = rowcorr(Y, Y_hat)
    az_col, el_col      = SESSIONS[ses.sid]
    cd['map_az']        = cd[az_col]
    cd['map_el']        = (IM_EL_LIMS[0] + IM_EL_LIMS[1] - cd[el_col]) if MAP_EL_FLIP else cd[el_col]
    cd['map_good']      = cd['rf_r2_F'] > MAP_R2_THR
    cd['dist_map']      = np.hypot(cd['linrf_az'] - cd['map_az'], cd['linrf_el'] - cd['map_el'])
    cRFs[ses.sid], nulls[ses.sid] = cRF, null
    cd[['cell_id', 'roi_name', 'redcell', 'tuning_SNR'] + [c for c in cd if c.startswith(('linrf_', 'map_'))]
       + ['dist_map']].to_csv(os.path.join(storedir, 'linrf_%s.csv' % ses.sid), index=False)

    print('%s: r2 threshold %.2f (null %d fits, p < %.2f)' % (ses.sid, thr, len(null), ALPHA))
    for area in AREAS:
        a = cd[cd['roi_name'] == area]
        print('  %s: r_cv median %.3f; significant linear RF %.0f%%, split-half distance median %.1f deg (sig) '
              'vs %.1f (not sig); good mapped RF %.0f%%'
              % (area, a['linrf_rcv'].median(), 100 * a['linrf_sig'].mean(),
                 a.loc[a['linrf_sig'], 'linrf_split'].median(), a.loc[~a['linrf_sig'], 'linrf_split'].median(),
                 100 * a['map_good'].mean()))

celldata = pd.concat([ses.celldata.assign(session_id=ses.sid) for ses in sessions], ignore_index=True)


#%% Example neurons: the highest tuning SNR in V1 with a significant linear RF and a good mapped RF, per session
def draw_ellipse(ax, az, el, sx, sy, **kw):
    ax.add_patch(Ellipse((az, el), 2 * sx, 2 * sy, fill=False, **kw))     # 1 sigma


fig, axes = plt.subplots(len(sessions), 3, figsize=(12, 2.6 * len(sessions)),
                         gridspec_kw={'width_ratios': [1.3, 1.3, 1]})
for i, ses in enumerate(sessions):
    cd      = ses.celldata
    ok      = (cd['roi_name'] == 'V1') & cd['linrf_sig'] & cd['map_good']
    n       = cd.loc[ok, 'tuning_SNR'].idxmax()
    c       = cd.loc[n]
    cRF     = cRFs[ses.sid]
    Ly, Lx  = cRF.shape[:2]
    ext     = map_extent(COL0, NSUB, Ly, Lx)

    ax      = axes[i, 0]  # signed weights
    w       = cRF[:, :, n]
    lim     = np.abs(w).max()
    im      = ax.imshow(w, cmap='RdBu_r', vmin=-lim, vmax=lim, extent=ext, aspect='equal', interpolation='none')
    ax.set_title('%s  %s\nSNR %.2f, r_cv %.2f' % (ses.sid, c['cell_id'], c['tuning_SNR'], c['linrf_rcv']),
                 fontsize=8)
    ax.set_ylabel('Elevation (deg)')
    plt.colorbar(im, ax=ax, fraction=0.025, label='Weight')

    ax      = axes[i, 1]  # map that is fit, Gaussian fit and the mapped RF
    m       = linear_rf_maps(cRF[:, :, [n]])[:, :, 0]
    ax.imshow(m, cmap='Greys', vmin=0, vmax=1, extent=ext, aspect='equal', interpolation='none')
    draw_ellipse(ax, c['linrf_az'], c['linrf_el'], c['linrf_sx'], c['linrf_sy'], color='r', lw=1.2)
    ax.plot(c['linrf_az'], c['linrf_el'], 'r+', ms=8, label='linear RF fit')
    draw_ellipse(ax, c['map_az'], c['map_el'], c['rf_sx_F'], c['rf_sy_F'], color='c', lw=1.2, ls='--')
    ax.plot(c['map_az'], c['map_el'], 'cx', ms=8, label='sparse noise')
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_title('|RF| smoothed, r2 %.2f (thr %.2f)\ndistance to mapped RF %.1f deg'
                 % (c['linrf_r2'], c['linrf_r2thr'], c['dist_map']), fontsize=8)
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, borderaxespad=0)
    for ax in axes[i, :2]:
        ax.axvline(45, color='k', ls=':', lw=0.8)   # monitor edge
    if i == len(sessions) - 1:
        axes[i, 0].set_xlabel('Azimuth (deg)')
        axes[i, 1].set_xlabel('Azimuth (deg)')

    ax      = axes[i, 2]  # prediction, averaged per image
    Y_hat   = np.load(os.path.join(storedir, 'linrf_%s.npz' % ses.sid))['Y_hat'][:, n]
    y       = zscore(ses.respmat[n])
    df      = pd.DataFrame({'img': ses.trialdata['ImageNumber'], 'y': y, 'yhat': Y_hat}).groupby('img').mean()
    ax.scatter(df['yhat'], df['y'], s=2, color='k', alpha=0.4, lw=0)
    ax.set_title('Mean per image, r = %.2f' % np.corrcoef(df['yhat'], df['y'])[0, 1], fontsize=8)
    ax.set_ylabel('Response (z)')
    if i == len(sessions) - 1:
        ax.set_xlabel('Predicted (held-out)')
plt.tight_layout()
my_savefig(fig, figdir, 'LinearRF_examples')


#%% Quality of the fits: r_cv, null vs real r2, split-half reliability
fig, axes = plt.subplots(len(sessions), 3, figsize=(10, 2.6 * len(sessions)))
for i, ses in enumerate(sessions):
    cd = ses.celldata
    ax = axes[i, 0]
    for area in AREAS:
        ax.hist(cd.loc[cd['roi_name'] == area, 'linrf_rcv'], bins=np.linspace(-0.1, 0.6, 36), density=True,
                histtype='step', color=CLR[area], label=area)
    ax.set_xlabel('r_cv (single trials)')
    ax.set_ylabel(ses.sid + '\nDensity')
    ax.legend(frameon=False, fontsize=7)

    ax   = axes[i, 1]
    bins = np.linspace(0, 1, 41)
    ax.hist(nulls[ses.sid], bins=bins, density=True, histtype='stepfilled', color='0.8', label='shuffle null')
    for area in AREAS:
        ax.hist(cd.loc[cd['roi_name'] == area, 'linrf_r2'], bins=bins, density=True, histtype='step',
                color=CLR[area], label=area)
    ax.axvline(cd['linrf_r2thr'].iloc[0], color='k', ls='--', lw=0.8)
    ax.set_xlabel('Gaussian fit r2')
    ax.set_title('threshold p < %.2f: %.2f' % (ALPHA, cd['linrf_r2thr'].iloc[0]), fontsize=8)
    ax.legend(frameon=False, fontsize=7)

    ax   = axes[i, 2]
    bins = np.linspace(0, 80, 41)
    for sig, ls in [(True, '-'), (False, ':')]:
        for area in AREAS:
            a = cd[(cd['roi_name'] == area) & (cd['linrf_sig'] == sig)]
            ax.hist(a['linrf_split'], bins=bins, density=True, histtype='step', ls=ls,
                    color=CLR[area], label='%s %s (n=%d)' % (area, 'sig' if sig else 'n.s.', len(a)))
    ax.set_xlabel('Split-half RF distance (deg)')
    ax.legend(frameon=False, fontsize=6)
plt.tight_layout()
my_savefig(fig, figdir, 'LinearRF_fit_quality')


#%% Validation of the position: linear RF vs sparse-noise RF, neurons with both significant / good
rng     = np.random.default_rng(1)
both    = celldata[celldata['linrf_sig'] & celldata['map_good']].copy()
both['dist_shuf'] = np.nan
for (sid, area), idx in both.groupby(['session_id', 'roi_name']).groups.items():   # random other neuron
    sub = both.loc[idx]
    p   = rng.permutation(len(sub))
    both.loc[idx, 'dist_shuf'] = np.hypot(sub['linrf_az'].to_numpy() - sub['map_az'].to_numpy()[p],
                                          sub['linrf_el'].to_numpy() - sub['map_el'].to_numpy()[p])

fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for k, (var, lims) in enumerate([('az', (-20, 140)), ('el', (-20, 50))]):
    ax = axes[k]
    for area in AREAS:
        a = both[both['roi_name'] == area]
        ax.scatter(a['map_' + var], a['linrf_' + var], s=3, alpha=0.4, lw=0, color=CLR[area],
                   label='%s r = %.2f' % (area, np.corrcoef(a['map_' + var], a['linrf_' + var])[0, 1]))
    ax.plot(lims, lims, 'k--', lw=0.8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal')
    ax.set_xlabel('Sparse noise %s (deg)%s' % (var, ' (flipped)' if var == 'el' and MAP_EL_FLIP else ''))
    ax.set_ylabel('Linear RF %s (deg)' % var)
    ax.legend(frameon=False, fontsize=7, markerscale=3)
    if var == 'az':
        ax.axhline(0, color='0.6', lw=0.6)
        ax.text(lims[0] + 2, 2, 'image edge', fontsize=6, color='0.4')

ax   = axes[2]
bins = np.linspace(0, 100, 41)
rows = []
for area in AREAS:
    a = both[both['roi_name'] == area]
    ax.hist(a['dist_map'], bins=bins, density=True, histtype='step', color=CLR[area],
            label='%s same neuron' % area)
    ax.hist(a['dist_shuf'], bins=bins, density=True, histtype='step', ls=':', color=CLR[area],
            label='%s other neuron' % area)
    p = wilcoxon(a['dist_map'], a['dist_shuf']).pvalue if len(a) > 10 else np.nan
    rows.append({'area': area, 'n': len(a), 'dist_median': a['dist_map'].median(),
                 'dist_other_median': a['dist_shuf'].median(), 'p_wilcoxon': p,
                 'frac_within_10deg': (a['dist_map'] < 10).mean()})
ax.set_xlabel('Linear RF - mapped RF (deg)')
ax.set_ylabel('Density')
ax.legend(frameon=False, fontsize=6)

ax = axes[3]  # does the distance shrink with a better linear RF?
for area in AREAS:
    a  = both[both['roi_name'] == area]
    q  = pd.qcut(a['linrf_rcv'], 5, duplicates='drop')
    g  = a.groupby(q)['dist_map'].median()
    ax.plot([iv.mid for iv in g.index], g.values, 'o-', color=CLR[area], label=area)
ax.set_xlabel('r_cv (quintile)')
ax.set_ylabel('Median distance (deg)')
ax.legend(frameon=False, fontsize=7)
plt.tight_layout()
my_savefig(fig, figdir, 'LinearRF_vs_mapped_RF')

summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(figdir, 'linrf_vs_mapped_summary.csv'), index=False)
print(summary.round(3).to_string(index=False))
for sid in SESSIONS:
    s = both[both['session_id'] == sid]
    print('%s: %d neurons with both RFs, median distance %.1f deg (other neuron %.1f)'
          % (sid, len(s), s['dist_map'].median(), s['dist_shuf'].median()))

# %%
