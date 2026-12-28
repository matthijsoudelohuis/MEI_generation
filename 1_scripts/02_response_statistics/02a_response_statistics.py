"""
Response statistics of V1 and PM neurons to natural images (IM), all sessions pooled.
Starts from the datasets of 00a (deconv/meanF respmat, tuning metrics in celldata, see
1_scripts/00_datasets/00a_create_datasets.py for their definitions).

Figures (2_pipeline/02a_response_statistics/out/):
1. Quality metrics: response reliability (tuning_SNR, corr_half, rel_half) and the cell quality from
   suite2p/preprocessing (event_rate, noise_level, skew, iscell_prob)
2. Sparseness and selectivity: lifetime sparseness, selectivity index, Gini coefficient, Fano factor
   (1 and 2: normalized density histograms per area (color) x labeled (dashed) / unlabeled (solid) neurons)
3. Relationships between the metrics: Spearman correlation matrix per area, and scatter plots of key pairs
4. Reliability per session (median corr_half, V1 vs PM)

Metric notes:
- corr_half: correlation, across the 2800 images, of the responses to the first and second showing.
  Under the null (no image tuning) its SD is ~1/sqrt(2800) = 0.019, so r > 0.06 is p < 0.001 (one-sided).
- 'sparseness' in celldata is the activity ratio A = <r>^2 / <r^2> over trials (low = sparse). Here it is
  turned into the lifetime sparseness of Vinje & Gallant 2000, S = (1 - A) / (1 - 1/n), 0 = dense, 1 = sparse.
- selectivity_index = (max - mean) / (max + mean) over single trials: close to 1 for almost all neurons
  (the max of 5600 noisy trials), so it separates neurons poorly.
- fano_factor = var / mean of the single-trial responses (on deconv/meanF, so not in spike-count units).
"""

#%%
from utils.paths import goto_repo_root
goto_repo_root()
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

from utils.datasets import load_dataset
from utils.plot_lib import panel_figsize, my_savefig, get_clr_areas
from utils.paths import pipeline_dir

savedir = pipeline_dir('02a_response_statistics', 'out')

#%% Load all IM sessions (00a) and pool the neurons:
sessions, nSessions = load_dataset()
celldata = pd.concat([ses.celldata.assign(n_trials=ses.respmat.shape[1]) for ses in sessions], ignore_index=True)
print('%d sessions, %d neurons' % (nSessions, len(celldata)))

areas    = ['V1', 'PM']
clrs     = dict(zip(areas, get_clr_areas(areas)))
celldata = celldata[celldata['roi_name'].isin(areas)].reset_index(drop=True)
print(celldata.groupby(['roi_name', 'labeled']).size().unstack())

# lifetime sparseness (Vinje & Gallant 2000) from the activity ratio:
n = celldata['n_trials']
celldata['lifetime_sparseness'] = (1 - celldata['sparseness']) / (1 - 1 / n)

quality_metrics     = ['tuning_SNR', 'corr_half', 'rel_half', 'event_rate', 'noise_level', 'skew', 'iscell_prob']
selectivity_metrics = ['lifetime_sparseness', 'selectivity_index', 'gini_coefficient', 'fano_factor']
labels = {'tuning_SNR': 'Tuning SNR', 'corr_half': 'Repeat correlation (r)', 'rel_half': 'Split-half reliability',
          'event_rate': 'Event rate', 'noise_level': 'Noise level', 'skew': 'Skewness', 'iscell_prob': 'iscell prob.',
          'lifetime_sparseness': 'Lifetime sparseness', 'selectivity_index': 'Selectivity index',
          'gini_coefficient': 'Gini coefficient', 'fano_factor': 'Fano factor'}
quality_metrics = [m for m in quality_metrics if m in celldata]

#%% Summary table (median and IQR per area), and fraction of reliable neurons:
summary = celldata.groupby('roi_name')[quality_metrics + selectivity_metrics].median().T
summary.to_csv(os.path.join(savedir, 'median_metrics_per_area.csv'))
print(summary.round(3))
r_thr = 0.06   # p < 0.001 for corr_half (see top)
for area in areas:
    r = celldata.loc[celldata['roi_name'] == area, 'corr_half']
    print('%s: %.0f%% of %d neurons with repeat correlation > %.2f' % (area, 100 * np.mean(r > r_thr), len(r), r_thr))

# groups: area x labeled (projection neuron, tdTomato+) or not
groups    = [(area, lab) for area in areas for lab in ['unl', 'lab']]
group_ls  = {'unl': '-', 'lab': '--'}
group_lbl = {'unl': 'unlabeled', 'lab': 'labeled'}

def hist_per_group(ax, metric, data=celldata, q=(0.5, 99.5), nbins=30):
    """Normalized density histograms of metric per area (color) x labeled (dashed) / unlabeled (solid).
    Range clipped at percentiles q of all neurons; medians marked with triangles at the top."""
    vals    = data[metric].replace([np.inf, -np.inf], np.nan).dropna()
    lo, hi  = np.percentile(vals, q)
    bins    = np.linspace(lo, hi, nbins)
    for area, lab in groups:
        v = data.loc[(data['roi_name'] == area) & (data['labeled'] == lab), metric]
        v = v.replace([np.inf, -np.inf], np.nan).dropna()
        if len(v) == 0:
            continue
        ax.hist(np.clip(v, lo, hi), bins=bins, density=True, histtype='step', lw=1.2, color=clrs[area],
                ls=group_ls[lab], label='%s %s (n=%d)' % (area, group_lbl[lab], len(v)))
        ax.plot(np.median(v), 1.02, marker='v', ms=5, color=clrs[area], mfc='w' if lab == 'lab' else clrs[area],
                transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_xlabel(labels.get(metric, metric))
    ax.set_yticks([])

#%% Fig 1: quality metrics
fig, axes = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
for ax, metric in zip(axes.flat, quality_metrics):
    hist_per_group(ax, metric)
axes[0, 1].axvline(r_thr, color='k', ls=':', lw=1)
for ax in axes.flat[len(quality_metrics):]:
    ax.axis('off')
handles, lbls = axes[0, 0].get_legend_handles_labels()
axes.flat[-1].legend(handles, lbls, frameon=False, loc='center', fontsize=7)
axes[0, 0].set_ylabel('Density')
axes[1, 0].set_ylabel('Density')
sns.despine(fig=fig, left=True)
fig.suptitle('Quality metrics, %d sessions (triangles: medians, dotted: r > %.2f, p<0.001)' % (nSessions, r_thr))
fig.tight_layout()
my_savefig(fig, savedir, 'QualityMetrics_V1PM')

#%% Fig 2: sparseness and selectivity, per area x labeled
fig, axes = plt.subplots(1, len(selectivity_metrics) + 1, figsize=panel_figsize(len(selectivity_metrics) + 1, 1))
for ax, metric in zip(axes, selectivity_metrics):
    hist_per_group(ax, metric)
axes[0].set_ylabel('Density')
handles, lbls = axes[0].get_legend_handles_labels()
axes[-1].legend(handles, lbls, frameon=False, loc='center', fontsize=7)
axes[-1].axis('off')
sns.despine(fig=fig, left=True)
fig.suptitle('Sparseness and selectivity (single-trial responses to natural images; triangles: medians)')
fig.tight_layout()
my_savefig(fig, savedir, 'SparsenessSelectivity_V1PM')

#%% Fig 3a: Spearman correlations between the metrics, per area
# tuning_SNR and rel_half are monotonic functions of corr_half (rho = 1), so only corr_half is kept here:
metrics = [m for m in quality_metrics if m not in ['tuning_SNR', 'rel_half']] + selectivity_metrics
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(4, 2), gridspec_kw={'width_ratios': [1, 1, 0.04]})
for ax, area in zip(axes[:2], areas):
    d       = celldata.loc[celldata['roi_name'] == area, metrics].replace([np.inf, -np.inf], np.nan).dropna()
    rho     = spearmanr(d).correlation
    im      = ax.imshow(rho, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(len(metrics)):
        for j in range(len(metrics)):
            ax.text(j, i, '%.1f' % rho[i, j], ha='center', va='center', fontsize=6,
                    color='w' if abs(rho[i, j]) > 0.6 else 'k')
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([labels[m] for m in metrics], rotation=90)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([labels[m] for m in metrics] if area == areas[0] else [])
    ax.set_title('%s (n=%d)' % (area, len(d)))
fig.colorbar(im, cax=axes[2], label='Spearman rho')   # own column: plot_lib sets figure.autolayout
my_savefig(fig, savedir, 'MetricCorrelations_V1PM')

#%% Fig 3b: scatter plots of key pairs of metrics
pairs = [('skew', 'corr_half'), ('event_rate', 'corr_half'), ('noise_level', 'corr_half'),
         ('corr_half', 'lifetime_sparseness'), ('corr_half', 'selectivity_index'),
         ('lifetime_sparseness', 'gini_coefficient'), ('event_rate', 'lifetime_sparseness'),
         ('event_rate', 'fano_factor')]
pairs = [p for p in pairs if p[0] in celldata and p[1] in celldata]
fig, axes = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
for ax, (mx, my) in zip(axes.flat, pairs):
    rhos = []
    for area in areas:
        d = celldata.loc[celldata['roi_name'] == area, [mx, my]].replace([np.inf, -np.inf], np.nan).dropna()
        ax.scatter(d[mx], d[my], s=1, alpha=0.1, color=clrs[area], rasterized=True)
        rhos.append('%s %.2f' % (area, spearmanr(d[mx], d[my]).correlation))
    ax.set_title('rho: ' + ', '.join(rhos), fontsize=7)
    for m, setlim in [(mx, ax.set_xlim), (my, ax.set_ylim)]:
        setlim(np.nanpercentile(celldata[m].replace([np.inf, -np.inf], np.nan), [0.5, 99.5]))
    ax.set_xlabel(labels[mx])
    ax.set_ylabel(labels[my])
for ax in axes.flat[len(pairs):]:
    ax.axis('off')
sns.despine(fig=fig)
fig.tight_layout()
my_savefig(fig, savedir, 'MetricScatter_V1PM')

#%% Fig 4: reliability per session (median corr_half), V1 vs PM
med = celldata.groupby(['session_id', 'roi_name'])['corr_half'].median().unstack()
fig, ax = plt.subplots(figsize=panel_figsize())
for sid, row in med.iterrows():
    ax.plot([0, 1], row[areas], color='0.7', lw=0.8, zorder=0)
for i, area in enumerate(areas):
    ax.scatter(np.full(len(med), i), med[area], color=clrs[area], s=15)
ax.set_xticks([0, 1])
ax.set_xticklabels(areas)
ax.set_xlim(-0.5, 1.5)
ax.set_ylabel('Median repeat correlation')
ax.set_title('%d sessions' % len(med))
sns.despine(fig=fig)
fig.tight_layout()
my_savefig(fig, savedir, 'Reliability_per_session')

# %%
