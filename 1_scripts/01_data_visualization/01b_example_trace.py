"""
Shows what activity and behavior look like over time in an example natural-image (IM) session.
It plots the most reliable V1 and PM neurons over an excerpt of image presentations, their onset-aligned
responses to all images and to their preferred images, and a raster of many neurons over the same excerpt.
It also plots the behavioral variables (running, face motion, pupil) over an excerpt together with the population
activity, and pupil area over the whole session and around image onset. Further down are response-triggered
average images and older exploratory plots; how the data is organized is in 01a.
"""

#%%
import os
from utils.paths import goto_repo_root
goto_repo_root()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from utils.session_info import load_sessions
from utils.plot_lib import *  # colors, panel_figsize, my_savefig

from utils.imagelib import load_natural_images
from utils.explorefigs import *
from utils.psth import compute_respmat, construct_behav_matrix_ts_F
from utils.corr_lib import mean_resp_image
from utils.params import params
from utils.paths import pipeline_dir

figdir = pipeline_dir('01b_example_trace', 'out')

#%% Load one session with traces, and compute the response matrix (neurons x trials, 0-0.75 s after onset):
session_list        = np.array([['LPE11086', '2023_12_16']])
sessions, nSessions = load_sessions(protocol='IM', session_list=session_list)
for ises in range(nSessions):
    sessions[ises].load_respmat(calciumversion='deconv', keepraw=True)

sesidx  = 0
ses     = sessions[sesidx]
sesname = ses.sessiondata['session_id'][0]
t0      = ses.sessiondata['tStart'][0]  # plot time relative to the session start
td      = ses.trialdata
cd      = ses.celldata
areas   = ['V1', 'PM']
clr_areas = {'V1': 'tab:blue', 'PM': 'tab:orange'}

#%% Repeat reliability: correlation of each neuron's responses to the first and second showing of each image.
imnum       = td['ImageNumber'].to_numpy()
firstshow   = ~td['ImageNumber'].duplicated().to_numpy()
order1      = np.where(firstshow)[0][np.argsort(imnum[firstshow])]   # trials of 1st showing, sorted by image
order2      = np.where(~firstshow)[0][np.argsort(imnum[~firstshow])] # trials of 2nd showing, same image order
R1, R2      = ses.respmat[:, order1], ses.respmat[:, order2]
reliability = np.array([np.corrcoef(R1[n], R2[n])[0, 1] for n in range(len(cd))])

nExamples   = 6
example_cells = {area: np.where(cd['roi_name'] == area)[0][
                     np.argsort(-np.nan_to_num(reliability[cd['roi_name'] == area]))[:nExamples]]
                 for area in areas}
for area in areas:
    print(area, 'example neurons', example_cells[area], 'reliability', np.round(reliability[example_cells[area]], 2))

#%% Helper: activity of neurons aligned to the image onsets (frames nearest to each time bin):
def onset_aligned(data, ts, t_onsets, t_pre=-1, t_post=2):
    """data: samples x features. Returns (features x trials x timebins) and the time axis."""
    data    = np.asarray(data, dtype=float)
    dt      = np.median(np.diff(ts))
    t_axis  = np.arange(t_pre, t_post + dt / 2, dt)
    idx     = np.searchsorted(ts, np.asarray(t_onsets)[:, None] + t_axis[None, :])
    idx     = np.clip(idx, 0, len(ts) - 1)
    return np.transpose(data[idx], (2, 0, 1)), t_axis

def shade_images(ax, trials, ymin, ymax):
    for k in trials:
        ax.axvspan(td['tOnset'][k] - t0, td['tOffset'][k] - t0, ymin=0, ymax=1, color='0.85', lw=0, zorder=0)

#%% Fig 1: activity over time of the example neurons during an excerpt of ~60 s of images.
excerpt_trials = np.arange(1000, 1045)
tstart, tstop  = td['tOnset'][excerpt_trials[0]] - 2, td['tOffset'][excerpt_trials[-1]] + 2
idx_F          = (ses.ts_F > tstart) & (ses.ts_F < tstop)

fig, ax = plt.subplots(figsize=(10, 7))
shade_images(ax, excerpt_trials, 0, 1)
offset = 0
for area in areas:
    for n in example_cells[area]:
        trace = ses.calciumdata.iloc[idx_F, n].to_numpy()
        ax.plot(ses.ts_F[idx_F] - t0, trace / np.max(trace) * 0.9 + offset, color=clr_areas[area], lw=1)
        ax.text(tstart - t0 - 0.5, offset + 0.3, '%s %d (r=%.2f)' % (area, n, reliability[n]),
                ha='right', fontsize=8)
        offset -= 1
for k in excerpt_trials[::3]:  # image identity above every third presentation
    ax.text(td['tOnset'][k] - t0, 1.05, str(imnum[k]), fontsize=6, rotation=90, va='bottom', color='0.4')
ax.set_xlim(tstart - t0, tstop - t0)
ax.set_yticks([])
ax.set_xlabel('Time in session (s)')
ax.set_title('%s: deconvolved activity of the most reliable neurons, gray = image on (numbers: image id)' % sesname,
             fontsize=9)
sns.despine(ax=ax, left=True)
fig.tight_layout()
my_savefig(fig, figdir, 'Excerpt_ExampleNeurons_deconv_' + sesname)

#%% Fig 2: responses aligned to image onset: all images vs each neuron's 20 preferred images.
# Preferred images are chosen on the first showing and plotted for the second showing (not circular).
tensor, t_axis = onset_aligned(ses.calciumdata, ses.ts_F, td['tOnset'], t_pre=-1, t_post=2)
npref          = 20

fig, axes = plt.subplots(len(areas), nExamples, figsize=(2.2 * nExamples, 2.2 * len(areas)), sharex=True)
for iarea, area in enumerate(areas):
    for iex, n in enumerate(example_cells[area]):
        ax          = axes[iarea, iex]
        pref_images = np.argsort(-R1[n])[:npref]           # positions in the image-sorted order
        pref_trials = order2[pref_images]                  # the same images, second showing
        for trials, clr, lab in [(order2, '0.5', 'all images'),
                                 (pref_trials, clr_areas[area], 'top %d images' % npref)]:
            m = tensor[n, trials].mean(axis=0)
            s = tensor[n, trials].std(axis=0) / np.sqrt(len(trials))
            ax.plot(t_axis, m, color=clr, lw=1.5, label=lab)
            ax.fill_between(t_axis, m - s, m + s, color=clr, alpha=0.3, lw=0)
        ax.axvspan(0, np.median(td['tOffset'] - td['tOnset']), color='0.9', zorder=0)
        ax.set_title('%s %d' % (area, n), fontsize=9)
        if iex == 0:
            ax.set_ylabel('Deconv. activity')
        if iarea == len(areas) - 1:
            ax.set_xlabel('Time from image onset (s)')
axes[0, 0].legend(fontsize=7, frameon=False)
sns.despine(fig=fig)
fig.tight_layout()
my_savefig(fig, figdir, 'OnsetAligned_ExampleNeurons_' + sesname)

#%% Fig 3: raster of the 150 most reliable neurons per area over the same excerpt, z-scored per neuron.
nRaster = 150
fig, axes = plt.subplots(len(areas), 1, figsize=(10, 6), sharex=True)
for iarea, area in enumerate(areas):
    idx_area = np.where(cd['roi_name'] == area)[0]
    cells    = idx_area[np.argsort(-np.nan_to_num(reliability[idx_area]))[:nRaster]]
    data     = ses.calciumdata.iloc[:, cells].to_numpy()
    data     = (data - data.mean(axis=0)) / data.std(axis=0)
    excerpt  = data[idx_F].T
    # sort neurons by their mean response to the images in this excerpt, for readability:
    excerpt  = excerpt[np.argsort(-ses.respmat[cells][:, excerpt_trials].mean(axis=1))]
    ax       = axes[iarea]
    ax.imshow(excerpt, aspect='auto', cmap='gray_r', vmin=0, vmax=3, interpolation='none',
              extent=[tstart - t0, tstop - t0, len(cells), 0])
    for k in excerpt_trials:
        ax.axvline(td['tOnset'][k] - t0, color=clr_areas[area], lw=0.5, alpha=0.5)
    ax.set_ylabel('%s neuron\n(most reliable %d)' % (area, nRaster))
axes[-1].set_xlabel('Time in session (s) - lines: image onsets')
fig.tight_layout()
my_savefig(fig, figdir, 'Excerpt_Raster_deconv_' + sesname)

#%% Fig 4: behavioral variables over a 5-min excerpt, with the population activity per area.
tb_start = td['tOnset'][2000] - t0
tb_stop  = tb_start + 300
vd, bd   = ses.videodata, ses.behaviordata
in_win   = lambda ts: ((ts - t0) > tb_start) & ((ts - t0) < tb_stop)
iF, iV, iB = in_win(ses.ts_F), in_win(vd['ts'].to_numpy()), in_win(bd['ts'].to_numpy())

panels = [('Population activity\n(mean deconv, z)', None),
          ('Running speed\n(cm/s)', (bd['ts'], bd['runspeed'], iB, 'saddlebrown')),
          ('Face motion\nenergy (a.u.)', (vd['ts'], vd['motionenergy'], iV, 'teal')),
          ('Pupil area\n(pixels$^2$)', (vd['ts'], vd['pupil_area'], iV, 'purple')),
          ('Pupil x-pos\n(pixels)', (vd['ts'], vd['pupil_xpos'], iV, 'indigo')),
          ('Pupil y-pos\n(pixels)', (vd['ts'], vd['pupil_ypos'], iV, 'plum'))]
fig, axes = plt.subplots(len(panels), 1, figsize=(10, 9), sharex=True)
for ax, (label, item) in zip(axes, panels):
    if item is None:
        for area in areas:
            popact = ses.calciumdata.iloc[:, (cd['roi_name'] == area).to_numpy()].mean(axis=1).to_numpy()
            popact = (popact - popact.mean()) / popact.std()
            ax.plot(ses.ts_F[iF] - t0, popact[iF], color=clr_areas[area], lw=0.8, label=area)
        ax.legend(fontsize=7, frameon=False, loc='upper right')
    else:
        ts, y, idx, clr = item
        ax.plot(ts.to_numpy()[idx] - t0, y.to_numpy()[idx], color=clr, lw=0.8)
    ax.set_ylabel(label, fontsize=8)
axes[-1].set_xlabel('Time in session (s)')
axes[-1].set_xlim(tb_start, tb_stop)
axes[0].set_title('%s: behavior during 5 min of image presentations' % sesname, fontsize=9)
sns.despine(fig=fig)
fig.tight_layout()
my_savefig(fig, figdir, 'Excerpt_Behavior_' + sesname)

#%% Fig 5: pupil area over the whole session (with running), its distribution, and around image onset.
pupil      = vd['pupil_area'].interpolate(limit_direction='both').to_numpy()
ts_V       = vd['ts'].to_numpy()
win        = int(np.round(1 / np.median(np.diff(ts_V))))  # 1-s running mean
pupil_s    = pd.Series(pupil).rolling(win, center=True, min_periods=1).mean().to_numpy()
run_s      = pd.Series(bd['runspeed'].to_numpy()).rolling(100, center=True, min_periods=1).mean().to_numpy()

fig = plt.figure(figsize=(11, 6))
gs  = fig.add_gridspec(2, 3)
ax  = fig.add_subplot(gs[0, :])
ax.plot((ts_V - t0) / 60, pupil_s, color='purple', lw=0.6)
ax.set_ylabel('Pupil area (px$^2$)', color='purple')
ax2 = ax.twinx()
ax2.plot((bd['ts'].to_numpy() - t0) / 60, run_s, color='saddlebrown', lw=0.4, alpha=0.6)
ax2.set_ylabel('Running speed (cm/s)', color='saddlebrown')
ax.set_xlabel('Time in session (min)')
ax.set_title('%s: pupil area (1-s mean) and running over the whole session' % sesname, fontsize=9)

ax = fig.add_subplot(gs[1, 0])
ax.hist(pupil, bins=100, color='purple')
ax.set_xlabel('Pupil area (px$^2$)')
ax.set_ylabel('Video frames')

ax = fig.add_subplot(gs[1, 1])  # pupil area vs running speed, per trial
ax.scatter(np.ravel(ses.respmat_runspeed), np.ravel(ses.respmat_pupilarea), s=2, color='k', alpha=0.2)
ax.set_xlabel('Running speed in trial (cm/s)')
ax.set_ylabel('Pupil area in trial (px$^2$)')

ax = fig.add_subplot(gs[1, 2])  # pupil change around image onset
ptensor, t_axis_V = onset_aligned(pupil[:, None], ts_V, td['tOnset'], t_pre=-0.5, t_post=1.5)
ptensor = ptensor[0] - ptensor[0][:, t_axis_V < 0].mean(axis=1, keepdims=True)  # baseline-subtract per trial
m, s    = ptensor.mean(axis=0), ptensor.std(axis=0) / np.sqrt(len(ptensor))
ax.axvspan(0, np.median(td['tOffset'] - td['tOnset']), color='0.9', zorder=0)
ax.plot(t_axis_V, m, color='purple')
ax.fill_between(t_axis_V, m - s, m + s, color='purple', alpha=0.3, lw=0)
ax.set_xlabel('Time from image onset (s)')
ax.set_ylabel('$\\Delta$ pupil area (px$^2$)')
sns.despine(fig=fig, right=False)
fig.tight_layout()
my_savefig(fig, figdir, 'PupilArea_' + sesname)
