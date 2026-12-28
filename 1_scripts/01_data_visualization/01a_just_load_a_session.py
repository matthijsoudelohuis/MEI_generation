"""
Loads one example natural-image (IM) session and prints how its data is organized, without plots.
It first gives an overview of all IM sessions: the number of images and repeats (2800 images shown twice, or
from 2024_02 on 2300 twice and 100 ten times) and which sessions also have sparse-noise RF mapping.
It then walks through sessiondata, trialdata (image onsets, image identity, repeats), celldata, and the
calcium, behavior and video data of the example session. Plots of the traces are in 01b.
"""

#%%
from utils.paths import goto_repo_root
goto_repo_root()
import os
import numpy as np
import pandas as pd
from utils.session_info import load_sessions, filter_sessions
from utils.psth import compute_respmat

# Notes: a session is a Session object (utils/session.py) with pandas tables read from
# <Procdata>/IM/<animal_id>/<session_date>/*.csv:
#     sessiondata   one row: metadata of the session (animal, areas, imaging rate, ...)
#     trialdata     one row per trial (= one image presentation)
#     celldata      one row per neuron (area, labeling, position, depth, RF fit, ...)
#     calciumdata   imaging frames x neurons (deconvolved or dF/F), timestamps in ts_F
#     behaviordata  running speed (and corridor position) at 100 Hz
#     videodata     face camera: motion energy, video PCs, pupil area and position
# The lazy load gives the first three; the heavy tables are loaded on request.

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 12)

protocol        = 'IM'
session_list    = np.array([['LPE11086', '2023_12_16']])  # [animal_id, session_date]

#%% Overview of all IM sessions (lazy load of every session: sessiondata, trialdata, celldata):
allsessions, nAll = filter_sessions(protocols=protocol)
rows = []
for s in allsessions:
    reps     = s.trialdata['ImageNumber'].value_counts()             # showings per image
    raw_cols = pd.read_csv(os.path.join(s.data_folder, 'celldata.csv'), nrows=0).columns
    rows.append({'session_id':      s.sessiondata['session_id'][0],
                 'n_trials':        len(s.trialdata),
                 'n_images':        len(reps),
                 'repeats':         ', '.join('%d images x%d' % (n, r) for r, n in reps.value_counts().sort_index().items()),
                 'n_neurons':       len(s.celldata),
                 'IM_RF':           os.path.exists(os.path.join(s.data_folder, 'IMrfdata.csv')),
                 'RF_mapping':      'rf_r2_F' in raw_cols})
overview = pd.DataFrame(rows)
print('\n===== %d IM sessions =====' % nAll)
print(overview.to_string(index=False))

# Image set: earlier sessions show 2800 images twice; later ones 2400 images: 2300 twice and 100 ten times
# (the 100 often-repeated images allow trial-to-trial variability estimates per image).
has10 = overview['repeats'].str.contains('x10')
print('\nSessions with 100 images x10 repeats: %s' % ', '.join(overview.loc[has10, 'session_id']))
print('Sessions with every image x2:          %s' % ', '.join(overview.loc[~has10, 'session_id']))

# RFs: IMrfdata.csv (IM_RF) holds RFs estimated from the natural-image responses (rf_az_F, rf_el_F, rf_sz_F,
# rf_p_F). RF_mapping: Gaussian RF fits from a separate RF-mapping protocol on the same day,
# stored in celldata.csv itself (rf_az/el/sx/sy/r2 for F, Fneu, and in some sessions Fsmooth).
print('\nSessions with RF mapping (fits in celldata.csv): %s'
      % ', '.join(overview.loc[overview['RF_mapping'], 'session_id']))
for i, row in overview[overview['RF_mapping']].iterrows():
    s        = allsessions[i]   # overview rows are in the order of allsessions
    raw      = pd.read_csv(os.path.join(s.data_folder, 'celldata.csv'), usecols=['rf_r2_F'])
    pmaps    = os.path.exists(os.path.join(s.data_folder, 'RF_F_pmaps_on.npy'))
    print('  %s: %d of %d neurons with an RF fit (rf_r2_F not NaN); RF p-value maps (RF_F_pmaps_*.npy): %s'
          % (row['session_id'], raw['rf_r2_F'].notna().sum(), len(raw), pmaps))
    if row['IM_RF']:
        # Session.load_data joins IMrfdata onto celldata with lsuffix='_old': in this session rf_az_F/rf_el_F
        # become the natural-image RF and the mapped ones are renamed rf_az_F_old/rf_el_F_old, while
        # rf_sx_F/rf_sy_F/rf_r2_F stay from the mapping. Use the _old columns for the mapped RF position.
        print('    NB: also has IMrfdata.csv -> after loading, rf_az_F/rf_el_F are the natural-image RF, '
              'the mapped RF is in rf_az_F_old/rf_el_F_old')

#%% Lazy load of one example session:
sessions, nSessions = load_sessions(protocol, session_list)
ses = sessions[0]

#%% Session metadata (one row):
sd = ses.sessiondata
print('\n===== sessiondata =====')
print('session:            %s (protocol %s)' % (sd['session_id'][0], sd['protocol'][0]))
print('imaged areas:       %s' % ', '.join(str(sd['ROI%d_area' % i][0]) for i in range(1, 5)
                                         if 'ROI%d_area' % i in sd and pd.notna(sd['ROI%d_area' % i][0])))
print('imaging rate:       %.2f Hz per plane, %d planes' % (sd['fs'][0], sd['nplanes'][0]))
print('video rate:         %d Hz' % sd['video_fs'][0])
print('session duration:   %.1f min' % ((sd['tEnd'][0] - sd['tStart'][0]) / 60))
print('indicator:          %s, age %d days' % (sd['calcium_indicator'][0], sd['age_in_days'][0]))

#%% Trials: one row per image presentation.
td = ses.trialdata
print('\n===== trialdata: %d trials x %d columns =====' % td.shape)
print(td.head())

# Stimulus onset and offset times (s, same clock as imaging, behavior and video timestamps):
print('\nStimulus onsets  (tOnset):', td['tOnset'].to_numpy()[:5], '...')
print('Stimulus offsets (tOffset):', td['tOffset'].to_numpy()[:5], '...')
stimdur = td['tOffset'] - td['tOnset']
iti     = td['tOnset'].iloc[1:].to_numpy() - td['tOffset'].iloc[:-1].to_numpy()
print('Image on for %.3f s (median), gray in between for %.3f s (median); trial every %.3f s'
      % (np.median(stimdur), np.median(iti), np.median(np.diff(td['tOnset']))))

# Image identity: index into the natural image set (naturalimages/images_natimg2800_all.mat):
print('\nImage identity (ImageNumber) of the first trials:', td['ImageNumber'].to_numpy()[:10])
nreps = td['ImageNumber'].value_counts()
print('%d unique images (range %d-%d); repetitions per image: %s'
      % (len(nreps), td['ImageNumber'].min(), td['ImageNumber'].max(),
         dict(nreps.value_counts().sort_index())))
# Each image is shown twice; check whether the second showing is in a separate block:
firstshow = ~td['ImageNumber'].duplicated()
print('First showing of every image in trials 0-%d, repeats after that: %s'
      % (firstshow.sum() - 1, bool(firstshow.iloc[:firstshow.sum()].all())))

#%% Cells: one row per neuron.
cd = ses.celldata
print('\n===== celldata: %d neurons x %d columns =====' % cd.shape)
print('columns:', list(cd.columns))
print('\nNeurons per area and label (labeled = projection neuron, tdTomato+):')
print(pd.crosstab(cd['roi_name'], cd['labeled'], margins=True))
print('\nNeurons per imaging plane (plane_idx) and depth (um):')
print(cd.groupby(['roi_name', 'plane_idx'])['depth'].agg(['first', 'count']))
print('\ncell_id (used to name MEIs):', cd['cell_id'].iloc[0])
if 'rf_az_F' in cd:
    print('RF fit from IMrfdata.csv: azimuth/elevation/size (deg), p-value; %d of %d neurons with p<0.05'
          % ((cd['rf_p_F'] < 0.05).sum(), len(cd)))

#%% Full load: also the calcium imaging, behavioral and video data (slow, several GB of csv).
# calciumversion: 'deconv' (deconvolved, ~0.5 GB) or 'dF' (dF/F, ~2 GB)
sessions, nSessions = load_sessions(protocol, session_list, load_behaviordata=True,
                                    load_calciumdata=True, load_videodata=True, calciumversion='deconv')
ses = sessions[0]

#%% Calcium data: imaging frames x neurons, columns in the same order as celldata rows.
T, N = ses.calciumdata.shape
print('\n===== calciumdata (deconv): %d frames x %d neurons =====' % (T, N))
print('timestamps ts_F: %.1f to %.1f s, %.2f Hz (all planes interleaved into one rate)'
      % (ses.ts_F[0], ses.ts_F[-1], 1 / np.median(np.diff(ses.ts_F))))
print('columns match celldata rows:', N == len(ses.celldata))
print('mean activity: %.3f, fraction of frames with zero activity: %.2f'
      % (np.nanmean(ses.calciumdata.to_numpy()), np.mean(ses.calciumdata.to_numpy() == 0)))

# e.g. select the V1 neurons:
idx_V1 = ses.celldata['roi_name'].to_numpy() == 'V1'
print('V1 neurons: calciumdata.iloc[:, idx_V1] ->', ses.calciumdata.iloc[:, idx_V1].shape)

#%% Behavioral data: running wheel at 100 Hz.
bd = ses.behaviordata
print('\n===== behaviordata: %d samples, %.0f Hz =====' % (len(bd), 1 / np.median(np.diff(bd['ts']))))
print(bd.head(3))
print('running speed: median %.2f, %.0f%% of the time > 1 cm/s'
      % (np.median(bd['runspeed']), 100 * np.mean(bd['runspeed'] > 1)))
# interpolated at the imaging timestamps:
print('runspeed_F (at imaging frames):', ses.runspeed_F.shape)

#%% Video data: face camera.
vd = ses.videodata
print('\n===== videodata: %d frames, %.0f Hz =====' % (len(vd), 1 / np.median(np.diff(vd['ts']))))
print('columns: motionenergy, videoPC_0..%d, pupil_area, pupil_xpos, pupil_ypos'
      % (vd.filter(like='videoPC').shape[1] - 1))
print(vd[['ts', 'motionenergy', 'pupil_area', 'pupil_xpos', 'pupil_ypos']].describe().loc[['mean', 'std', 'min', 'max']])
print('NaN in pupil_area: %.1f%% of frames' % (100 * vd['pupil_area'].isna().mean()))

#%% Response matrix: mean activity of each neuron in a window after image onset (N neurons x K trials).
# This is what the response statistics and the model use (sessions[0].load_respmat(...) does the same,
# also for running speed, motion energy and pupil):
respmat = compute_respmat(ses.calciumdata, ses.ts_F, td['tOnset'], t_resp_start=0, t_resp_stop=0.75,
                          method='mean', subtr_baseline=False)
print('\n===== respmat: %d neurons x %d trials =====' % respmat.shape)

# Reliability: correlation of the responses to the first and second showing of each image:
imnum   = td['ImageNumber'].to_numpy()
order1  = np.where(firstshow)[0][np.argsort(imnum[firstshow])]
order2  = np.where(~firstshow)[0][np.argsort(imnum[~firstshow])]
assert np.array_equal(imnum[order1], imnum[order2])
r1, r2  = respmat[:, order1], respmat[:, order2]
rel     = np.array([np.corrcoef(r1[n], r2[n])[0, 1] for n in range(N)])
for area in np.unique(ses.celldata['roi_name']):
    idx = ses.celldata['roi_name'].to_numpy() == area
    print('%s: repeat reliability median r = %.3f, %d of %d neurons r > 0.2'
          % (area, np.nanmedian(rel[idx]), np.sum(rel[idx] > 0.2), idx.sum()))

# %%
