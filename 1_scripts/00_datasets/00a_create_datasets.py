"""
Builds the preprocessed natural-image (IM) sessions that later analyses load, one file per session
(as 01a_create_datasets in the rf-geometry repo, but per session).

For each IM session in Procdata (all neurons, no area filter, no high-pass filtering):
- deconvolved activity divided by each neuron's mean fluorescence (celldata['meanF'])
- respmat:      neurons x trials, mean activity 0-0.75 s after image onset (Session.load_respmat)
- psth:         neurons x time bins, activity around image onset (-1 to 2 s) averaged over all trials;
                t_psth: the time axis (s, nearest imaging frame to each bin)
- per trial (same window as respmat): respmat_runspeed, respmat_videome (face motion energy),
  respmat_pupilarea, respmat_pupilx, respmat_pupily (all NaN if the session has no pupil tracking)
- tuning metrics in celldata (utils.tuning.compute_tuning_wrapper, IM): tuning_SNR (Stringer 2019),
  corr_half / rel_half (correlation of the responses to the 1st and 2nd showing of each image, and its
  Spearman-Brown correction), sparseness, selectivity_index, fano_factor, gini_coefficient;
  trialdata['repetition'] (0 = first, 1 = second showing). All from respmat, so on deconv/meanF.
  Sessions from 2024_02 on show 2400 images (2300 twice, 100 ten times) instead of 2800 twice; the
  reliability metrics use the first two showings of every image.
The raw traces (calciumdata, behaviordata, videodata) are not kept. The per-trial PSTH (neurons x trials x
time) is not stored either: ~1 GB per session.
Saves to 2_pipeline/00a_create_datasets/out/dataset_IM_deconv_<session_id>.npz (local, not committed) and an
overview table sessions_overview.csv. Load with utils.datasets.load_dataset.
"""

#%%
from utils.paths import goto_repo_root
goto_repo_root()
import os
import numpy as np
import pandas as pd

from utils.session_info import filter_sessions
from utils.datasets import save_session, datasets_dir
from utils.tuning import compute_tuning_wrapper

protocol        = 'IM'
calciumversion  = 'deconv'
t_pre, t_post   = -1, 2         # s, PSTH window around image onset

def normalize_meanF(values, ses):
    """Divide activity (time x neurons) by the mean fluorescence (celldata['meanF']) of each neuron."""
    meanF = ses.celldata['meanF'].to_numpy()
    assert np.all(meanF > 0), 'meanF <= 0 for some neurons in %s' % ses.sessiondata['session_id'][0]
    return values / meanF[None, :]

def mean_psth(data, ts_F, t_onsets, t_pre=-1, t_post=2):
    """Trial-averaged activity around the onsets. data: frames x neurons. For each time bin (one imaging frame
    long) the frame nearest to onset + t is taken. Returns (neurons x bins, time axis)."""
    data    = np.asarray(data, dtype=np.float32)
    dt      = np.median(np.diff(ts_F))
    t_axis  = np.arange(t_pre, t_post + dt / 2, dt)
    psth    = np.empty((data.shape[1], len(t_axis)), dtype=np.float32)
    for it, t in enumerate(t_axis):
        idx = np.searchsorted(ts_F, np.asarray(t_onsets) + t)
        idx = np.clip(idx, 1, len(ts_F) - 1)
        idx = idx - ((np.asarray(t_onsets) + t - ts_F[idx - 1]) < (ts_F[idx] - np.asarray(t_onsets) - t))  # nearest
        psth[:, it] = data[idx].mean(axis=0)
    return psth, t_axis

#%% Sessions (lazy load: sessiondata, trialdata, celldata):
sessions, nSessions = filter_sessions(protocols=protocol)
print('%d %s sessions: %s' % (nSessions, protocol, [ses.sessiondata['session_id'][0] for ses in sessions]))

#%% Load, compute and save one session at a time:
overview = []
for ises, ses in enumerate(sessions):
    print('\n[%d/%d] %s' % (ises + 1, nSessions, ses.sessiondata['session_id'][0]))
    ses.load_respmat(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                     calciumversion=calciumversion, keepraw=True)

    # normalize by meanF (respmat is a mean over a window, so dividing it equals dividing the traces):
    ses.calciumdata     = normalize_meanF(ses.calciumdata.to_numpy(dtype=np.float32), ses)
    ses.respmat         = normalize_meanF(ses.respmat.T, ses).T.astype(np.float32)
    ses.psth, ses.t_psth = mean_psth(ses.calciumdata, ses.ts_F, ses.trialdata['tOnset'], t_pre, t_post)
    ses.sessiondata['calciumversion'] = calciumversion + '/meanF'

    # tuning metrics to the natural images, in celldata (from respmat; adds trialdata['repetition']):
    ses = compute_tuning_wrapper([ses])[0]

    pupil     = getattr(ses, 'respmat_pupilarea', None)   # all NaN in sessions without pupil tracking
    has_pupil = pupil is not None and bool(np.any(np.isfinite(pupil)))
    overview.append({'session_id': ses.sessiondata['session_id'][0], 'n_trials': len(ses.trialdata),
                     'n_images': ses.trialdata['ImageNumber'].nunique(),
                     'n_neurons': len(ses.celldata),
                     **{'n_%s' % a: int((ses.celldata['roi_name'] == a).sum()) for a in ['V1', 'PM', 'AL']},
                     'n_labeled': int((ses.celldata['labeled'] == 'lab').sum()) if 'labeled' in ses.celldata else np.nan,
                     'has_pupil': has_pupil, 'has_rf': 'rf_az_F' in ses.celldata,
                     **{'median_corr_half_%s' % a: ses.celldata.loc[ses.celldata['roi_name'] == a, 'corr_half'].median()
                        for a in ['V1', 'PM']}})

    # keep only the per-trial and trial-averaged data:
    for attr in ['calciumdata', 'behaviordata', 'videodata', 'F_chan2']:
        if hasattr(ses, attr):
            delattr(ses, attr)
    save_session(ses, calciumversion)
    sessions[ises] = None   # free memory

overview = pd.DataFrame(overview)
overview.to_csv(os.path.join(datasets_dir(), 'sessions_overview.csv'), index=False)
print(overview.to_string())

# %%
