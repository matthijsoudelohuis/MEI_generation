"""
First step of the model pipeline: converts the IM sessions in data.INPUT_FOLDER (Procdata) into the Sensorium
file tree that the dataloaders read, in <RUN_FOLDER>/data_preprocessed/.
Per session and trial it saves the image (right half, 68 x 135 pixels), the deconvolved responses of the neurons
of current_vals.data.area_of_interest, the behavior (pupil area, its derivative, running speed) and the pupil
center, with statistics per variable in meta/ and neuron and trial info (including train/validation/test tiers).
It also saves a starting RF position per neuron from the response-triggered average image (meta/neurons/rf_data.pt)
for the readout. Settings come from run_config.yaml; the run folder is deleted first.
Matthijs Oude Lohuis (2023, Champalimaud Center) and Anastasia Simonoff (2024, BCCN Berlin).
"""

import os
import logging
from sklearn.preprocessing import normalize
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as st
from scipy import ndimage
from tqdm.auto import tqdm
import sys
from utils.sensorium.utility.training import read_config
from utils.session_info import load_sessions
from utils.imagelib import load_natural_images
from utils.tuning import mean_resp_image
from utils.explorefigs import *
from utils.get_data_folder import get_local_drive
import shutil
import torch

# Set working directory to root of repo
from utils.paths import goto_repo_root  # repo root from the installed package, not from the cwd
current_path = goto_repo_root()

# If you want to save a subset of the data, define these manually here. All three variables have to be defined. Else, leave this blank

# session_list = np.array([['LPE10885', '2023_10_20']])
# session_list = np.array(session_list)
# folders = [os.path.join(INPUT_FOLDER, 'LPE10885')]
# files = [[folder, os.path.join(folder, '2023_10_20')]
#          for folder in folders]

run_config = read_config('run_config.yaml') # Must be set
print(run_config)

RUN_NAME = run_config['current_vals']['RUN_NAME'] # MUST be set. Creates a subfolder in the runs folder with this name, containing data, saved models, etc. IMPORTANT: all values in this folder WILL be deleted.
RUN_FOLDER = run_config['current_vals']['RUN_FOLDER']

keep_behavioral_info = run_config['data']['keep_behavioral_info']
area_of_interest = run_config['current_vals']['data']['area_of_interest']
sessions_to_keep = run_config['data']['sessions_to_keep']
INPUT_FOLDER = run_config['data']['INPUT_FOLDER']
OUTPUT_FOLDER = f'{RUN_FOLDER}/data_preprocessed' # relative to molanalysis root folder

if run_config['ASK_FOR_CONFIRMATION']:
    input(f'RUN_NAME: {RUN_NAME}\n\nINPUT FOLDER: {INPUT_FOLDER}\n\nThis will delete all files in the {RUN_FOLDER} folder. Press Enter to continue or Ctrl+C to cancel.')
else:
    print(f'RUN_NAME: {RUN_NAME}\n\nINPUT FOLDER: {INPUT_FOLDER}\n\nThis will delete all files in the {RUN_FOLDER} folder. Automatically continuing...')

# Set up logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(pathname)s - %(message)s', handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# Create a StreamHandler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)  # Set the logging level for the handler
# Create a Formatter and attach it to the handler
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(pathname)s - %(message)s')
console_handler.setFormatter(formatter)
# Add the handler to the logger
logger.addHandler(console_handler)

logger.info('Current working directory: %s', os.getcwd())

# TODO: Fix this so it outputs correctly during figure generation
rmap_logger = logging.getLogger('rastermap')
rmap_logger.setLevel(logging.WARNING)
rmap_logger.addHandler(console_handler)
rmap_logger.propagate = False

# Updated by Anastasia Simonoff for her local computer, etc. This should be updated for your local computer, too.

savedir = os.path.join(get_local_drive(
), 'Users\\asimo\\Documents\\BCCN\\Lab Rotations\\Petreanu Lab\\Figures\\Images' if os.environ['USERDOMAIN'] == 'ULTINTELLIGENCE' else 'OneDrive\\PostDoc\\Figures\\Images\\')
logger.info(f'Saving figures to {savedir}')

# INPUT_FOLDER = '../sensorium/notebooks/data/IM_prezipped'
# Add Add folders two levels deep from INPUT_FOLDER into a list

# delete all files in the run folder
if os.path.exists(RUN_FOLDER):
    print(f'Deleting existing folder {RUN_FOLDER}')
    shutil.rmtree(RUN_FOLDER)
else:
    os.makedirs(RUN_FOLDER, exist_ok=True)

# Delete anything in OUTPUT_FOLDER
try:
    shutil.rmtree(OUTPUT_FOLDER)
except FileNotFoundError:
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
# test if folders already defined 
try: 
    folders
except NameError:
    # First level
    folders = [os.path.join(INPUT_FOLDER, name) for name in os.listdir(
        INPUT_FOLDER) if os.path.isdir(os.path.join(INPUT_FOLDER, name)) and not "merged_data" in name]
    folders = [x.replace("\\", "/") for x in folders]
    # Second level
    files = [[folder, os.path.join(folder, name).replace('\\', '/')] for folder in folders for name in os.listdir(
        folder) if os.path.isdir(os.path.join(folder, name)) and not "merged_data" in name]
    # only get last value after /
    session_list = [[folder.split("/")[-1], name.split("/")[-1]]
                    for folder, name in files]

    # drop ['LPE10919', '2023_11_08'] because the data is not converted yet
    session_list = [x for x in session_list if x != ['LPE10919', '2023_11_08']]
    print(session_list)

if not isinstance(sessions_to_keep, str):
    sessions_to_keep = [tuple(x) for x in sessions_to_keep]
    session_list = [tuple(x) for x in session_list]
    session_list = [x for x in session_list if x in sessions_to_keep]
    session_list = [list(x) for x in session_list]
elif sessions_to_keep == 'all':
    pass

session_list = np.array(session_list)

# Load one session including raw data: ################################################
# example session with good responses

# Load sessions lazy: (no calciumdata, behaviordata etc.,)
sessions, nSessions = load_sessions(protocol='IM', session_list=session_list, data_folder=INPUT_FOLDER)

# Load proper data and compute average trial responses:
for ises in tqdm(range(nSessions)):    # iterate over sessions

    os.makedirs(os.path.join(OUTPUT_FOLDER, session_list[ises][0], session_list[ises][1], 'data'), exist_ok=True)

    sessions[ises].load_respmat(calciumversion='deconv', keepraw=True)

    # Save respmat
    # np.save(os.path.join(files[ises][1], 'respmat.npy'), sessions[ises].respmat)
    np.save(os.path.join(OUTPUT_FOLDER, session_list[ises][0], session_list[ises][1], 'data', 'respmat.npy'), sessions[ises].respmat)

# Load all IM sessions including raw data: ################################################
# sessions,nSessions   = filter_sessions(protocols = ['IM'])
# for ises in range(nSessions):    # iterate over sessions
#     sessions[ises].load_respmat(calciumversion='deconv',keepraw=False)

def replace_nan_with_avg(arr):
    """Fill NaNs along axis 0, separately for every column: linear interpolation between the nearest finite rows
    (a single NaN gets the average of its two neighbors), the nearest finite value at the start and end.
    Columns without any finite value stay NaN. Works on 1D and 2D arrays; returns a copy."""
    arr = np.array(arr, dtype=float)  # copy
    flat = arr.reshape(arr.shape[0], -1)
    idx = np.arange(flat.shape[0])
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.any() and not ok.all():
            col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
    return flat.reshape(arr.shape)

# Save behavior data in sensorium format

idx_to_delete = []

for i, (sess, sess_obj) in enumerate(zip(session_list, sessions)):
    folder_base = f'{OUTPUT_FOLDER}/{sess[0]}/{sess[1]}'

    pupil_size = sess_obj.respmat_pupilarea.reshape(-1, 1)
    change_of_pupil_size = sess_obj.respmat_pupilareaderiv.reshape(-1, 1)
    locotomion_speed = sess_obj.respmat_runspeed.reshape(-1, 1)

    # Data
    folder = f'{folder_base}/data/behavior'
    os.makedirs(folder, exist_ok=True)

    if np.isnan(pupil_size).all() or np.isnan(change_of_pupil_size).all() or np.isnan(locotomion_speed).all():
        logger.warning(
            f'All values in behavior data for session {sess[0]}/{sess[1]} are NaN. Session is left out of this run (its data in INPUT_FOLDER is kept).')
        # Drop session from list
        # session_list = np.delete(session_list, i, axis=0)
        # sessions = np.delete(sessions, i, axis=0)
        idx_to_delete.append(i)
        # Remove only this run's converted copy; the session's data in INPUT_FOLDER (Procdata) is never touched.
        shutil.rmtree(folder_base, ignore_errors=True)
        continue

    behavior = np.hstack((pupil_size, change_of_pupil_size, locotomion_speed))
    if keep_behavioral_info:
        behavior = replace_nan_with_avg(behavior)
        assert not np.isnan(behavior).any(), 'There are still NaN values in the behavior data'
    else:
        behavior = np.random.default_rng().normal(size=behavior.shape)

    for i in tqdm(range(behavior.shape[0])):
        np.save(f'{folder}/{i}.npy', behavior[i, :])

    # Meta
    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/behavior/all'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(behavior, axis=0)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(behavior, axis=0)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(behavior, axis=0)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(behavior, axis=0)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(behavior, axis=0)
    np.save(f'{folder}/median.npy', median)

    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/behavior/stimulus_Frame'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(behavior, axis=0)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(behavior, axis=0)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(behavior, axis=0)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(behavior, axis=0)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(behavior, axis=0)
    np.save(f'{folder}/median.npy', median)

logger.warning(f'Removing sessions idx = {idx_to_delete} from sessions lists.')
session_list = np.delete(session_list, idx_to_delete, axis=0)
sessions = np.delete(sessions, idx_to_delete, axis=0)

### Load the natural images:
# natimgdata = load_natural_images(onlyright=True)
natimgdata = load_natural_images()
natimgdata = natimgdata[:, natimgdata.shape[1]//2:, :]  # Only take the right half

# Save natimgdata in sensorium format

for sess, sess_obj in zip(session_list, sessions):
    folder_base = f'{OUTPUT_FOLDER}/{sess[0]}/{sess[1]}'

    folder = f'{folder_base}/data/images'
    os.makedirs(folder, exist_ok=True)

    image_idxs = sess_obj.trialdata['ImageNumber'].values

    for i, imgidx in tqdm(enumerate(image_idxs), total=len(image_idxs)):
        file_name = f'{folder}/{i}.npy'
        img = natimgdata[:, :, imgidx]
        img = np.reshape(img, (-1, img.shape[0], img.shape[1]))
        np.save(file_name, img)  # hacky but works

    # Meta
    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/images/all'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(natimgdata)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(natimgdata)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(natimgdata)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(natimgdata)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(natimgdata)
    np.save(f'{folder}/median.npy', median)

    # Meta
    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/images/stimulus_Frame'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(natimgdata)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(natimgdata)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(natimgdata)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(natimgdata)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(natimgdata)
    np.save(f'{folder}/median.npy', median)

# Save pupil center data in sensorium format

for sess, sess_obj in zip(session_list, sessions):
    folder_base = f'{OUTPUT_FOLDER}/{sess[0]}/{sess[1]}'
    folder = f'{folder_base}/data/pupil_center'
    os.makedirs(folder, exist_ok=True)
    pupil_x = sess_obj.respmat_pupilx.reshape(-1, 1)
    pupil_y = sess_obj.respmat_pupily.reshape(-1, 1)

    pupil_center = np.hstack((pupil_x, pupil_y))

    if keep_behavioral_info:
        pupil_center = replace_nan_with_avg(pupil_center)
        assert not np.isnan(pupil_center).any(), f'Pupil x or y is all NaN in session {sess[0]}/{sess[1]}'
    else:
        pupil_center = np.random.default_rng().normal(size=pupil_center.shape)

    for i in tqdm(range(pupil_center.shape[0])):
        np.save(f'{folder}/{i}.npy', pupil_center[i, :])

    # Meta
    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/pupil_center/all'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(pupil_center, axis=0)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(pupil_center, axis=0)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(pupil_center, axis=0)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(pupil_center, axis=0)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(pupil_center, axis=0)
    np.save(f'{folder}/median.npy', median)

    # Meta
    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/pupil_center/stimulus_Frame'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(pupil_center, axis=0)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(pupil_center, axis=0)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(pupil_center, axis=0)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(pupil_center, axis=0)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(pupil_center, axis=0)
    np.save(f'{folder}/median.npy', median)

# Add neuron data

for sess, sess_obj in zip(session_list, sessions):
    folder_base = f'{OUTPUT_FOLDER}/{sess[0]}/{sess[1]}'
    folder = f'{folder_base}/meta/neurons'
    os.makedirs(folder, exist_ok=True)

    celldata = sess_obj.celldata.copy()

    # layer
    # V1
    celldata.loc[(celldata['roi_name'] == 'V1') & (
        celldata['depth'] < 250), 'layer'] = 'L2/3'
    celldata.loc[(celldata['roi_name'] == 'V1') & (
        celldata['depth'] >= 250) & (celldata['depth'] < 350), 'layer'] = 'L4'
    celldata.loc[(celldata['roi_name'] == 'V1') & (
        celldata['depth'] >= 350), 'layer'] = 'L5/6'

    # PM
    celldata.loc[(celldata['roi_name'] == 'PM') & (
        celldata['depth'] < 250), 'layer'] = 'L2/3'
    celldata.loc[(celldata['roi_name'] == 'PM') & (
        celldata['depth'] >= 250) & (celldata['depth'] < 325), 'layer'] = 'L4'
    celldata.loc[(celldata['roi_name'] == 'PM') & (
        celldata['depth'] >= 325), 'layer'] = 'L5'
    
    celldata = celldata.loc[celldata['roi_name'] == area_of_interest] if area_of_interest is not None else celldata
    
    # Save celldata to obj
    sess_obj.celldata = celldata.copy()

    num_neurons = len(celldata)
    
    # layer
    np.save(f'{folder}/layer.npy',
            celldata['layer'].to_numpy(dtype='<U32'))
    
    # animal ids
    np.save(f'{folder}/animal_ids.npy',
            np.full((num_neurons, ), sess_obj.animal_id, dtype='<U32'))

    # area
    np.save(f'{folder}/area.npy',
            celldata['roi_name'].to_numpy(dtype='<U32'))

    # cell motor coordinates
    np.save(f'{folder}/cell_motor_coordinates.npy',
            celldata[['xloc', 'yloc', 'depth']].to_numpy(dtype=int))

    # scan idx
    np.save(f'{folder}/scan_idx.npy',
            np.full((num_neurons, ), 0))

    # sessions
    np.save(f'{folder}/sessions.npy',
            celldata['session_id'].to_numpy(dtype='<U32'))

    # unit ids
    np.save(f'{folder}/unit_ids.npy',
            celldata['cell_id'].to_numpy(dtype='<U32'))

# Save responses in sensorium format

for sess, sess_obj in zip(session_list, sessions):
    folder_base = f'{OUTPUT_FOLDER}/{sess[0]}/{sess[1]}'
    folder = f'{folder_base}/data/responses'
    os.makedirs(folder, exist_ok=True)

    responses = sess_obj.respmat
    responses = replace_nan_with_avg(responses.T).T  # neurons x trials: fill along trials, per neuron

    celldata = sess_obj.celldata.copy()

    responses = responses[celldata.index.values]

    sess_obj.respmat = responses

    for i in tqdm(range(responses.shape[1])):
        np.save(f'{folder}/{i}.npy', responses[:, i])

    # Meta
    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/responses/all'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(responses, axis=1)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(responses, axis=1)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(responses, axis=1)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(responses, axis=1)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(responses, axis=1)
    np.save(f'{folder}/median.npy', median)

    # Meta
    # There is also a /stimulus_Frame, but I'm not sure what the difference is
    folder = f'{folder_base}/meta/statistics/responses/stimulus_Frame'
    os.makedirs(folder, exist_ok=True)

    # Mean
    mean = np.mean(responses, axis=1)
    np.save(f'{folder}/mean.npy', mean)

    # Std
    std = np.std(responses, axis=1)
    np.save(f'{folder}/std.npy', std)

    # Min
    min = np.min(responses, axis=1)
    np.save(f'{folder}/min.npy', min)

    # Max
    max = np.max(responses, axis=1)
    np.save(f'{folder}/max.npy', max)

    # Median
    median = np.median(responses, axis=1)
    np.save(f'{folder}/median.npy', median)

def calculate_tiers(num_images):
    # Split into train/test/validate
    idxs = np.arange(num_images)
    np.random.shuffle(idxs)
    train_idxs = idxs[:int(num_images * 0.75)]
    test_idxs = idxs[int(num_images * 0.75):int(num_images * 0.916)]
    validate_idxs = idxs[int(num_images * 0.916):]
    return train_idxs, test_idxs, validate_idxs

# Add trial data

for sess, sess_obj in zip(session_list, sessions):
    folder_base = f'{OUTPUT_FOLDER}/{sess[0]}/{sess[1]}'
    folder = f'{folder_base}/meta/trials'
    os.makedirs(folder, exist_ok=True)

    trial_data = sess_obj.trialdata.copy()
    num_trials = trial_data.shape[0]

    # album
    # ???
    np.save(f'{folder}/album.npy',
            np.full((num_trials,), 'UNK', dtype='<U32'))

    # animal id
    np.save(f'{folder}/animal_id.npy',
            np.full((num_trials,), sess_obj.animal_id, dtype='<U32'))

    # condition hash
    # ???
    np.save(f'{folder}/condition_hash.npy',
            np.full((num_trials,), 'UNK', dtype='<U32'))

    # frame image class
    # ???
    np.save(f'{folder}/frame_image_class.npy',
            np.full((num_trials,), 'UNK', dtype='<U32'))

    # frame image id
    np.save(f'{folder}/frame_image_id.npy', trial_data['ImageNumber'].values)

    # frame last flip
    # ???
    np.save(f'{folder}/frame_last_flip.npy',
            np.full((num_trials,), 0))

    # frame pre blank period
    trial_data['tOnset'] = pd.to_datetime(trial_data['tOnset'], unit='s')
    trial_data['tOffset'] = pd.to_datetime(trial_data['tOffset'], unit='s')
    trial_data['presentationTime'] = trial_data['tOffset'] - \
        trial_data['tOnset']

    # calculate inter image interval
    trial_data['tOffset_prev'] = trial_data['tOffset'].shift(1)
    trial_data['tIntertrial'] = trial_data['tOnset'] - \
        trial_data['tOffset_prev']
    trial_data['tIntertrial'].fillna(pd.Timedelta(seconds=0.5), inplace=True)
    trial_data['tIntertrial'] = trial_data['tIntertrial'].dt.total_seconds()
    np.save(f'{folder}/frame_pre_blank_period.npy',
            trial_data['tIntertrial'].values)

    # frame presentation time
    np.save(f'{folder}/frame_presentation_time.npy',
            trial_data['presentationTime'].dt.total_seconds())

    # frame_trial_ts
    np.save(f'{folder}/frame_trial_ts.npy', trial_data['tOnset'].apply(
        lambda x: f"Timestamp('{x}')").to_numpy(dtype='<U32'))

    # scan_idx
    # ???
    np.save(f'{folder}/scan_idx.npy',
            np.full((num_trials,), 0))

    # session
    np.save(f'{folder}/session.npy',
            np.full((num_trials,), sess_obj.session_id))

    # tiers
    trial_data['ImageCount'] = trial_data['ImageNumber'].map(
        trial_data['ImageNumber'].value_counts())
    trial_data['ImagePresentation'] = trial_data.groupby(
        'ImageNumber').cumcount() + 1

    # Assign tiers to images
    for i, group in trial_data.groupby('ImageCount'):
        for j, group2 in group.groupby('ImagePresentation'):
            train_idxs, test_idxs, validate_idxs = calculate_tiers(
                group2.shape[0])

            # Update indices
            train_idxs = group2.index[train_idxs]
            test_idxs = group2.index[test_idxs]
            validate_idxs = group2.index[validate_idxs]

            # assign to tiers
            trial_data.loc[train_idxs, 'tiers'] = 'train'
            trial_data.loc[test_idxs, 'tiers'] = 'test'
            trial_data.loc[validate_idxs, 'tiers'] = 'validation'

    np.save(f'{folder}/tiers.npy',
            trial_data['tiers'].to_numpy(dtype='<U32'))

    # trial_idx
    np.save(f'{folder}/trial_idx.npy', trial_data['TrialNumber'].values)

# Calculate mean activity

def get_response_triggered_image(ses, natimgdata):
    
    respmean,imageids   = mean_resp_image(ses)

    N                   = np.shape(ses.respmat)[0]

    # Compute response triggered average image:
    ses.RTA             = np.empty((*np.shape(natimgdata)[:2], N))
    weight_sums = np.sum(respmean, axis = 1)
    ses.RTA = np.tensordot(natimgdata[:,:,imageids], respmean, axes=([2], [1])) / weight_sums
        
    return ses

for sess, sess_obj in zip(session_list, sessions):

    sess_obj.celldata['rf_az_F'] = sess_obj.celldata['rf_el_F'] = sess_obj.celldata['rf_r2_F'] = np.nan

    az_lims = [-1, 1]
    el_lims = [-1, 1] # for converting to mean neuronal activity for gaussian.py

    if not hasattr(sess_obj,'RTA'):
        sess_obj         = get_response_triggered_image(sess_obj, natimgdata)

    ypix,xpix,N = np.shape(sess_obj.RTA)
    xmap        = np.linspace(*az_lims,xpix)
    ymap        = np.linspace(*el_lims,ypix)
    # N = 100
    zthr        = 3
    rf_data     = pd.DataFrame(data=np.full((N,2),np.nan),columns=['rf_az_F','rf_el_F'])

    for iN in range(N):
        dev = zscore(sess_obj.RTA[:, :, iN].copy()-128,axis=None)
        dev[np.abs(dev)<zthr]=0
        if np.any(dev):
            (y, x) = np.round(ndimage.center_of_mass(np.abs(dev))).astype(int) # have to flip x and y because this gives row and column instead of x and y in image space
            rf_data.loc[iN,'rf_az_F'] = xmap[x]
            rf_data.loc[iN,'rf_el_F'] = ymap[y]

    # Save rf_data
    out_mat = rf_data.to_numpy()
    out_mat = replace_nan_with_avg(out_mat)

    # assert there are no nan values
    # assert not np.isnan(out_mat).any(), f'There are still NaN values in the rf_data for session {sess[0]}/{sess[1]}'
    if np.isnan(out_mat).any():
        print(f'There are still {np.sum(np.isnan(out_mat))} NaN values in the rf_data for session {sess[0]}/{sess[1]}')
        print(f'NaN indices, {np.argwhere(np.isnan(out_mat))}')

    # Reshape to (1, N, 1, 2)
    # out_mat = np.expand_dims(out_mat, axis=0)
    # out_mat = np.expand_dims(out_mat, axis=2)
    
    # to torch tensor
    out_mat = torch.tensor(out_mat, dtype=torch.float32)
    # save
    folder = f'{OUTPUT_FOLDER}/{sess[0]}/{sess[1]}/meta/neurons'
    os.makedirs(folder, exist_ok=True)
    torch.save(out_mat, f'{folder}/rf_data.pt')