# -*- coding: utf-8 -*-
"""
Saving and loading of the preprocessed IM sessions built by 1_scripts/00_datasets/00a_create_datasets.py.

Each session is a pickled Session object in its own .npz file in 2_pipeline/00a_create_datasets/out/,
named dataset_IM_<calciumversion>_<session_id>.npz (local only, not committed). Analyses start from these
instead of re-reading the Procdata CSVs:

    from utils.datasets import load_dataset
    sessions, nSessions = load_dataset()                                   # all sessions
    sessions, nSessions = load_dataset(session_ids=['LPE11086_2023_12_16'])
"""
import os
import glob
import numpy as np

from utils.paths import pipeline_dir

DATASETS_SCRIPT = '00a_create_datasets'


def datasets_dir(create=True):
    """Folder holding the per-session .npz files written by 00a_create_datasets.py."""
    return pipeline_dir(DATASETS_SCRIPT, 'out', create=create)


def session_path(session_id, calciumversion='deconv', protocol='IM'):
    return os.path.join(datasets_dir(), 'dataset_%s_%s_%s.npz' % (protocol, calciumversion, session_id))


def save_session(ses, calciumversion='deconv'):
    """Pickle one Session object to 2_pipeline/00a_create_datasets/out/dataset_<protocol>_<calciumversion>_<id>.npz.
    <id> is sessiondata['session_id'] (animal_date, e.g. LPE11086_2023_12_16); Session.session_id is only the date."""
    sid  = ses.sessiondata['session_id'][0]
    path = session_path(sid, calciumversion, ses.protocol)
    np.savez(path, session=np.array([ses], dtype=object), allow_pickle=True)
    print('Saved %s to %s' % (sid, path))
    return path


def available_sessions(calciumversion='deconv', protocol='IM'):
    """Session ids that have a saved dataset file."""
    prefix = 'dataset_%s_%s_' % (protocol, calciumversion)
    files = sorted(glob.glob(os.path.join(datasets_dir(), prefix + '*.npz')))
    return [os.path.basename(f)[len(prefix):-len('.npz')] for f in files]


def load_dataset(session_ids=None, calciumversion='deconv', protocol='IM'):
    """Load saved sessions (all if session_ids is None). Returns (sessions, nSessions)."""
    if session_ids is None:
        session_ids = available_sessions(calciumversion, protocol)
        if not session_ids:
            raise FileNotFoundError('No datasets in %s: run 1_scripts/00_datasets/00a_create_datasets.py first'
                                    % datasets_dir())
    sessions = []
    for sid in session_ids:
        path = session_path(sid, calciumversion, protocol)
        if not os.path.exists(path):
            raise FileNotFoundError('%s not found: run 1_scripts/00_datasets/00a_create_datasets.py' % path)
        sessions.append(np.load(path, allow_pickle=True)['session'][0])
    return sessions, len(sessions)
