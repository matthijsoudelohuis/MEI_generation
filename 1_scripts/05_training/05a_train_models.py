"""
Trains the model ensemble of a run: runs 05b_train_model.py once per member (dev.num_models in run_config.yaml,
at most 5). Member i uses model_configs/config_m4_ens<i>.yaml, with its own seed and ensemble tier, and the data
in <RUN_FOLDER>/data from 04b. Each trained model is saved in <RUN_FOLDER>/config_m4_ens<i>/. Needs a GPU.
"""

import os 
import sys
import subprocess
from utils.sensorium.utility.training import read_config

# Set working directory to root of repo
from utils.paths import goto_repo_root  # repo root from the installed package, not from the cwd
current_path = goto_repo_root()

run_config = read_config('run_config.yaml') # Must be set

RUN_NAME = run_config['current_vals']['RUN_NAME'] # MUST be set. Creates a subfolder in the runs folder with this name, containing data, saved models, etc. IMPORTANT: all values in this folder WILL be deleted.
RUN_FOLDER = run_config['current_vals']['RUN_FOLDER']
num_models = run_config['dev']['num_models']

print(f'Starting training for {RUN_NAME}')

failed = []
for i in range(num_models):
    result = subprocess.run([sys.executable, '1_scripts/05_training/05b_train_model.py', \
                    '-m', f'config_m4_ens{i}', \
                    '-l', RUN_FOLDER, \
                    '-dl', f'{RUN_FOLDER}/data', \
                    '-iwm', str(True) if run_config['model']['init_w_mean_activity'] else str(False)])
    if result.returncode != 0:
        print(f'Training config_m4_ens{i} FAILED (exit code {result.returncode}); continuing with the next model')
        failed.append(i)

if failed:
    raise RuntimeError(f'Training failed for ensemble members {failed} of {RUN_NAME}: see the output above. '
                       f'06a/07a need all {num_models} models in {RUN_FOLDER}/config_m4_ens<i>/.')
print(f'All {num_models} models of {RUN_NAME} trained')