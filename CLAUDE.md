# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Analysis of mouse visual cortex (V1 and PM) two-photon responses to natural images (protocol `IM`): data
visualization, response statistics and linear RFs, and a model-based pipeline that trains neural-network models
on the responses and generates **most exciting inputs (MEIs)** for single neurons, which are then shown back to
the same neurons in vivo to validate them. Petreanu lab (Champalimaud). Code by Anastasia Simonoff and Matthijs
Oude Lohuis, building on Adrian Roggenbach's adaptation of the Sensorium 2022 model (`utils/sensorium/`), the
sinzlab `neuralpredictors` (modified copy in `utils/`), `nnfabrik` and `mei` packages.

It is a research codebase, not an application: no test suite, linter, or CLI entry point. The model steps
(04-07) are scripts that can be run one after another. All steps are `.py` scripts with `#%%` cells (the notebooks
were removed in December 2026; the notebook-only analyses 04c, 06b, 07c, 08b, 09a, 10a are in git history).

Remotes: `origin` is Matthijs's fork, `upstream` is `ananaphasia/Petreanu_MEI_generation` (Anastasia).

## Setup and environment

- Conda env `meigeneration`, defined in `env_trimmed.yml` (Python 3.8, torch 2.4.0 cu124, nnfabrik, mei from
  GitHub). Create with `conda env create -f env_trimmed.yml`, then register the kernel once:
  `conda run -n meigeneration python -m ipykernel install --user --name meigeneration --display-name "Python (meigeneration)"`.
  `.vscode/settings.json` points VS Code at this env; the interactive window uses the `meigeneration` kernel.
- The repo is installed in editable mode (`-e .`, in the yml). `pyproject.toml` installs the libraries only:
  `utils` (all library code, incl. `utils.sensorium` and `utils.neuralpredictors`). After adding a top-level
  package, re-run `pip install -e .` in the env: the editable install maps package names to folders.
- The model configs name functions by dotted path (`dataset_fn: utils.sensorium.datasets.static_loaders`,
  `model_fn: utils.sensorium.models.modulated_stacked_core_full_gauss_readout`, the MEI transform
  `utils.transform.OnlyKeep1stDimension`), and every run folder keeps copies of them. Moving or renaming one of
  these modules means updating `model_configs/` **and** `2_pipeline/runs/**/config.yaml`, or old runs stop loading.
- `utils/neuralpredictors/` is a modified copy of sinzlab `neuralpredictors` v0.3.0 (readout initialization and
  the `mu` setter in `layers/readouts/gaussian.py`, `multi_readout.py`). Always import it as
  `utils.neuralpredictors`; a pip-installed `neuralpredictors` is a different, unmodified package. Do not install
  it from pip (none of our code needs it).
- Training (05), evaluation (06) and MEI generation (07) put tensors on `cuda` / `cuda:0` explicitly, so they
  need a GPU machine. Without a GPU, imports, data loading and preprocessing work; those steps do not.
- No build, lint or test commands exist. Do not invent `pytest`/`ruff` invocations; verify a change by running the
  relevant script (or at least `python -m py_compile <script>` and importing the touched module).

## Repository layout

```
1_scripts/<NN_step>/<NNx_name>.py          scripts, numbered by analysis step
2_pipeline/runs/<RUN_NAME>/                 one folder per model run: data, trained models, results, MEIs
3_output/figures/                           finished figures for papers/presentations
run_config.yaml                             THE configuration of a model run (read by steps 04-08)
model_configs/config_m4_ens{0-4}.yaml       model + trainer config for the 5 ensemble members
utils/                                      all library code (see below)
naturalimages/                              the natural-image stimulus set (images_natimg2800_all.mat)
```

### `1_scripts/` — steps

The two-digit number gives the order; the letter orders files within a step. All data is IM (natural images), so
script names do not carry `IM_`.

| folder | files | what it does |
|---|---|---|
| `00_datasets` | `00a_create_datasets.py` | Per IM session: deconv/meanF `respmat` (neurons × trials), trial-averaged `psth` (−1 to 2 s), per-trial running, face motion, pupil area/x/y; saves pickled `Session`s to `2_pipeline/00a_create_datasets/out/` (local). Load with `utils.datasets.load_dataset` |
| `01_data_visualization` | `01a_just_load_a_session.py` | Overview of all IM sessions (image repeats, RF mapping); loads one IM session and prints how sessiondata, trialdata (onsets, image identity, repeats), celldata, calcium, behavior and video data are organized; no plots |
| | `01b_example_trace.py` | Example neuron traces, onset-aligned responses, raster, behavior excerpt, pupil area |
| | `01c_natural_images.py` | Natural images on the screen in degrees (square pixels) and the right half used by the model |
| | `01d_pupil_position.py` | Eye movements to the images (as rf-geometry 11a/11b): pupil x, y, area and speed around onset, image specificity, saccades, x/y position distributions; per-session cache in `store/` |
| `02_response_statistics` | `02a_response_statistics.py` | From the 00a datasets: quality (reliability, SNR, event rate, noise, skew) and sparseness/selectivity metrics per area × labeled, their correlations, reliability per session |
| `03_linear_RF` | `03a_linearRF.py` | Linear (ridge) RFs from the natural-image responses for the two RF-mapped sessions; 2D Gaussian fit as the rf-geometry v2 sparse-noise fit (`rf_lib.fit_rf_robust`, shuffle-null r2 threshold, split-half distance); example neurons; RF centers vs the mapped sparse-noise RFs; cache in `store/` |
| | `03b_LNP.py` | Linear-nonlinear-Poisson models of the responses |
| `04_sensorium_preprocessing` | `04a_dataconversion` | Loads the IM sessions from `data.INPUT_FOLDER` (Procdata), writes the Sensorium-style per-trial file tree (images, responses, behavior, pupil center, meta) to `<RUN_FOLDER>/data_preprocessed/` |
| | `04b_preprocess_data` | Copies that to `<RUN_FOLDER>/data`, merges trial files (`merged_data/`), trial order, history and behavioral-state regressors (RRR + NMF), ensemble tiers |
| `05_training` | `05a_train_models.py` | Starts `05b_train_model.py` once per ensemble member (`dev.num_models`, max 5) |
| | `05b_train_model.py` | Trains one model; saves `<RUN_FOLDER>/config_m4_ens<i>/{config.yaml,saved_model_v1.pth}` |
| `06_evaluation` | `06a_evaluate.py` | Ensemble prediction performance per area/labeled cells, RF location of the model readouts vs mapped RFs; `results/`, `Plots/rf_analysis/` |
| `07_MEIs` | `07a_generateMEIs.py` | Selects the best-predicted neurons of `MEIs.session_id/session_date` (+ labeled cells), MEIs by gradient ascent on the ensemble; `meis_top<N>_ensemble.pth`, `meis_model_<i>.pth`, `MEI_Bonsai_images/<cell_id>.jpg` (and a copy to `MEIs.local_output_folder` for the Bonsai rig) |
| | `07b_generateMEIsMultiple.py` | Same, for every dataset of the run (`<RUN_FOLDER>/<data_key>/`) |
| `08_match_MEIs` | `08a_match_MEIs.py` | Unfinished: only runs if `MEIs.validate_MEIs`, loads the validation sessions and RFs and stops there (the full analysis was the notebook 08b, in git history) |
| `99_deprecated` | | Not maintained, do not import from here. `00a_run_pipeline.py`: the old runner (loops over `RUN_NAME_S` × `data.areas_of_interest`, writes `current_vals` into `run_config.yaml`, sets per-area `max_jitter`/`grid_mean_predictor` in `model_configs/`, runs 04a → 04b → 05a → 06a → 07a; paths kept up to date). Pre-pipeline scripts from `adrian_sensorium` (will not run as is), Piz Daint SLURM job scripts (`cluster/`), an old model config |

### `2_pipeline/runs/<RUN_NAME>/` — run folders

`RUN_NAME` is `<area>_<name from RUN_NAME_S>` (e.g. `PM_MEI_in_vivo_validation_dark_reared`); the folder is
`2_pipeline/runs/<RUN_NAME>` unless `RUN_FOLDER_OVERWRITE` is set. Contents: `data_preprocessed/` (04a),
`data/` (04b, the training data), `config_m4_ens<i>/` (05), `results/` and `Plots/` (06, 07),
`meis_*.pth`, `MEI_Bonsai_images/` (07). Steps 04a and 04b **delete** the run folder / its `data/` before writing.
Everything in a run folder is regenerable from Procdata + configs, except that MEIs shown in vivo should be kept
(the validation in 08-10 refers to them by run name).

Git: data (`data/`, `data_preprocessed/`, `*.npy`) is never committed. Results, figures, MEI images, configs and
pkl are. Trained models and MEIs (`*.pth`) are ignored but many are tracked on purpose (`git add -f`) so that
others can generate MEIs from them; add new ones the same way only when they should be shared.

### `utils/` — library

- Session loading (formerly `loaddata/`): `session.py` (the lab's `Session` object), `session_info.py`
  (`load_sessions`, `filter_sessions`, `report_sessions`), `get_data_folder.py` (machine-dependent paths).
  Import from the modules: `from utils.session_info import load_sessions`.
- `sensorium/` — dataloaders (`datasets/mouse_loaders.py`, static loaders reading `merged_data/`), the model
  (`models/models.py`, `readouts.py`, `ensemble.py: EnsemblePrediction`), trainer, `utility/training.py: read_config`.
  Internally it uses relative imports and `utils.neuralpredictors`.
- `neuralpredictors/` — model building blocks: `data/` (file-tree datasets, samplers, transforms),
  `layers/cores/` (shared conv core), `layers/readouts/` (per-neuron Gaussian readout: RF position, jitter,
  grid-mean predictor; modified), `layers/shifters/` (eye-position shift), `layers/modulators/` (behavioral state /
  history gain), `layers/encoders/` (core + readout + shifter + modulator → firing rates), `measures/` (losses,
  `corr`, `fev`), `training/` (early stopping, cyclers, `eval_state`/`device_state`). `old_*.py` and
  `data/datasets/movies.py` are unused.
- MEIs: `gradient_ascent.py` (`gradient_ascent`, used with the `mei` package), `transform.py` (MEI transforms,
  referenced by path string in the MEI config).
- `paths.py` (repo root, see below), `imagelib.py` (natural images), `rf_lib.py`, `pair_lib.py`, `tuning.py`,
  `psth.py`, `filter_lib.py`, `explorefigs.py`, `plotting_style.py`.
- From the shared-gain repo (`oudelohuis-et-al-2027-shared-gain/sharedgain/utils`, copied December 2026 for the
  analysis scripts 01-03): `plot_lib.py` (newer `plotting_style`: colors, `panel_figsize`, `my_savefig`),
  `params.py` (shared analysis parameters, `params` dict), `gain_lib.py` (population rate, population coupling,
  gain models), `corr_lib.py` (signal/noise correlations), `nonlin_lib.py` (output nonlinearities for LNP),
  `regress_lib.py` (ridge `LM`, `EV`, decoders), `shuffle_lib.py`; `rf_lib.linear_RF_cv`. They are copies, not
  kept in sync with shared-gain. `statannotations` is not installed (it clashes with seaborn 0.13):
  `plot_lib.Annotator` is a stub that raises when used.
- `datasets.py` — `load_dataset(session_ids=None)`, `save_session`: the per-session IM datasets of 00a.
- `paths.pipeline_dir(script, 'out'|'store')` — output folder of an analysis script, `2_pipeline/<script>/`.
- `mapping.py` — vendored rastermap code (not imported anywhere; `explorefigs.py` uses the pip `rastermap`).

## Conventions

- **Everything runs from the repo root.** Paths in `run_config.yaml` and the scripts (`run_config.yaml`,
  `model_configs/...`, `2_pipeline/runs/...`) are relative to it. Every script starts with
  ```python
  from utils.paths import goto_repo_root
  current_path = goto_repo_root()   # chdir to the root, root first on sys.path
  ```
  Keep this in new scripts; do not go back to deriving the root from `os.getcwd()` or chdir-ing by folder name.
- Subprocesses use `sys.executable`, not `'python'`, so they run in the same env.
- `run_config.yaml`: the `current_vals` block at the bottom is what the steps read. To run a step for a given run,
  set `current_vals` (RUN_NAME, RUN_FOLDER, area) and run that step. The old runner rewrote it (ruamel keeps the
  comments).
- `model_configs/config_m4_ens*.yaml`: max_jitter V1 0.052, PM 0.111 with the grid-mean predictor; 0 without
  (the runner set these per area). Each run keeps its own copy in `config_m4_ens<i>/config.yaml`; evaluation and
  MEI generation read that copy, not `model_configs/`.
- Data keys look like `LPE10885-LPE10885_2023_10_20-0` (`<animal>-<animal>_<date>-0`); cell ids for MEIs come from
  `celldata.csv` of the session in Procdata.
- Machine-dependent locations: `data.INPUT_FOLDER`, `MEIs.local_output_folder`, `validation_session_input_folder`
  in `run_config.yaml`, and `utils/get_data_folder.py` (per `USERDOMAIN`; a new machine needs a new branch).
- Python 3.8: no `match`, no `X | Y` type unions, no `list[int]` annotations at runtime.
