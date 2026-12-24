# -*- coding: utf-8 -*-
"""
Repository-anchored locations.

All scripts in 1_scripts/ work relative to the repository root: run_config.yaml, model_configs/ and the
run folders (2_pipeline/runs/<RUN_NAME>) are all given as paths relative to it. Call `goto_repo_root()` at the
top of a script (or notebook) instead of deriving the root from the current working directory:

    from utils.paths import goto_repo_root
    REPO_ROOT = goto_repo_root()

This works wherever the repo is cloned and whatever the folder is called, because the location comes from
this file (the repo is installed in editable mode, `pip install -e .`).
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / '1_scripts'
PIPELINE_ROOT = REPO_ROOT / '2_pipeline'
RUNS_ROOT = PIPELINE_ROOT / 'runs'
OUTPUT_ROOT = REPO_ROOT / '3_output'


def goto_repo_root():
    """chdir to the repository root and put it first on sys.path; returns the root as a string.

    Putting the root first makes the repo's own packages win over any
    pip-installed package of the same name.
    """
    root = str(REPO_ROOT)
    os.chdir(root)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    return root


def _make(path, create):
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return str(path)


def pipeline_dir(script, *subdirs, create=True):
    """Return 2_pipeline/<script>/<subdirs...> as a string, creating it by default.

    For the analysis scripts (01-03, ...): each writes only into its own folder, named after the script stem,
    with out/ (figures, small tables; png/csv/md committed) and store/ (large or regenerable results, local).
    Pass the name as a string, e.g. pipeline_dir('03a_IM_linearRF', 'out'), not __file__ (unreliable in
    interactive cells). The model pipeline (04-08) writes to 2_pipeline/runs/<RUN_NAME>/ instead.
    """
    return _make(PIPELINE_ROOT.joinpath(Path(script).stem, *subdirs), create)


def output_dir(*subdirs, create=True):
    """Return 3_output/<subdirs...> as a string, creating it by default."""
    return _make(OUTPUT_ROOT.joinpath(*subdirs), create)
