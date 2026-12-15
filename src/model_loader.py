"""Load the demand model (src/humanoid_model.py) for use in other scripts.

    from model_loader import load_model
    M = load_model()                                    # the paper's settings
    M = load_model(RECENCY_WEIGHTING=True, RECENCY_BASE=0.5)

The model runs up to its central results (calibration, run_model(), totals) and writes nothing; its printed log
is suppressed. The settings it accepts are listed in its SETTINGS section. The returned namespace is the model
module's own, so its functions (run_model() and others) see changes made to it.
"""
import contextlib
import importlib.util
import io
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src" / "humanoid_model.py"


def load_model(quiet=True, **settings):
    spec = importlib.util.spec_from_file_location("humanoid_model", MODEL)
    module = importlib.util.module_from_spec(spec)
    module.SETTINGS = settings
    cwd = os.getcwd()
    os.chdir(ROOT)                      # the model reads its inputs relative to the repository root
    try:
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
    return vars(module)
