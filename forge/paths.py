"""Where Forge keeps data, runs and models. Override the root with PERSONALGPT_ROOT."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("PERSONALGPT_ROOT") or Path(__file__).resolve().parents[1])
RUNS = ROOT / "runs"
DATASETS = ROOT / "datasets"
MODELS = ROOT / "models"
