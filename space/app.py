"""Hugging Face Space entry point: staged by `python -m whetstone.demo build` (RUNBOOK 3.7)."""

import os
from pathlib import Path

import spaces  # noqa: F401  # first: it patches CUDA for ZeroGPU before the model is loaded

from whetstone.demo import BASE_MODEL, launch_options, serve

live = os.environ.get("WHETSTONE_LIVE", "1") != "0"
serve(Path(__file__).with_name("examples.json"), None, BASE_MODEL, live).launch(**launch_options())
