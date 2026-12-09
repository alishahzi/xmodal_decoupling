# Developed by: Shahzad Ali
# Last modified: 2026-12-06

"""Shared utilities: configuration, logging, data loading and robust z-scores."""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = REPO_ROOT / "config.yaml") -> dict:
    """Load the YAML configuration and resolve paths relative to the repository root."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (REPO_ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg


def cli_config(description: str, extra: list[tuple[tuple, dict]] | None = None) -> dict:
    """Parse the common command-line options and return the configuration with path overrides.

    --config      configuration file (default: config.yaml in the repository)
    --data-dir    folder of the analysis dataset written by m00 (default: paths.data_dir)
    --output-dir  root folder for module outputs, one subfolder per module (default: paths.outputs_dir)
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(REPO_ROOT / "config.yaml"), help="configuration file")
    p.add_argument("--data-dir", default=None, help="analysis dataset folder (default: paths.data_dir)")
    p.add_argument("--output-dir", default=None, help="root of module outputs (default: paths.outputs_dir)")
    for names, kwargs in extra or []:                       # module-specific options, returned in cfg["cli"]
        p.add_argument(*names, **kwargs)
    a = p.parse_args()
    cfg = load_config(a.config)
    cfg["cli"] = vars(a)
    if a.data_dir:
        cfg["paths"]["data_dir"] = Path(a.data_dir).resolve()
    if a.output_dir:
        cfg["paths"]["outputs_dir"] = Path(a.output_dir).resolve()
    return cfg


def module_dir(cfg: dict, key: str) -> Path:
    """Output folder of one module, e.g. module_dir(cfg, "m01_dir") -> <outputs_dir>/m01_normative_gate."""
    return cfg["paths"]["outputs_dir"] / cfg["outputs"][key]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Logger writing to the console and, optionally, to a file (overwritten each run)."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def robust_z(x: pd.Series) -> pd.Series:
    """Robust z-score: (x - median) / (1.4826 * MAD)."""
    med = x.median()
    mad = 1.4826 * (x - med).abs().median()
    return (x - med) / mad


def roi_name(col: str, prefix: str) -> str:
    return col[len(prefix):]


def load_dataset(cfg: dict | None = None) -> pd.DataFrame:
    """Read the analysis file written by m00. All later scripts start here."""
    cfg = cfg or load_config()
    return pd.read_csv(cfg["paths"]["data_dir"] / cfg["outputs"]["dataset"])


def load_roi_table(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_csv(cfg["paths"]["data_dir"] / cfg["outputs"]["roi_table"])
