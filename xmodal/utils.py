# Developed by: Shahzad Ali
# Last modified: 2026-12-09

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


def load_config(path: str | Path = REPO_ROOT / "config.yaml", atlas: str | None = None) -> dict:
    """Load the YAML configuration for one atlas (default: the config's `atlas`) and resolve paths relative to the
    repository root. The atlas settings are returned in cfg["roi_source"] and cfg["meta_roi"]; data and outputs go to
    <data_dir>/<atlas>/ and <outputs_dir>/<atlas>/."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    atlas = (atlas or cfg["atlas"]).lower()
    if atlas not in cfg["atlases"]:
        raise ValueError(f"Unknown atlas '{atlas}'; choose from {', '.join(cfg['atlases'])}")
    src = cfg["atlases"][atlas]
    cfg["atlas"], cfg["roi_source"], cfg["meta_roi"] = atlas, src, src["meta_roi"]
    paths = {k: (REPO_ROOT / v).resolve() for k, v in cfg["paths"].items()}
    for k in ("atlas_nii", "atlas_labels"):
        paths[k] = (REPO_ROOT / src[k]).resolve() if src.get(k) else None
    paths["data_dir"] /= atlas
    paths["outputs_dir"] /= atlas
    cfg["paths"] = paths
    return cfg


def cli_config(description: str, extra: list[tuple[tuple, dict]] | None = None) -> dict:
    """Parse the common command-line options and return the configuration with path overrides.

    --config      configuration file (default: config.yaml in the repository)
    --atlas       parcellation, aal2 or dk (default: atlas in the configuration)
    --data-dir    parent folder of the analysis datasets; the atlas subfolder is added (default: paths.data_dir)
    --output-dir  parent folder of module outputs; the atlas subfolder is added (default: paths.outputs_dir)
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(REPO_ROOT / "config.yaml"), help="configuration file")
    p.add_argument("--atlas", default=None, help="parcellation: aal2 or dk (default: atlas in the configuration)")
    p.add_argument("--data-dir", default=None, help="parent of the dataset folders (default: paths.data_dir)")
    p.add_argument("--output-dir", default=None, help="parent of the output folders (default: paths.outputs_dir)")
    for names, kwargs in extra or []:                       # module-specific options, returned in cfg["cli"]
        p.add_argument(*names, **kwargs)
    a = p.parse_args()
    cfg = load_config(a.config, a.atlas)
    cfg["cli"] = vars(a)
    if a.data_dir:
        cfg["paths"]["data_dir"] = Path(a.data_dir).resolve() / cfg["atlas"]
    if a.output_dir:
        cfg["paths"]["outputs_dir"] = Path(a.output_dir).resolve() / cfg["atlas"]
    return cfg


def module_dir(cfg: dict, key: str) -> Path:
    """Output folder of one module, e.g. module_dir(cfg, "m01_dir") -> <outputs_dir>/<atlas>/m01_normative_gate."""
    return cfg["paths"]["outputs_dir"] / cfg["outputs"][key]


def figures_dir(cfg: dict) -> Path:
    """Folder of the figures: <outputs_dir>/<atlas>/figures."""
    return cfg["paths"]["outputs_dir"] / "figures"


SKIP_EXIT = 3   # exit code of a figure script that cannot be drawn for the chosen atlas


def require_atlas_image(cfg: dict) -> None:
    """Stop a figure script (exit code SKIP_EXIT) when the atlas has no volumetric image for brain surfaces."""
    if cfg["paths"]["atlas_nii"] is None:
        print(f"Skipped: brain-surface panels need a volumetric atlas image, which atlas '{cfg['atlas']}' does not have.")
        raise SystemExit(SKIP_EXIT)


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


def load_dataset(cfg: dict | None = None) -> pd.DataFrame:
    """Read the analysis file written by m00. All later scripts start here."""
    cfg = cfg or load_config()
    return pd.read_csv(cfg["paths"]["data_dir"] / cfg["outputs"]["dataset"])


def load_roi_table(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_csv(cfg["paths"]["data_dir"] / cfg["outputs"]["roi_table"])
