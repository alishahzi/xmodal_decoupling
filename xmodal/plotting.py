# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""Shared figure style, sizes and saving for the figure scripts."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACCENT, GREY, LIGHT, INK, QUIET = "#257de0", "#8a8a8a", "#c8c8c8", "#191919", "#555555"
DIVERGING = ["#2166ac", "#f7f7f7", "#b2182b"]
SEQUENTIAL = ["#b6d5f8", "#257de0", "#0b3a75"]
STAGES = ["CN", "sMCI", "pMCI", "ADD"]
STAGE_COLORS = {"CN": "#1a9e5c", "sMCI": "#a3b81f", "pMCI": "#f08c00", "ADD": "#d62828"}   # healthy to disease
MODEL_COLORS = {"local": "#f28e2b", "shuffled": "#b5b5b5", "whole": "#1f6fd1"}
LOBE_COLORS = {"Frontal": "#257de0", "Insula-cingulate": "#f47230", "Medial temporal": "#00b894",
               "Temporal": "#f2a600", "Parietal": "#ee7fac", "Occipital": "#008a17",
               "Subcortical": "#6a4ce2", "Cerebellum": "#8a8a8a"}

FULL_WIDTH, COLUMN_WIDTH = 7.0, 3.4       # inches: two-column page width and one column

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": QUIET, "axes.labelcolor": INK, "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "pdf.fonttype": 42,
})


def panel_label(fig, x: float, y: float, letter: str, title: str | None = None) -> None:
    """Panel label in figure coordinates: bold "A)" followed by an optional short title.

    Use the same y for panels in one row and the same x for panels in one column, so labels align.
    """
    fig.text(x, y, f"{letter})", fontsize=8.5, fontweight="bold", color=INK, ha="left", va="baseline")
    if title:
        fig.text(x + 0.03 * 7.0 / fig.get_figwidth(), y, title, fontsize=7.5, fontweight="bold", color=INK,
                 ha="left", va="baseline")


def p_text(p: float) -> str:
    """P value for figure annotations."""
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"p = {p / 10 ** e:.1f}×10$^{{{e}}}$"
    return f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"


FIG_FORMATS = ("png", "pdf", "svg", "eps", "tiff", "jpg")
_PIL_KWARGS = {"tiff": {"compression": "tiff_lzw"}, "jpg": {"quality": 95}}


def save(fig, path: Path) -> None:
    """Save a figure and close it. Formats and resolution come from the environment variables XMODAL_FIG_FORMATS
    (comma-separated, default png) and XMODAL_FIG_DPI (default 600), which Figure_scripts/run_figures.py sets."""
    alias = {"tif": "tiff", "jpeg": "jpg"}
    formats = [alias.get(f.strip().lower(), f.strip().lower())
               for f in os.environ.get("XMODAL_FIG_FORMATS", "png").split(",") if f.strip()]
    dpi = int(os.environ.get("XMODAL_FIG_DPI", "600"))
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        if fmt not in FIG_FORMATS:
            raise ValueError(f"Unsupported figure format '{fmt}'; choose from {', '.join(FIG_FORMATS)}")
        kw = {"pil_kwargs": _PIL_KWARGS[fmt]} if fmt in _PIL_KWARGS else {}
        fig.savefig(path.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
