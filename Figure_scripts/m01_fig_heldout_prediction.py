# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m01 figure: held-out R2 of the three models (CN and cohort references), sMRI-FDG coupling by stage, and
local versus whole-brain R2 of every ROI by lobe."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from xmodal.atlas import LOBES, hemisphere_of, lobe_of
from xmodal.plotting import (FULL_WIDTH, INK, LIGHT, LOBE_COLORS, MODEL_COLORS, QUIET, STAGE_COLORS,
                             STAGES, p_text,
                             panel_label, save)
from xmodal.utils import cli_config, figures_dir, module_dir

MODELS = [("local", "Local", MODEL_COLORS["local"]), ("shuffled", "Unrestricted shuffle", MODEL_COLORS["shuffled"]),
          ("whole", "Whole-brain", MODEL_COLORS["whole"])]
TREND = INK
BANDS = {"cn": ("#f3f3f3", "#4a4a4a"), "cohort": ("#eaf3fd", "#0b3a75")}   # background, heading colour


def shade(c, k):
    """Mix a colour with black (k < 0) or white (k > 0)."""
    rgb = np.array(to_rgb(c))
    return tuple(rgb * (1 + k) if k < 0 else rgb + (1 - rgb) * k)


def boxes(ax, data, x, colors, width=0.62, seed=0):
    """Box plot with jittered points, one box per column of data; box tinted with its colour."""
    rng = np.random.default_rng(seed)
    for xi, v, c in zip(x, data, colors):
        ax.scatter(xi + rng.uniform(-0.18, 0.18, len(v)), v, s=2.2, color=c, alpha=0.6, lw=0, zorder=2)
        edge = shade(c, -0.35)
        bp = ax.boxplot(v, positions=[xi], widths=width * 0.6, showfliers=False, patch_artist=True,
                        medianprops={"color": INK, "lw": 1.1}, whiskerprops={"color": edge, "lw": 0.6},
                        capprops={"color": edge, "lw": 0.6}, boxprops={"lw": 0.7, "edgecolor": edge})
        bp["boxes"][0].set_facecolor((*to_rgb(c), 0.22))
        bp["boxes"][0].set_zorder(3)


def bracket(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y - 0.008, y, y, y - 0.008], color=QUIET, lw=0.6)
    ax.text((x0 + x1) / 2, y + 0.004, text, ha="center", va="bottom", fontsize=6, color=INK)


def stage_panel(ax, tab, prefix, ylabel, n, diff):
    """Per-ROI values by stage; diff = (estimate, CI low, CI high) of the ADD minus CN median from a
    participant-level bootstrap (m02)."""
    v = np.column_stack([tab[f"{prefix}_{g}"].to_numpy() for g in STAGES])
    boxes(ax, v.T, range(len(STAGES)), [STAGE_COLORS[g] for g in STAGES], seed=1)
    med = np.median(v, 0)
    ax.plot(range(len(STAGES)), med, color=TREND, lw=1.0, zorder=4)
    ax.scatter(range(len(STAGES)), med, s=9, color=TREND, zorder=5, lw=0)
    for k, m in enumerate(med):                              # median value beside each box
        ax.annotate(f"{m:.2f}", (k, m), xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                    fontsize=6.2, fontweight="bold", color=TREND, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    est, lo_ci, hi_ci = diff
    ax.text(0.02, 0.98, f"ADD − CN {est:+.2f} (95% CI {lo_ci:.2f} to {hi_ci:.2f})".replace("-", "−"),
            transform=ax.transAxes, fontsize=6, va="top", color=INK)
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=1)
    ax.set_xticks(range(len(STAGES)), [f"{g}\n({n[g]})" for g in STAGES])
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.6, len(STAGES) - 0.4)
    lo, hi = v.min(), v.max()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.16 * (hi - lo))


def lobe_panel(ax, tab, thr):
    """Every ROI by lobe: a line from its local-model R2 (grey) to its whole-brain R2 (lobe colour; filled left,
    open right), with the number of ROIs passing the gate above each lobe."""
    lobe = np.array([lobe_of(r) for r in tab["roi"]])
    hemi = np.array([hemisphere_of(r) for r in tab["roi"]])
    lobes = [l for l in LOBES if (lobe == l).any()]
    local_c = "#f7c08a"                                    # light tint of the local-model colour (panel A)
    colors = {**LOBE_COLORS, "Cerebellum": "#3a3a3a"}      # cerebellar grey darkened to stand apart from it
    rng = np.random.default_rng(0)
    for k, name in enumerate(lobes):
        sel = np.flatnonzero(lobe == name)
        x = k + rng.uniform(-0.3, 0.3, len(sel))
        loc, whl = tab["r2_cohort_local"].to_numpy()[sel], tab["r2_cohort_whole"].to_numpy()[sel]
        c = colors[name]
        ax.vlines(x, loc, whl, color=LIGHT, lw=0.6, zorder=1)
        ax.scatter(x, loc, s=5, color=local_c, lw=0, zorder=2)
        left = hemi[sel] != "R"
        ax.scatter(x[left], whl[left], s=12, color=c, ec="white", lw=0.3, zorder=3)
        ax.scatter(x[~left], whl[~left], s=12, color="white", ec=c, lw=0.8, zorder=3)
        ax.text(k, 0.375, f"{int((whl >= thr).sum())}/{len(sel)}", ha="center", va="bottom", fontsize=6,
                color=INK)
    ax.axhline(thr, color=QUIET, lw=0.6, ls=(0, (4, 3)), zorder=0)
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.text(-0.62, 0.375, "ROIs ≥ 0.10:", ha="right", va="bottom", fontsize=6, color=QUIET)
    ax.set_xticks(range(len(lobes)), lobes)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_xlim(-0.6, len(lobes) - 0.4)
    ax.set_ylim(-0.07, 0.41)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_ylabel("Held-out R² per ROI")
    handles = [Line2D([], [], marker="o", ls="", ms=2.5, color=local_c, label="Local model"),
               Line2D([], [], marker="o", ls="", ms=3.8, color=QUIET, mec=QUIET, mew=0.3, label="Whole-brain, left"),
               Line2D([], [], marker="o", ls="", ms=3.8, mfc="white", mec=QUIET, mew=0.9, label="Whole-brain, right"),
               Line2D([], [], color=QUIET, lw=0.6, ls=(0, (4, 3)), label=f"Gate (R² = {thr:.2f})")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.93), ncol=4, frameon=False,
              handletextpad=0.2, columnspacing=1.0)


def main() -> None:
    cfg = cli_config(__doc__)
    res_dir = module_dir(cfg, "m01_dir")
    tab = pd.read_csv(res_dir / "e1_roi_metrics.csv")
    n = pd.read_csv(res_dir / "e1_coupling_by_group.csv", index_col=0)["n"]
    gate = json.loads((res_dir / "e1_gate.json").read_text())
    rob = json.loads((module_dir(cfg, "m02_dir") / "e1_robustness.json").read_text())
    d_r = (rob["ADD_minus_CN_r"]["estimate"], *rob["ADD_minus_CN_r"]["CI"])
    d_r2 = (rob["ADD_minus_CN_r2"]["estimate"], *rob["ADD_minus_CN_r2"]["CI"])
    thr = cfg["e1"]["r2_threshold"]

    fig = plt.figure(figsize=(FULL_WIDTH, 4.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.42, left=0.06, right=0.995,
                          bottom=0.6, top=0.935)

    # A: held-out R2 per ROI by model and reference
    ax = fig.add_subplot(gs[0])
    xs, data, cols = [], [], []
    for r, ref in enumerate(("cn", "cohort")):
        for m, (key, _, c) in enumerate(MODELS):
            xs.append(r * 3.6 + m)
            data.append(tab[f"r2_{ref}_{key}"].to_numpy())
            cols.append(c)
    boxes(ax, data, xs, cols)
    ax.axhline(thr, color=QUIET, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=1)
    ax.text(1.0, thr + 0.006, f"R² = {thr:.2f}", va="bottom", ha="center", fontsize=6, color=QUIET)
    top = max(v.max() for v in data)
    for r, ref in enumerate(("cn", "cohort")):
        t = gate["tests"]
        x0 = r * 3.6
        bracket(ax, x0 + 1, x0 + 2, top + 0.035, p_text(t[f"{ref}: whole_vs_shuffled"]["p"]))
        bracket(ax, x0, x0 + 2, top + 0.085, p_text(t[f"{ref}: whole_vs_local"]["p"]))
        k = int((tab[f"r2_{ref}_whole"] >= thr).sum())
        ax.text(x0 + 1, -0.098, f"{k}/{len(tab)} ROIs ≥ {thr:.2f}", ha="center", va="bottom", fontsize=6, color=QUIET)
    heads = {"cn": ("CN reference", "CN only (n = 399)"),
             "cohort": ("Cohort reference", "all participants (n = 1,530)")}
    for r, ref in enumerate(("cn", "cohort")):
        bg, fg = BANDS[ref]
        x0 = r * 3.6
        ax.axvspan(x0 - 0.55, x0 + 2.55, color=bg, zorder=0, lw=0)
        head, sub = heads[ref]
        ax.text(x0 + 1, -0.125, head, transform=ax.transData, ha="center", va="top", fontsize=6.8,
                fontweight="bold", color=fg, clip_on=False)
        ax.text(x0 + 1, -0.153, sub, ha="center", va="top", fontsize=6, color=QUIET, clip_on=False,
                linespacing=1.15)
    ax.set_xticks([])
    ax.set_ylim(-0.11, top + 0.135)
    ax.set_xlim(-0.6, 6.75)
    ax.set_ylabel("Held-out R² per ROI")
    handles = [plt.Line2D([], [], marker="s", ls="", ms=4.5, mfc="white", mec=c, mew=1.2, label=l)
               for _, l, c in MODELS]
    for h, (_, _, c) in zip(handles, MODELS):
        h.set_markerfacecolor(c)
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0.0, 1.125),
              handletextpad=0.2, columnspacing=0.9)
    axes = [ax]

    # B: same-ROI correlation by stage; C: cohort-model held-out R2 by stage
    ax = fig.add_subplot(gs[1])
    stage_panel(ax, tab, "r_local", "Same-ROI sMRI–FDG r", n, d_r)
    axes.append(ax)
    ax = fig.add_subplot(gs[2])
    stage_panel(ax, tab, "r2_cohort_whole", "Held-out R², whole-brain model", n, d_r2)
    axes.append(ax)
    titles = ["Held-out prediction of FDG", "Coupling by stage", "Whole-brain prediction by stage"]
    for a, letter, title in zip(axes, "ABC", titles):
        panel_label(fig, a.get_position().x0 - 0.055, 0.977, letter, title)

    # D: every ROI, local to whole-brain R2, by lobe
    ax = fig.add_axes([0.06, 0.07, 0.935, 0.385])
    lobe_panel(ax, tab, thr)
    panel_label(fig, 0.005, 0.492, "D", "Local versus whole-brain prediction for every ROI")
    save(fig, figures_dir(cfg) / "m01_fig_heldout_prediction")


if __name__ == "__main__":
    main()
