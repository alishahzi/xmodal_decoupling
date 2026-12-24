# Developed by: Shahzad Ali
# Last modified: 2026-12-24

"""m05 figure: spatial interpretation; hypometabolism expected in ADD from local and from remote atrophy (surfaces, same
scale), decoupling lower in pMCI than sMCI (surface), the strongest stable remote contributions, and the association
of measured hypometabolism and its components with CDR-SB in MCI and amyloid-positive MCI."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

from xmodal.atlas import LOBES, short_name
from xmodal.brainplot import surface_row
from xmodal.plotting import FULL_WIDTH, INK, LOBE_COLORS, MODEL_COLORS, QUIET, panel_label, save
from xmodal.utils import cli_config, figures_dir, load_roi_table, module_dir, require_atlas_image

CMAP_REMOTE = LinearSegmentedColormap.from_list("remote", ["#bcd7f6", "#7fb3ee", "#2f7fdc", "#1655a6", "#0b3a75"])
CMAP_DEC = LinearSegmentedColormap.from_list("dec", ["#fff1e6", "#f9b98c", "#f47230", "#8c3104"])
TRUE, MEAS = MODEL_COLORS["whole"], "#3a3a3a"
N_TOP = 12


def row_bands(ax, n, x0, x1, color="#efefef"):
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for k in range(0, n, 2):
        ax.add_patch(Rectangle((x0, k - 0.5), x1 - x0, 1.0, transform=tr, color=color, lw=0, zorder=0,
                               clip_on=False))


def top_contributions(ax, edges):
    """Strongest stable remote contributions in ADD with bootstrap 95% CI, coloured by the source lobe."""
    top = edges[edges["stage"] == "ADD"].head(N_TOP).reset_index(drop=True)
    row_bands(ax, len(top), -0.82, 1.0)
    for k, r in top.iterrows():
        c = LOBE_COLORS[r["source_lobe"]]
        ax.plot([r["CI_low"], r["CI_high"]], [k, k], color=c, lw=1.3, zorder=2)
        ax.plot(r["contribution"], k, "o", ms=4.4, color=c, mec="white", mew=0.5, zorder=3)
    ax.set_yticks(range(len(top)), [f"{short_name(s)} $\\rightarrow$ {short_name(t)}" for s, t in zip(top["source"], top["target"])],
                  fontsize=6.2)
    ax.axvline(0, color=QUIET, lw=0.6, ls=(0, (4, 3)))
    ax.set_ylim(len(top) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Contribution to expected FDG (z)")
    lobes = [l for l in LOBES if l in set(top["source_lobe"])]
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, color=LOBE_COLORS[l], mec="white", label=l)
                       for l in lobes], title="Source lobe", title_fontsize=6, loc="upper center", bbox_to_anchor=(0.3, -0.085),
              ncol=2, frameon=False, fontsize=6, handletextpad=0.2, columnspacing=0.8)


def cdr_forest(axes, cdr, n_by_sample):
    """CDR-SB points per SD from the decomposition models, per sample."""
    terms = [("measured FDG, meta-ROI", "H_P", "Measured hypometabolism, meta-ROI"),
             ("decomposition", "H_coupled", "Coupled hypometabolism"),
             ("decomposition", "XDI", "Decoupling, whole-brain (XDI)"),
             ("decomposition, meta-ROI", "XDI_P", "Decoupling, meta-ROI (XDI$^{\\mathcal{P}}$)"),
             ("decomposition", "A", "Global atrophy")]
    titles = {"MCI": "MCI", "MCI_Apos": "Amyloid-positive MCI"}
    for a, (sample, title) in zip(axes, titles.items()):
        sub = cdr[cdr["sample"] == sample]
        row_bands(a, len(terms), 0.0, 1.0)
        for k, (model, term, _) in enumerate(terms):
            r = sub[(sub["model"] == model) & (sub["term"] == term)].iloc[0]
            col = MEAS if term in ("A", "H_P") else TRUE
            a.plot([r["CI_low"], r["CI_high"]], [k, k], color=col, lw=1.3, zorder=2)
            a.plot(r["beta"], k, "o", ms=4.4, color=col, mec="white", mew=0.5, zorder=3)
        a.axvline(0, color=QUIET, lw=0.6, ls=(0, (4, 3)))
        a.set_ylim(len(terms) - 0.5, -0.5)
        a.set_yticks(range(len(terms)), [t[2] for t in terms] if a is axes[0] else [])
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.set_title(f"{title} (n = {n_by_sample[sample]:,})", fontsize=6.5, color=INK, pad=3)
    for a in axes:
        a.set_xlabel("CDR-SB points per SD (95% CI)")


def main() -> None:
    cfg = cli_config(__doc__)
    require_atlas_image(cfg)
    res = module_dir(cfg, "m05_dir")
    roi = load_roi_table(cfg)
    atlas = cfg["paths"]["atlas_nii"]
    target = pd.read_csv(res / "e4_target_contributions.csv")
    dec = pd.read_csv(res / "e4_roi_decoupling.csv")
    edges = pd.read_csv(res / "e4_stable_contributions.csv")
    cdr = pd.read_csv(res / "e4_cdrsb.csv")
    q = cfg["e4"]["fdr_q"]

    remote = np.where(target["passes_gate"] & target["remote_stable_ADD"], -target["remote_ADD"], np.nan)
    boot = np.load(res / "e4_bootstrap.npz")
    loc_c, loc_se = np.diag(boot["C_ADD"]), np.diag(boot["C_se_ADD"])
    local = np.where(target["passes_gate"] & (np.abs(loc_c / loc_se) >= cfg["e4"]["bsr"]), -loc_c, np.nan)
    d = dec[dec["contrast"] == "sMCI_vs_pMCI"].set_index("roi").loc[roi["roi"]]
    g = np.where(d["passes_gate"] & (d["q_fdr"] < q), -d["hedges_g"], np.nan)

    fig = plt.figure(figsize=(FULL_WIDTH, 7.4))
    deficit_max = 1.25
    deficit_ticks = [0, 0.5, 1.0, deficit_max]
    surface_row(fig, [0.0, 0.76, 0.9, 0.19], np.clip(local, 0, None), roi, atlas, CMAP_REMOTE, 0.0, deficit_max,
                "Expected deficit (z)", cbar_ticks=deficit_ticks)
    panel_label(fig, 0.005, 0.975, "A", "Expected deficit in ADD from local atrophy")
    surface_row(fig, [0.0, 0.53, 0.9, 0.19], np.clip(remote, 0, None), roi, atlas, CMAP_REMOTE, 0.0, deficit_max,
                "Expected deficit (z)", cbar_ticks=deficit_ticks, view_titles=False)
    panel_label(fig, 0.005, 0.735, "B", "Expected deficit in ADD from remote atrophy")
    surface_row(fig, [0.0, 0.30, 0.9, 0.19], g, roi, atlas, CMAP_DEC, 0.0, 0.4, "Effect size (−g)",
                cbar_ticks=[0, 0.2, 0.4], view_titles=False)
    panel_label(fig, 0.005, 0.505, "C", "Lower decoupling in pMCI than sMCI (unadjusted, FDR q < 0.05)")


    axes = [fig.add_axes([0.33 + 0.33 * k, 0.055, 0.29, 0.155]) for k in range(2)]
    n_by_sample = cdr.groupby("sample")["n"].first().to_dict()
    cdr_forest(axes, cdr, n_by_sample)
    shown = cdr["sample"].isin(["MCI", "MCI_Apos"]) & (cdr["model"].str.startswith("decomposition")
                                                       | (cdr["model"] == "measured FDG, meta-ROI"))
    lim = max(cdr.loc[shown, "CI_high"].max(), 0.4)
    for a in axes:
        a.set_xlim(-0.15, lim * 1.05)
    panel_label(fig, 0.005, 0.25, "D", "Association with clinical severity (CDR-SB)")
    fig.text(0.995, 0.5, ".", color="none")                      # right margin kept by the tight bounding box
    save(fig, figures_dir(cfg) / "m05_fig_interpretation")


if __name__ == "__main__":
    main()
