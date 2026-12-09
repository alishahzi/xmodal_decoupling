# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m01 figure: method overview. Fold-safe deviation scores, the label-free whole-brain cross-modal model (its
coefficients averaged over folds), the maps of one participant with ADD (the one whose XDI is closest to the ADD
median; out-of-fold values), and the outputs with the analyses that use them."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from xmodal.atlas import lobe_order
from xmodal.brainplot import surface_view
from xmodal.plotting import DIVERGING, FULL_WIDTH, INK, QUIET, panel_label, save
from xmodal.utils import cli_config, load_roi_table, module_dir

CMAP = LinearSegmentedColormap.from_list("dev", DIVERGING)
BOX = "#f3f6fb"
EDGE = "#9db8da"
ZLIM = 3.0


def box(fig, x, y, w, h, lines, title=None, fs=6.3):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, fc=BOX, ec=EDGE, lw=0.7))
    yy = y + h - 0.03
    if title:
        fig.text(x + w / 2, yy, title, ha="center", va="top", fontsize=6.6, fontweight="bold", color=INK)
        yy -= 0.05
    fig.text(x + w / 2, yy, "\n".join(lines), ha="center", va="top", fontsize=fs, color=INK, linespacing=1.35)


def arrow(fig, p0, p1):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7,
                                       color=QUIET, lw=0.8, shrinkA=0, shrinkB=0))


def main() -> None:
    cfg = cli_config(__doc__)
    res = module_dir(cfg, "m01_dir")
    roi = load_roi_table(cfg)
    rois = roi["roi"].tolist()
    atlas = cfg["paths"]["atlas_nii"]
    B = np.load(res / "m01_models.npz")["beta_cohort"].mean(0)
    part = pd.read_csv(res / cfg["outputs"]["m01_participants"])
    add = part[part["group"] == "ADD"]
    p = add.loc[(add["XDI"] - add["XDI"].median()).abs().idxmin()]
    zm = p[[f"zM_{r}" for r in rois]].to_numpy(float)
    zf = p[[f"zF_{r}" for r in rois]].to_numpy(float)
    zh = p[[f"zFhat_{r}" for r in rois]].to_numpy(float)
    d = p[[f"d_{r}" for r in rois]].to_numpy(float)

    fig = plt.figure(figsize=(FULL_WIDTH, 3.9))

    # A) fold-safe deviation scores
    panel_label(fig, 0.005, 0.965, "A", "Deviation scores")
    box(fig, 0.01, 0.49, 0.205, 0.355, ["Regional GMV (sMRI) and", "FDG SUVR, 120 AAL2 ROIs", "",
                                       "ComBat fitted on the", "training fold", "",
                                       "Normative models fitted", "on training CN participants", "",
                                       r"$z^{M}_{i}$, $z^{F}_{j}$: deviations from CN"])
    # B) label-free whole-brain model
    panel_label(fig, 0.245, 0.965, "B", "Cross-modal model")
    order = lobe_order(rois)
    ax = fig.add_axes([0.29, 0.55, 0.135, 0.135 * FULL_WIDTH / 3.9])
    ax.imshow(B[np.ix_(order, order)], cmap=CMAP, vmin=-0.1, vmax=0.1, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(EDGE)
    ax.set_xlabel("FDG ROI $j$", fontsize=6, labelpad=1.5, color=QUIET)
    ax.set_ylabel("sMRI ROI $i$", fontsize=6, labelpad=1.5, color=QUIET)
    ax.set_title(r"$\hat{\beta}_{ij}$ (all $i$, $j$)", fontsize=6.5, pad=3, color=INK)
    fig.text(0.357, 0.49, r"$\hat{z}^{F}_{j}=\Sigma_{i}\,\hat{\beta}_{ij}\,z^{M}_{i}$", ha="center", va="top",
             fontsize=7.5, color=INK)
    fig.text(0.357, 0.43, "Ridge on all training\nparticipants, no labels", ha="center", va="top",
             fontsize=6, color=QUIET, linespacing=1.3)
    arrow(fig, (0.218, 0.655), (0.252, 0.655))

    # C) one participant with ADD
    panel_label(fig, 0.455, 0.965, "C", "One participant with ADD")
    maps = [(zm, r"sMRI deviation $z^{M}$"), (zh, r"Expected FDG $\hat{z}^{F}$"), (zf, r"Measured FDG $z^{F}$"),
            (d, r"Decoupling $d$")]
    xs = [0.465, 0.595, 0.725, 0.855]
    for (v, title), x in zip(maps, xs):
        surface_view(fig, [x, 0.53, 0.125, 0.30], v, roi, atlas, CMAP, -ZLIM, ZLIM)
        fig.text(x + 0.0625, 0.84, title, ha="center", va="bottom", fontsize=6.5, color=INK)
    fig.text(xs[0] + 0.0625, 0.555, "Atrophy pattern", ha="center", va="top", fontsize=6, color=QUIET)
    fig.text(xs[1] + 0.0625, 0.555, "From all ROIs' atrophy", ha="center", va="top", fontsize=6, color=QUIET)
    fig.text(xs[2] + 0.0625, 0.555, "Observed", ha="center", va="top", fontsize=6, color=QUIET)
    fig.text(xs[3] + 0.0625, 0.555, r"$(z^{F}-\hat{z}^{F})/\hat{\sigma}$", ha="center", va="top", fontsize=6.3,
             color=QUIET)
    arrow(fig, (0.432, 0.655), (0.468, 0.655))
    cax = fig.add_axes([0.62, 0.45, 0.2, 0.016])
    cb = fig.colorbar(ScalarMappable(Normalize(-ZLIM, ZLIM), CMAP), cax=cax, orientation="horizontal",
                      ticks=[-3, -1.5, 0, 1.5, 3])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cax.text(-0.03, 0.5, "z (SD)", transform=cax.transAxes, ha="right", va="center", fontsize=6.3, color=INK)

    # D) outputs and analyses
    panel_label(fig, 0.005, 0.27, "D", "Outputs and analyses")
    y, h = 0.03, 0.2
    box(fig, 0.01, y, 0.315, h, [r"$R^2$ of $\hat{z}^{F}$ in held-out participants against", "local, global, stronger-comparator and",
                                  "shuffled models; CN vs cohort reference", "(Table 2, Fig. 2)"],
        title="Held-out prediction")
    box(fig, 0.342, y, 0.315, h, [r"Local $\hat{\beta}_{jj}\,z^{M}_{j}$ and remote $\Sigma_{i\neq j}\,\hat{\beta}_{ij}\,z^{M}_{i}$",
                                   "contributions to the expected deficit,",
                                   "bootstrap stability (Fig. 3A, B; Fig. 4; Fig. A1)"],
        title="Local and remote contributions")
    box(fig, 0.674, y, 0.315, h, [r"$d_j$ maps between stages; XDI = mean$_j$ max(0, $-d_j$);",
                                   "association with CDR-SB and amyloid",
                                   "(Fig. 3C, D)"],
        title="Decoupling")
    fig.text(0.997, 0.5, ".", color="none")
    save(fig, res / "figures" / "m01_fig_method_overview")


if __name__ == "__main__":
    main()
