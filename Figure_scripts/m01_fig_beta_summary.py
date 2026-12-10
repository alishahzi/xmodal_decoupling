# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m01 figure (appendix): coefficients of the cohort whole-brain model (sMRI -> FDG), averaged over the five outer
folds; the full ROI x ROI matrix ordered by lobe and hemisphere with each source ROI's summed remote |beta|, and
the lobe-to-lobe coupling (sum over source ROIs of a lobe, averaged over the target ROIs of a lobe)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

from xmodal.atlas import LOBES, hemisphere_of, lobe_of, lobe_order
from xmodal.plotting import DIVERGING, FULL_WIDTH, INK, LOBE_COLORS, QUIET, panel_label, save
from xmodal.utils import cli_config, figures_dir, module_dir

CMAP = LinearSegmentedColormap.from_list("beta", DIVERGING)
VMAX = 0.10


def tint(c, k):
    rgb = np.array(to_rgb(c))
    return tuple(rgb + (1 - rgb) * k)


def roi_color(roi):
    """Lobe colour; right hemisphere lighter, midline in between."""
    return tint(LOBE_COLORS[lobe_of(roi)], {"L": 0.0, "M": 0.25, "R": 0.45}[hemisphere_of(roi)])


def lobe_spans(lobes):
    spans, start = [], 0
    for k in range(1, len(lobes) + 1):
        if k == len(lobes) or lobes[k] != lobes[start]:
            spans.append((lobes[start], start, k))
            start = k
    return spans


def matrix_panel(fig, rect, B, rois):
    x0, y0, w, h = rect
    strip, gap = 0.012, 0.004
    ax = fig.add_axes([x0 + strip + gap, y0, w, h])
    R = len(rois)
    im = ax.imshow(B, cmap=CMAP, vmin=-VMAX, vmax=VMAX, interpolation="nearest", aspect="auto")
    lobes = [lobe_of(r) for r in rois]
    spans = lobe_spans(lobes)
    for _, s, e in spans[1:]:
        ax.axhline(s - 0.5, color="white", lw=0.8)
        ax.axvline(s - 0.5, color="white", lw=0.8)
    ax.set_xticks([(s + e - 1) / 2 for _, s, e in spans], [l for l, _, _ in spans], rotation=60, ha="right",
                  fontsize=6.2)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("FDG ROI (target)", labelpad=3)

    left = fig.add_axes([x0, y0, strip, h])                     # source strip with lobe names
    top = fig.add_axes([x0 + strip + gap, y0 + h + gap, w, strip * FULL_WIDTH / 3.7])
    for a, horiz in ((left, False), (top, True)):
        for k, r in enumerate(rois):
            if horiz:
                a.add_patch(Rectangle((k - 0.5, 0), 1, 1, color=roi_color(r), lw=0))
            else:
                a.add_patch(Rectangle((0, k - 0.5), 1, 1, color=roi_color(r), lw=0))
        if horiz:
            a.set_xlim(-0.5, R - 0.5), a.set_ylim(0, 1)
        else:
            a.set_ylim(R - 0.5, -0.5), a.set_xlim(0, 1)
        a.axis("off")
    for l, s, e in spans:
        left.text(-0.6, (s + e - 1) / 2, l, ha="right", va="center", fontsize=6.2, color=INK,
                  transform=left.transData)
    fig.text(x0 - 0.115, y0 + h / 2, "sMRI ROI (source)", rotation=90, ha="center", va="center", fontsize=7,
             color=INK)

    off = ~np.eye(R, dtype=bool)
    remote = np.abs(B * off).sum(1)
    bar = fig.add_axes([x0 + strip + gap + w + 0.008, y0, 0.06, h])
    bar.barh(np.arange(R), remote, height=1.0, color=[roi_color(r) for r in rois], lw=0)
    bar.set_ylim(R - 0.5, -0.5)
    bar.set_yticks([])
    bar.spines["left"].set_visible(False)
    bar.set_xlim(0, np.ceil(remote.max()))
    bar.set_xticks([0, np.ceil(remote.max())])
    bar.set_xlabel("Remote\nΣ|β|", fontsize=6.5, labelpad=2)

    cax = fig.add_axes([x0 + strip + gap + 0.03, y0 + h + 0.065, 0.2, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both", ticks=[-0.10, -0.05, 0, 0.05, 0.10])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.ax.xaxis.set_ticks_position("top")
    cax.text(-0.11, 0.5, "β", transform=cax.transAxes, ha="right", va="center", fontsize=7.5, color=INK)
    hx = x0 + strip + gap + w - 0.11
    for k, (lab, kk) in enumerate((("Left", 0.0), ("Right", 0.45))):
        fig.patches.append(Rectangle((hx + k * 0.065, y0 + h + 0.064), 0.012, 0.022, color=tint("#555555", kk),
                                     transform=fig.transFigure, lw=0))
        fig.text(hx + k * 0.065 + 0.016, y0 + h + 0.075, lab, fontsize=6.5, va="center", color=INK)


def lobe_panel(fig, rect, B, rois):
    lobes = np.array([lobe_of(r) for r in rois])
    M = np.array([[B[np.ix_(lobes == a, lobes == b)].sum(0).mean() for b in LOBES] for a in LOBES])
    lim = np.ceil(np.abs(M).max() * 10) / 10
    ax = fig.add_axes(rect)
    ax.imshow(M, cmap=CMAP, vmin=-lim, vmax=lim, aspect="auto")
    n = len(LOBES)
    for i in range(n):
        for j in range(n):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
                    fontsize=6, color="white" if abs(v) > 0.6 * lim else INK)
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.6))
    ax.set_xticks([])
    ax.set_yticks(range(n), LOBES, fontsize=6.2)
    ax.tick_params(axis="y", length=0, pad=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for k, l in enumerate(LOBES):
        ax.add_patch(Rectangle((-0.5 - 0.22, k - 0.5), 0.16, 1, color=LOBE_COLORS[l], lw=0, clip_on=False))
        ax.add_patch(Rectangle((k - 0.5, -0.5 - 0.3), 1, 0.2, color=LOBE_COLORS[l], lw=0, clip_on=False))
    ax.set_xlim(-0.5, n - 0.5), ax.set_ylim(n - 0.5, -0.5)
    ax.text((n - 1) / 2, -1.05, "Rows: source lobe (sMRI); columns: target lobe (FDG)", ha="center", va="bottom",
            fontsize=6.5, color=QUIET)


def main() -> None:
    cfg = cli_config(__doc__)
    res_dir = module_dir(cfg, "m01_dir")
    m = np.load(res_dir / "m01_models.npz")
    rois = list(m["rois"])
    B = m["beta_cohort"].mean(0)                                     # source (sMRI) x target (FDG)
    order = lobe_order(rois, by_hemisphere=True)
    rois_o = [rois[k] for k in order]
    B_o = B[np.ix_(order, order)]

    fig = plt.figure(figsize=(FULL_WIDTH, 3.7))
    matrix_panel(fig, [0.14, 0.17, 0.36, 0.62], B_o, rois_o)
    panel_label(fig, 0.005, 0.965, "A", "Whole-brain coupling (sMRI → FDG)")
    lobe_panel(fig, [0.715, 0.19, 0.275, 0.56], B, rois)
    panel_label(fig, 0.6, 0.965, "B", "Lobe-to-lobe coupling")
    fig.text(0.997, 0.5, ".", color="none")
    save(fig, figures_dir(cfg) / "m01_fig_beta_summary")


if __name__ == "__main__":
    main()
