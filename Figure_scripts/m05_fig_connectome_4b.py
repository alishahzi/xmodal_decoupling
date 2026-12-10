# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m05 figure 4b (alternative to 4a): (A) the connectivity circle of the 30 strongest stable
remote contributions in ADD (as m05_fig_connectome_4a) and (B) the 12 strongest stable remote contributions in ADD with
bootstrap 95% CI (formerly panel D of m05_fig_interpretation), with a shared legend. Reuses the drawing functions of both
scripts."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from m05_fig_connectome_4a import N_EDGES, RING, circle_panel, half_width, layout, opacity, scale
from m05_fig_interpretation import top_contributions
from xmodal.atlas import lobe_of
from xmodal.plotting import FULL_WIDTH, INK, LOBE_COLORS, QUIET, panel_label, save
from xmodal.utils import cli_config, load_roi_table, figures_dir, module_dir


def main() -> None:
    cfg = cli_config(__doc__)
    res = module_dir(cfg, "m05_dir")
    roi = load_roi_table(cfg)
    rois = [r for r in roi["roi"] if lobe_of(r) != "Cerebellum"]
    e = pd.read_csv(res / "e4_stable_contributions.csv")
    neg = e[(e["stage"] == "ADD") & (e["contribution"] < 0)].copy()
    neg["mag"] = -neg["contribution"]
    top = neg[neg["source"].isin(rois) & neg["target"].isin(rois)].nlargest(N_EDGES, "mag")
    received = neg.groupby("target")["mag"].sum()

    fig = plt.figure(figsize=(FULL_WIDTH, 4.6))
    ax = fig.add_axes([-0.02, 0.1, 0.7, 0.86])
    circle_panel(ax, rois, layout(rois), top, received)
    panel_label(fig, 0.005, 0.975, "A", f"{N_EDGES} strongest stable remote contributions in ADD")

    bx = fig.add_axes([0.81, 0.2, 0.17, 0.7])
    top_contributions(bx, e)
    bx.get_legend().remove()
    bx.set_xlabel("Contribution to expected FDG (z)", fontsize=6.5)
    panel_label(fig, 0.665, 0.975, "B", "Strongest 12 with bootstrap 95% CI")

    # shared legend band: lobe colours (bottom row); circle keys above, aligned with its two ends
    lo, hi = top["mag"].min(), top["mag"].max()
    yl, yk, y2 = 0.1, 0.068, 0.022
    handles = [Line2D([], [], marker="s", ls="", ms=5.5, color=LOBE_COLORS[l], label=l) for l in RING]
    leg = fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y2), ncol=len(handles), frameon=False,
                     fontsize=6.5, handletextpad=0.3, columnspacing=1.2, borderpad=0, borderaxespad=0)
    fig.canvas.draw()
    (xa, _), (xb, _) = fig.transFigure.inverted().transform(leg.get_window_extent())
    xa += 0.008
    xb = 0.64                                                     # circle keys stay under panel A
    fig.text(xa, yl, "Contribution (−z)", fontsize=6.5, color=INK, ha="left", va="center")
    kax = fig.add_axes([xa, yk - 0.02, 0.24, 0.04])
    kax.set_xlim(0, 3.2), kax.set_ylim(-0.5, 0.5), kax.axis("off")
    sc = (ax.get_window_extent().height / np.diff(ax.get_ylim())[0]) / kax.get_window_extent().height
    for k, v in enumerate(np.linspace(lo, hi, 3)):
        hw = half_width(scale(v, lo, hi)) * sc
        x0 = k * 1.08
        kax.add_patch(Polygon([[x0, -0.22 * hw], [x0 + 0.42, -hw], [x0 + 0.42, -2.1 * hw], [x0 + 0.6, 0],
                               [x0 + 0.42, 2.1 * hw], [x0 + 0.42, hw], [x0, 0.22 * hw]], closed=True, color=QUIET,
                              alpha=opacity(v, lo, hi), lw=0))
        kax.text(x0 + 0.66, 0, f"{v:.2f}", fontsize=6.3, color=INK, va="center")
    fig.text(xb, yl, "Remote deficit received", fontsize=6.5, color=INK, ha="right", va="center")
    for k, h in enumerate((0.3, 0.6, 1.0)):
        fig.patches.append(plt.Rectangle((xb - 0.032 + 0.012 * k, yk - 0.012), 0.008, 0.026 * h, color=QUIET, lw=0,
                                         transform=fig.transFigure))
    fig.text(0.003, 0.5, ".", color="none")
    fig.text(0.997, 0.5, ".", color="none")
    save(fig, figures_dir(cfg) / "m05_fig_connectome_4b")


if __name__ == "__main__":
    main()
