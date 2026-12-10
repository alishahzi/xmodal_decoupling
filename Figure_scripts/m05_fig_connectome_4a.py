# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m05 figure 4a: connectivity circle of the 30 strongest stable remote contributions to the expected FDG deficit in ADD. Ring = the
cerebral ROIs (left hemisphere on the left, right on the right, grouped by lobe); chords = the strongest stable
negative remote contributions (sMRI ROI i -> FDG ROI j at the ADD mean), coloured by source lobe, wider and more
opaque for larger contributions, arrowhead at the target; outer bars = the summed stable remote deficit each ROI
receives over all stable edges. The side column gives the lobe colours, the keys and the share of the stable remote
deficit that comes from medial temporal sources."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Wedge

from xmodal.atlas import LOBES, full_name, hemisphere_of, lobe_of
from xmodal.plotting import FULL_WIDTH, INK, LOBE_COLORS, QUIET, save
from xmodal.utils import cli_config, load_roi_table, figures_dir, module_dir

N_EDGES = 30
RING = [l for l in LOBES if l != "Cerebellum"]
GAP = 1.6                                    # empty slots between lobes
R_NODE, R_ARC0, R_ARC1, R_BAR0, R_BAR = 0.955, 0.975, 1.02, 1.04, 0.22


def tint(c, k):
    rgb = np.array(to_rgb(c))
    return tuple(rgb + (1 - rgb) * k)


def scale(v, lo, hi):
    return (v - lo) / (hi - lo)


def width(v, lo, hi):
    return 0.6 + 3.2 * scale(v, lo, hi) ** 1.2


def opacity(v, lo, hi):
    return 0.32 + 0.63 * scale(v, lo, hi)


def half_width(u):
    """Half-width (data units) of a chord at its target end, for a contribution scaled to [0, 1]."""
    return 0.006 + 0.022 * u ** 1.1


def ribbon(p0, p1, hw, n=90):
    """Outline of a curved chord from p0 to p1 that widens from the source to the target and ends in an
    arrowhead at p1 (a quadratic Bezier through a point near the centre)."""
    ctrl = (p0 + p1) / 2 * 0.18
    s = np.linspace(0, 1, n)[:, None]
    pts = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * ctrl + s ** 2 * p1
    tan = np.gradient(pts, axis=0)
    nor = np.column_stack([-tan[:, 1], tan[:, 0]]) / np.linalg.norm(tan, axis=1)[:, None]
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    head = 0.045 + 2.2 * hw
    k = int(np.searchsorted(seg, seg[-1] - head))
    w = hw * (0.22 + 0.78 * seg[: k + 1, None] / seg[k])
    left, right = pts[: k + 1] + nor[: k + 1] * w, pts[: k + 1] - nor[: k + 1] * w
    hb = 2.1 * hw
    return np.vstack([left, pts[k] + nor[k] * hb, p1, pts[k] - nor[k] * hb, right[::-1]])


def layout(rois):
    """Angle (degrees) of each cerebral ROI: left hemisphere from top to bottom on the left, right mirrored."""
    left = [r for l in RING for r in rois if lobe_of(r) == l and hemisphere_of(r) == "L"]
    slots, pos, s = [], {}, 0.0
    for k, r in enumerate(left):
        if k and lobe_of(r) != lobe_of(left[k - 1]):
            s += GAP
        pos[r] = s
        s += 1
    span = s - 1
    ang = {}
    for r, v in pos.items():
        a = 94 + v / span * 172                        # 94 deg (top) to 266 deg (bottom), counter-clockwise
        ang[r] = a
        twin = r[:-2] + "_R"
        if twin in rois:
            ang[twin] = 180 - a
    return ang


def xy(a, r=1.0):
    t = np.deg2rad(a)
    return np.array([r * np.cos(t), r * np.sin(t)])


def circle_panel(ax, rois, ang, top, received):
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-2.0, 2.0), ax.set_ylim(-1.8, 1.36)
    step = 172 / 50
    for r, a in ang.items():
        c = LOBE_COLORS[lobe_of(r)]
        ax.add_patch(Wedge((0, 0), R_ARC1, a - step / 2, a + step / 2, width=R_ARC1 - R_ARC0, color=c, lw=0))
        v = received.get(r, 0.0) / max(received.max(), 1e-9)
        if v > 0:
            ax.add_patch(Wedge((0, 0), R_BAR0 + R_BAR * v, a - step * 0.38, a + step * 0.38,
                               width=R_BAR * v, color=tint(c, 0.25), lw=0))
    involved = set(top["source"]) | set(top["target"])
    for r in involved:
        a = ang[r]
        p = xy(a, R_BAR0 + R_BAR + 0.035)
        rot = a if -90 < ((a + 180) % 360) - 180 < 90 else a + 180
        ax.text(*p, full_name(r), rotation=rot, rotation_mode="anchor", fontsize=5.4,
                color=INK, ha="left" if -90 < ((a + 180) % 360) - 180 < 90 else "right", va="center")
    lo, hi = top["mag"].min(), top["mag"].max()
    for e in top.sort_values("mag").itertuples():
        u = scale(e.mag, lo, hi)
        ax.add_patch(Polygon(ribbon(xy(ang[e.source], R_NODE), xy(ang[e.target], R_NODE - 0.012), half_width(u)),
                             closed=True, color=LOBE_COLORS[e.source_lobe], alpha=opacity(e.mag, lo, hi), lw=0))
    for r in set(top["source"]):
        ax.plot(*xy(ang[r], R_NODE), "o", ms=3.2, color=LOBE_COLORS[lobe_of(r)], mec="white", mew=0.5, zorder=5)
    ax.add_patch(plt.Circle((0, 0), R_NODE - 0.01, color="#f6f7f9", lw=0, zorder=0))
    ax.text(-0.55, 1.26, "Left hemisphere", fontsize=7.3, fontweight="bold", color=QUIET, ha="center")
    ax.text(0.55, 1.26, "Right hemisphere", fontsize=7.3, fontweight="bold", color=QUIET, ha="center")


def main() -> None:
    cfg = cli_config(__doc__)
    res = module_dir(cfg, "m05_dir")
    roi = load_roi_table(cfg)
    rois = [r for r in roi["roi"] if lobe_of(r) != "Cerebellum"]
    e = pd.read_csv(res / "e4_stable_contributions.csv")
    neg = e[(e["stage"] == "ADD") & (e["contribution"] < 0)].copy()
    neg["mag"] = -neg["contribution"]
    ring = neg[neg["source"].isin(rois) & neg["target"].isin(rois)]
    top = ring.nlargest(N_EDGES, "mag")
    received = neg.groupby("target")["mag"].sum()
    ang = layout(rois)

    fig = plt.figure(figsize=(FULL_WIDTH, 4.95))
    ax = fig.add_axes([0.0, 0.1, 1.0, 0.9])
    circle_panel(ax, rois, ang, top, received)

    # legend band under the circle: lobe colours (bottom row); keys above, aligned with its two ends
    lo, hi = top["mag"].min(), top["mag"].max()
    yl, yk, y2 = 0.098, 0.068, 0.025
    handles = [Line2D([], [], marker="s", ls="", ms=5.5, color=LOBE_COLORS[l], label=l) for l in RING]
    leg = fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y2), ncol=len(handles), frameon=False,
                     fontsize=6.5, handletextpad=0.3, columnspacing=1.2, borderpad=0, borderaxespad=0)
    fig.canvas.draw()
    (xa, _), (xb, _) = fig.transFigure.inverted().transform(leg.get_window_extent())
    xa += 0.008
    fig.text(xa, yl, "Contribution (\u2212z)", fontsize=6.5, color=INK, ha="left", va="center")
    kax = fig.add_axes([xa, yk - 0.02, 0.24, 0.04])
    kax.set_xlim(0, 3.2), kax.set_ylim(-0.5, 0.5), kax.axis("off")
    sc = (ax.get_window_extent().height / np.diff(ax.get_ylim())[0]) / kax.get_window_extent().height
    for k, v in enumerate(np.linspace(lo, hi, 3)):
        u = scale(v, lo, hi)
        hw = half_width(u) * sc
        x0 = k * 1.08
        kax.add_patch(Polygon([[x0, -0.22 * hw], [x0 + 0.42, -hw], [x0 + 0.42, -2.1 * hw], [x0 + 0.6, 0],
                               [x0 + 0.42, 2.1 * hw], [x0 + 0.42, hw], [x0, 0.22 * hw]], closed=True, color=QUIET,
                              alpha=opacity(v, lo, hi), lw=0))
        kax.text(x0 + 0.66, 0, f"{v:.2f}", fontsize=6.3, color=INK, va="center")
    fig.text(xb, yl, "Remote deficit received", fontsize=6.5, color=INK, ha="right", va="center")
    for k, h in enumerate((0.3, 0.6, 1.0)):
        fig.patches.append(plt.Rectangle((xb - 0.032 + 0.012 * k, yk - 0.012), 0.008, 0.026 * h, color=QUIET, lw=0,
                                         transform=fig.transFigure))
    fig.text(0.003, 0.5, ".", color="none")                       # equal margins kept by the tight bounding box
    fig.text(0.997, 0.5, ".", color="none")
    save(fig, figures_dir(cfg) / "m05_fig_connectome_4a")


if __name__ == "__main__":
    main()
