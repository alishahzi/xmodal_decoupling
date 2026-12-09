# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""Cortical surface rendering of ROI values (AAL2 on fsaverage5) for the figure scripts."""
from __future__ import annotations

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from nilearn import datasets, plotting, surface

from xmodal.atlas import lobe_of, roi_image
from xmodal.plotting import INK, QUIET

VIEWS = [("left", "lateral"), ("left", "medial"), ("right", "medial"), ("right", "lateral")]


def cortical_mask(rois: list[str]) -> np.ndarray:
    """ROIs that lie on the cortical surface (not subcortical or cerebellar)."""
    return np.array([lobe_of(r) not in ("Subcortical", "Cerebellum") for r in rois])


def surface_row(fig, rect, values, roi, atlas_nii, cmap, vmin, vmax, cbar_label, cbar_ticks=None,
                view_titles=True):
    """Four surface views (left/right, lateral/medial) in rect = [x0, y0, w, h] plus a colour bar.

    values: one value per ROI in atlas order; NaN or non-cortical ROIs are shown as plain cortex.
    """
    v = np.asarray(values, float).copy()
    v[~cortical_mask(roi["roi"].tolist())] = np.nan
    shift = vmin - 1.0                                      # keep every shown value above the 0 background
    img = roi_image(np.where(np.isnan(v), 0, v - shift), roi["atlas_value"].to_numpy(), atlas_nii, dilate=3)
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    x0, y0, w, h = rect
    cw = 0.06 * w
    pw = (w - cw) / 4
    for k, (hemi, view) in enumerate(VIEWS):
        ax = fig.add_axes([x0 + k * pw, y0, pw, h], projection="3d")
        tex = surface.vol_to_surf(img, fs[f"pial_{hemi}"], interpolation="nearest_most_frequent")
        tex = np.where(tex > 0, tex + shift, np.nan)
        plotting.plot_surf_stat_map(fs[f"infl_{hemi}"], tex, hemi=hemi, view=view, bg_map=fs[f"sulc_{hemi}"],
                                    cmap=cmap, vmin=vmin, vmax=vmax, symmetric_cbar=False, colorbar=False,
                                    axes=ax, figure=fig, darkness=0.5)
        ax.set_box_aspect(None, zoom=1.42)
        if view_titles:
            ax.set_title(f"{hemi.capitalize()} {view}", fontsize=6, color=QUIET, pad=-4)
    cax = fig.add_axes([x0 + 4 * pw + cw * 0.25, y0 + h * 0.18, cw * 0.22, h * 0.64])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap), cax=cax)
    cb.set_label(cbar_label, fontsize=6.5, color=INK)
    if cbar_ticks is not None:
        cb.set_ticks(cbar_ticks)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    return cb


def surface_view(fig, rect, values, roi, atlas_nii, cmap, vmin, vmax, hemi="left", view="lateral"):
    """One surface view of ROI values in rect = [x0, y0, w, h] (no colour bar); returns the axes."""
    v = np.asarray(values, float).copy()
    v[~cortical_mask(roi["roi"].tolist())] = np.nan
    v = np.clip(v, vmin, vmax)
    shift = vmin - 1.0
    img = roi_image(np.where(np.isnan(v), 0, v - shift), roi["atlas_value"].to_numpy(), atlas_nii, dilate=3)
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    ax = fig.add_axes(rect, projection="3d")
    tex = surface.vol_to_surf(img, fs[f"pial_{hemi}"], interpolation="nearest_most_frequent")
    tex = np.where(tex > 0, tex + shift, np.nan)
    plotting.plot_surf_stat_map(fs[f"infl_{hemi}"], tex, hemi=hemi, view=view, bg_map=fs[f"sulc_{hemi}"],
                                cmap=cmap, vmin=vmin, vmax=vmax, symmetric_cbar=False, colorbar=False,
                                axes=ax, figure=fig, darkness=0.5)
    ax.set_box_aspect(None, zoom=1.42)
    return ax
