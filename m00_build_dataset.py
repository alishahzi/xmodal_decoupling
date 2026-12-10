# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m00: build the analysis dataset (data/<atlas>/xmodal_dataset.csv) from mydata_ADNI.xlsx for the chosen atlas
(--atlas aal2 | dk): regional sMRI and FDG values from that atlas's sheets, same cohort and covariates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from xmodal.atlas import canonical_roi, hemisphere_of, lobe_of
from xmodal.utils import cli_config, ensure_dir, get_logger, robust_z, set_seed


def read_sheet(path, sheet, keep):
    return pd.read_excel(path, sheet_name=sheet, usecols=lambda c: keep(str(c)))


def main() -> None:
    cfg = cli_config("m00: build the analysis dataset from mydata_ADNI.xlsx.")
    dc, src, paths, out = cfg["data"], cfg["roi_source"], cfg["paths"], cfg["outputs"]
    set_seed(cfg["seed"])
    data_dir = ensure_dir(paths["data_dir"])
    log = get_logger("m00", data_dir / out["log"])
    log.info("Source: %s; atlas: %s (sMRI sheet %s, FDG sheet %s)", paths["raw_xlsx"], cfg["atlas"],
             src["smri_sheet"], src["fdg_sheet"])

    ids = dc["id_cols"]
    demo_cols = set(ids) | set(dc["include"]) | {dc["label_col"]} | set(dc["covariates"])
    demo = read_sheet(paths["raw_xlsx"], dc["sheets"]["demographic"], lambda c: c in demo_cols)
    s_pre, f_pre = tuple(src["smri_prefixes"]), tuple(src["fdg_prefixes"])
    smri = read_sheet(paths["raw_xlsx"], src["smri_sheet"], lambda c: c in ids or c.startswith(s_pre))
    fdg = read_sheet(paths["raw_xlsx"], src["fdg_sheet"], lambda c: c in ids or c.startswith(f_pre))
    log.info("Demographic rows: %d", len(demo))

    # Inclusion: baseline sMRI passing QC and baseline FDG
    mask = pd.Series(True, index=demo.index)
    for col, val in dc["include"].items():
        mask &= demo[col] == val
    demo = demo[mask].copy()
    log.info("Included (%s): %d", ", ".join(f"{k}=={v}" for k, v in dc["include"].items()), len(demo))
    if demo.duplicated(ids).any():
        raise ValueError("Duplicate participant-session rows after inclusion.")

    # ROI columns, renamed to sMRI_<ROI> and FDG_<ROI>
    def roi_of(col, prefixes):
        name = col[len(next(p for p in prefixes if col.startswith(p))):]
        return src["roi_name_fixes"].get(canonical_roi(name), canonical_roi(name))

    s_cols = [c for c in smri.columns if c.startswith(s_pre)]
    f_cols = [c for c in fdg.columns if c.startswith(f_pre)]
    rois = [roi_of(c, s_pre) for c in s_cols]
    f_rois = [roi_of(c, f_pre) for c in f_cols]
    if len(rois) != src["n_rois"] or len(set(rois)) != len(rois) or sorted(rois) != sorted(f_rois):
        raise ValueError("sMRI and FDG ROI lists differ, repeat names or have the wrong length.")
    if paths["atlas_labels"] is not None:
        atlas = pd.read_csv(paths["atlas_labels"], sep=r"\s+", header=None, usecols=[0, 1], names=["value", "roi"])
        if atlas["roi"].tolist() != rois:
            raise ValueError("ROI names or order differ from the atlas labels.")
        atlas_value = atlas["value"].to_numpy()
    else:
        atlas_value = np.full(len(rois), np.nan)
    smri = smri.rename(columns={c: "sMRI_" + r for c, r in zip(s_cols, rois)})
    fdg = fdg.rename(columns={c: "FDG_" + r for c, r in zip(f_cols, f_rois)})

    df = (demo.merge(smri.drop_duplicates(ids), on=ids, how="left", validate="one_to_one")
              .merge(fdg.drop_duplicates(ids), on=ids, how="left", validate="one_to_one"))
    roi_value_cols = ["sMRI_" + r for r in rois] + ["FDG_" + r for r in rois]
    n_missing = df[roi_value_cols].isna().any(axis=1).sum()
    if n_missing:
        raise ValueError(f"{n_missing} included participants have missing ROI values.")

    # Covariates and group labels
    df = df.rename(columns=dc["covariates"])
    df["group"] = df[dc["label_col"]].map(dc["label_map"])
    if df["group"].isna().any():
        raise ValueError(f"Unmapped labels: {sorted(df.loc[df.group.isna(), dc['label_col']].unique())}")

    # Exclusion: eTIV beyond the robust-SD limit (segmentation failures)
    df["etiv_robust_z"] = robust_z(df["etiv"])
    out_mask = df["etiv_robust_z"].abs() > dc["etiv_max_robust_sd"]
    for _, r in df[out_mask].iterrows():
        log.info("Excluded (eTIV robust z = %.2f): %s, %s", r.etiv_robust_z, r.ptid, r.group)
    df = df[~out_mask].reset_index(drop=True)
    log.info("Final cohort: %d", len(df))

    # FDG ComBat batch: sites with fewer than min_site_n participants pooled
    site_n = df["site"].map(df["site"].value_counts())
    df["fdg_batch"] = df["site"].astype(str).where(site_n >= dc["min_site_n"], "pooled")
    log.info("FDG batches: %d (%d participants in the pooled batch)",
             df["fdg_batch"].nunique(), (df["fdg_batch"] == "pooled").sum())

    meta = ["Subject_ID", "session_id", "ptid", "group", "diagnosis", "study", "site", "fdg_batch",
            "field_strength", "age", "sex", "education", "mmse", "cdr_sb", "amyloid_status", "etiv"]
    df = df[meta + roi_value_cols].sort_values("Subject_ID").reset_index(drop=True)

    # Cohort lock
    exp = cfg["expected"]
    counts = df["group"].value_counts().to_dict()
    log.info("Groups: %s", counts)
    if len(df) != exp["n_final"] or counts != exp["groups"] or mask.sum() != exp["n_included"]:
        raise ValueError(f"Cohort differs from the locked cohort in config.yaml: {counts}")

    # ROI table
    roi_table = pd.DataFrame({
        "roi_index": range(1, len(rois) + 1),
        "roi": rois,
        "atlas_value": atlas_value,
        "smri_col": ["sMRI_" + r for r in rois],
        "fdg_col": ["FDG_" + r for r in rois],
        "hemisphere": [{"M": "midline"}.get(hemisphere_of(r), hemisphere_of(r)) for r in rois],
        "lobe": [lobe_of(r) for r in rois],
        "cerebral": [lobe_of(r) != "Cerebellum" for r in rois],
    })
    log.info("ROIs: %d (%d cerebral)", len(roi_table), roi_table["cerebral"].sum())

    # Group summary (Table 1)
    order = list(exp["groups"])
    g = df.groupby("group")
    msd = lambda c, d=1: g[c].agg(lambda x: f"{x.mean():.{d}f} ± {x.std():.{d}f}")
    summary = pd.DataFrame({
        "n": g.size(),
        "age": msd("age"),
        "female_pct": g["sex"].agg(lambda x: round(100 * (x == "F").mean(), 1)),
        "education": msd("education"),
        "mmse": msd("mmse"),
        "cdr_sb": msd("cdr_sb"),
        "amyloid_known": g["amyloid_status"].agg(lambda x: x.notna().sum()),
        "amyloid_pos_pct": g["amyloid_status"].agg(lambda x: round(100 * (x == "A+").sum() / x.notna().sum(), 1)),
        "field_1p5T_pct": g["field_strength"].agg(lambda x: round(100 * (x == 1.5).mean(), 1)),
    }).loc[order]
    log.info("Group summary:\n%s", summary.to_string())

    df.to_csv(data_dir / out["dataset"], index=False)
    roi_table.to_csv(data_dir / out["roi_table"], index=False)
    summary.to_csv(data_dir / out["group_summary"])
    log.info("Wrote %s (%d rows x %d columns)", out["dataset"], *df.shape)


if __name__ == "__main__":
    main()
