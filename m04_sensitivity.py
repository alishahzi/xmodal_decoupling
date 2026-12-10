# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m04: sensitivity analyses of the held-out prediction. The pipeline is rerun on the first outer partition with
cerebral ROIs only (cerebellum excluded), with 3T scans only, without ComBat, and with an amyloid-negative CN normative reference; for each
variant the median held-out R2 of the whole-brain and local models, the number of ROIs reaching the threshold and the
number of ROIs in which the whole-brain model is better."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from xmodal.crossmodal import CrossModalRidge
from xmodal.folds import fold_of
from xmodal.metrics import r2
from xmodal.pipeline import fold_zscores
from xmodal.utils import cli_config, ensure_dir, get_logger, load_dataset, load_roi_table, module_dir, set_seed

VARIANTS = {
    "main": "Main analysis (all ROIs, ComBat, all CN as reference)",
    "cerebral": "Cerebral ROIs only (cerebellum excluded)",
    "t3_only": "3T scans only",
    "no_combat": "Without ComBat",
    "cn_aneg_reference": "Amyloid-negative CN as normative reference",
}


def pool_batches(s: pd.Series, min_n: int = 10) -> pd.Series:
    """Pool FDG batches with fewer than min_n participants in the analysed subset."""
    small = s.map(s.value_counts()) < min_n
    return s.astype(str).where(~small, "pooled")


def heldout_r2(cfg, df, smri, fdg, fold, ref, combat, R):
    """Held-out R2 per ROI of the cohort whole-brain and local models."""
    n = len(df)
    ZF, P, PL = (np.full((n, R), np.nan) for _ in range(3))
    alphas, n_inner = cfg["ridge"]["alphas"], cfg["cv"]["n_inner"]
    for k in range(cfg["cv"]["n_outer"]):
        tr, te = fold != k, fold == k
        zm_tr, zf_tr, zm_te, ZF[te] = fold_zscores(cfg, df, smri, fdg, tr, te, ref, combat)
        P[te] = CrossModalRidge("whole", alphas, n_inner, cfg["seed"] + k).fit(zm_tr, zf_tr).predict(zm_te)
        PL[te] = CrossModalRidge("local", alphas, n_inner, cfg["seed"] + k).fit(zm_tr, zf_tr).predict(zm_te)
    return r2(ZF, P), r2(ZF, PL)


def main() -> None:
    cfg = cli_config("m04: sensitivity analyses.")
    set_seed(cfg["seed"])
    res_dir = ensure_dir(module_dir(cfg, "m04_dir"))
    log = get_logger("m04", res_dir / "m04_sensitivity.log")
    thr = cfg["e1"]["r2_threshold"]

    df_all, roi_all = load_dataset(cfg), load_roi_table(cfg)
    folds = pd.read_csv(module_dir(cfg, "m01_dir") / cfg["outputs"]["folds"])
    fold_all = fold_of(folds, df_all["Subject_ID"], 0).to_numpy()
    rows = []
    for v, desc in VARIANTS.items():
        keep = (df_all["field_strength"] == 3).to_numpy() if v == "t3_only" else np.ones(len(df_all), bool)
        df = df_all[keep].reset_index(drop=True)
        roi = roi_all[roi_all["cerebral"]].reset_index(drop=True) if v == "cerebral" else roi_all
        R = len(roi)
        smri, fdg = df[roi["smri_col"]].to_numpy(float), df[roi["fdg_col"]].to_numpy(float)
        if v == "t3_only":
            df["fdg_batch"] = pool_batches(df["fdg_batch"])
        combat = () if v == "no_combat" else ("fdg",) if v == "t3_only" else ("smri", "fdg")
        ref = (df["group"] == "CN").to_numpy()
        if v == "cn_aneg_reference":
            ref &= (df["amyloid_status"] == "A-").to_numpy()
        r2_whole, r2_local = heldout_r2(cfg, df, smri, fdg, fold_all[keep], ref, combat, R)
        n_pass = int((r2_whole >= thr).sum())
        rows.append({"variant": v, "description": desc, "n": int(len(df)), "n_reference": int(ref.sum()),
                     "n_roi": R, "median_r2_whole": float(np.median(r2_whole)),
                     "median_r2_local": float(np.median(r2_local)), "n_pass": n_pass, "passed": bool(n_pass > R / 2),
                     "n_whole_better": int((r2_whole > r2_local).sum())})
        log.info("%s: n = %d, reference n = %d; %d/%d ROIs reach R2 >= %.2f (median R2 %.3f; local %.3f); "
                 "whole-brain better in %d", v, len(df), ref.sum(), n_pass, R, thr, np.median(r2_whole),
                 np.median(r2_local), rows[-1]["n_whole_better"])
    tab = pd.DataFrame(rows)
    tab.to_csv(res_dir / "e5_sensitivity.csv", index=False)
    (res_dir / "e5_sensitivity.json").write_text(json.dumps(rows, indent=2))
    log.info("Summary:\n%s", tab.drop(columns="description").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
