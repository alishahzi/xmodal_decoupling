# Developed by: Shahzad Ali
# Last modified: 2026-12-11

"""m04: sensitivity analyses of the held-out prediction. The pipeline is rerun on the first outer partition with
cerebral ROIs only (cerebellum excluded), with 3T scans only, without ComBat, and with an amyloid-negative CN normative reference; for each
variant the median held-out R2 of the whole-brain and local models, the number of ROIs reaching the threshold and the
number of ROIs in which the whole-brain model is better. Generalisation across acquisition phases: each ADNI phase is held
out in turn, with ComBat omitted (unseen sites cannot be harmonised) and the normative models fitted on the CN
participants of the remaining phases. Fully nested preprocessing: ComBat and the normative models refitted within
every inner training fold, both for selecting the ridge penalty and for cross-fitting the residual scale (with the
penalty for each cross-fitted part selected without that part), compared with the main procedure on the first outer
partition."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests

from m05_interpretation import perm_contrast
from xmodal.crossmodal import CrossModalRidge, LocalGlobalRidge, _coef, _coef_per_target, global_features, negative_mean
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


def select_alpha(za_m, za_f, zb_m, zb_f, alphas, mse):
    """Accumulate validation squared error per penalty and FDG ROI (whole-brain ridge without intercept)."""
    for k, a in enumerate(alphas):
        mse[k] += ((zb_f - zb_m @ _coef(za_m, za_f, a, False)) ** 2).sum(0)


def nested_fold(cfg, df, smri, fdg, tr, te, is_cn, alphas, n_inner, seed):
    """Whole-brain model for one outer fold with ComBat and normative models refitted in every inner training fold.
    Returns held-out predictions, the residual scale and the selected penalties."""
    zm_tr, zf_tr, zm_te, _ = fold_zscores(cfg, df, smri, fdg, tr, te, is_cn)
    idx = np.flatnonzero(tr)
    splits = list(KFold(n_inner, shuffle=True, random_state=seed).split(idx))
    mse = np.zeros((len(alphas), fdg.shape[1]))
    res = []
    for a_i, b_i in splits:
        A, B = np.zeros(len(df), bool), np.zeros(len(df), bool)
        A[idx[a_i]], B[idx[b_i]] = True, True
        za_m, za_f, zb_m, zb_f = fold_zscores(cfg, df, smri, fdg, A, B, is_cn)   # preprocessing refitted on A
        select_alpha(za_m, za_f, zb_m, zb_f, alphas, mse)
        mse_a = np.zeros_like(mse)                                                # penalty chosen without B
        for c_i, v_i in KFold(n_inner, shuffle=True, random_state=seed).split(za_m):
            select_alpha(za_m[c_i], za_f[c_i], za_m[v_i], za_f[v_i], alphas, mse_a)
        lam_a = np.asarray(alphas)[mse_a.argmin(0)]
        res.append(zb_f - zb_m @ _coef_per_target(za_m, za_f, lam_a, False))
    lam = np.asarray(alphas)[mse.argmin(0)]
    pred = zm_te @ _coef_per_target(zm_tr, zf_tr, lam, False)
    sigma = np.sqrt((np.vstack(res) ** 2).mean(0))
    return pred, sigma, lam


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

    # Leave-one-ADNI-phase-out: train on the other phases, test on the held-out phase (no ComBat)
    smri, fdg = df_all[roi_all["smri_col"]].to_numpy(float), df_all[roi_all["fdg_col"]].to_numpy(float)
    is_cn = (df_all["group"] == "CN").to_numpy()
    alphas, n_inner = cfg["ridge"]["alphas"], cfg["cv"]["n_inner"]
    phase = df_all["study"].to_numpy()
    lpo = []
    for ph in sorted(np.unique(phase)):
        tr, te = phase != ph, phase == ph
        zm_tr, zf_tr, zm_te, zf_te = fold_zscores(cfg, df_all, smri, fdg, tr, te, is_cn, ())
        pw = CrossModalRidge("whole", alphas, n_inner, cfg["seed"]).fit(zm_tr, zf_tr).predict(zm_te)
        pl = CrossModalRidge("local", alphas, n_inner, cfg["seed"]).fit(zm_tr, zf_tr).predict(zm_te)
        g_tr, g_te = global_features(zm_tr, [zm_tr, zm_te])
        pg = LocalGlobalRidge(alphas, n_inner, cfg["seed"], include_local=True).fit(zm_tr, g_tr, zf_tr).predict(zm_te, g_te)
        rw, rl, rg = r2(zf_te, pw), r2(zf_te, pl), r2(zf_te, pg)
        lpo.append({"held_out_phase": ph, "n_test": int(te.sum()), "n_train": int(tr.sum()),
                    "n_cn_reference": int((tr & is_cn).sum()),
                    "groups_test": "; ".join(f"{g} {c}" for g, c in df_all.loc[te, "group"].value_counts().items()),
                    "median_r2_whole": float(np.median(rw)), "median_r2_local": float(np.median(rl)),
                    "median_r2_localglobal": float(np.median(rg)), "n_pass": int((rw >= thr).sum()),
                    "n_whole_better_local": int((rw > rl).sum()), "n_whole_better_localglobal": int((rw > rg).sum())})
        log.info("Held-out phase %s: %s", ph, lpo[-1])
    lpo = pd.DataFrame(lpo)
    lpo.to_csv(res_dir / "m04_leave_phase_out.csv", index=False)
    log.info("Leave-one-phase-out:\n%s", lpo.drop(columns="groups_test").round(3).to_string(index=False))

    # Fully nested preprocessing versus the main procedure (first outer partition)
    group = df_all["group"].to_numpy()
    n, R = len(df_all), len(roi_all)
    ZF, P, Pn, D, Dn = (np.full((n, R), np.nan) for _ in range(5))
    lam_main, lam_nest, sig_ratio = [], [], []
    for k in range(cfg["cv"]["n_outer"]):
        tr, te = fold_all != k, fold_all == k
        zm_tr, zf_tr, zm_te, ZF[te] = fold_zscores(cfg, df_all, smri, fdg, tr, te, is_cn)
        m = CrossModalRidge("whole", alphas, n_inner, cfg["seed"] + k).fit(zm_tr, zf_tr)
        P[te], D[te] = m.predict(zm_te), m.decoupling(zm_te, ZF[te])
        pn, sn, ln = nested_fold(cfg, df_all, smri, fdg, tr, te, is_cn, alphas, n_inner, cfg["seed"] + k)
        Pn[te], Dn[te] = pn, (ZF[te] - pn) / sn
        lam_main.append(m.alpha_)
        lam_nest.append(ln)
        sig_ratio.append(sn / m.sigma_)
        log.info("Nested preprocessing, fold %d done", k)
    gate = json.loads((module_dir(cfg, "m01_dir") / "e1_gate.json").read_text())
    passing = ~np.isin(roi_all["roi"].to_numpy(), gate["flagged_rois"])
    r_main, r_nest = r2(ZF, P), r2(ZF, Pn)
    sel = np.isin(group, ["sMCI", "pMCI"])
    y = (group[sel] == "pMCI").astype(int)
    sig = {}
    for name, Dm in (("main", D), ("nested", Dn)):
        diff, g, p = perm_contrast(Dm[sel][:, passing], y, cfg["e4"]["n_perm"], cfg["seed"])
        sig[name] = (multipletests(p, method="fdr_bh")[1] < cfg["e4"]["fdr_q"]) & (diff < 0)
    xdi_m, xdi_n = negative_mean(D, np.flatnonzero(passing)), negative_mean(Dn, np.flatnonzero(passing))
    nest = {"median_r2_main": float(np.median(r_main)), "median_r2_nested": float(np.median(r_nest)),
            "n_pass_main": int((r_main >= thr).sum()), "n_pass_nested": int((r_nest >= thr).sum()),
            "median_abs_r2_difference": float(np.median(np.abs(r_main - r_nest))),
            "share_same_penalty": float(np.mean(np.array(lam_main) == np.array(lam_nest))),
            "median_sigma_ratio_nested_main": float(np.median(np.array(sig_ratio))),
            "r_xdi": float(np.corrcoef(xdi_m, xdi_n)[0, 1]),
            "median_roi_r_d": float(np.median([np.corrcoef(D[:, j], Dn[:, j])[0, 1] for j in np.flatnonzero(passing)])),
            "xdi_median_ratio_nested_main": float(np.median(xdi_n) / np.median(xdi_m)),
            "n_sig_pmci_lower_main": int(sig["main"].sum()), "n_sig_pmci_lower_nested": int(sig["nested"].sum()),
            "n_sig_shared": int((sig["main"] & sig["nested"]).sum())}
    (res_dir / "m04_nested_preprocessing.json").write_text(json.dumps(nest, indent=2))
    log.info("Nested preprocessing versus main procedure: %s", nest)


if __name__ == "__main__":
    main()
