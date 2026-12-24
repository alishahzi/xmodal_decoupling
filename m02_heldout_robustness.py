# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m02: robustness of the held-out prediction. (1) Cohort whole-brain model trained on random subsets of the size of the CN training set,
to separate training-set size from training-set composition; (2) a stage-mean predictor and a comparison of
whole-brain and local models after removing training-set stage means from both modalities; (3) participant-level
bootstrap confidence intervals for the coupling measures by stage and the ADD minus CN difference; (4) stage-wise
prediction error (MAE, RMSE), calibration slope and variance of the FDG deviations, to separate stronger coupling from
larger outcome variance."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from xmodal.crossmodal import CrossModalRidge
from xmodal.folds import fold_of
from xmodal.metrics import calibration_slope, r2
from xmodal.pipeline import fold_zscores
from xmodal.utils import cli_config, ensure_dir, get_logger, load_dataset, load_roi_table, module_dir, set_seed

STAGES = ["CN", "sMCI", "pMCI", "ADD"]
N_SUB, N_BOOT = 5, 1000


def summary(r2v: np.ndarray, thr: float) -> dict:
    return {"median_r2": float(np.median(r2v)), "n_pass": int((r2v >= thr).sum())}


def same_roi_r(ZM, ZF):
    a, b = ZM - ZM.mean(0), ZF - ZF.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


def main() -> None:
    cfg = cli_config("m02: robustness of the held-out prediction.")
    set_seed(cfg["seed"])
    res_dir = ensure_dir(module_dir(cfg, "m02_dir"))
    log = get_logger("m02", res_dir / "m02_heldout_robustness.log")
    thr, alphas, n_inner = cfg["e1"]["r2_threshold"], cfg["ridge"]["alphas"], cfg["cv"]["n_inner"]

    df, roi = load_dataset(cfg), load_roi_table(cfg)
    smri, fdg = df[roi["smri_col"]].to_numpy(float), df[roi["fdg_col"]].to_numpy(float)
    group = df["group"].to_numpy()
    is_cn = group == "CN"
    folds = pd.read_csv(module_dir(cfg, "m01_dir") / cfg["outputs"]["folds"])
    fold = fold_of(folds, df["Subject_ID"], 0).to_numpy()
    n, R = len(df), len(roi)
    rng = np.random.default_rng(cfg["seed"])

    ZM, ZF = np.empty((n, R)), np.empty((n, R))
    P = {k: np.empty((n, R)) for k in ["cn", "cohort", "stage_mean", "whole_adj", "local_adj"]}
    P_sub = np.empty((N_SUB, n, R))
    n_cn_train = []
    for k in range(cfg["cv"]["n_outer"]):
        tr, te = fold != k, fold == k
        zm_tr, zf_tr, ZM[te], ZF[te] = fold_zscores(cfg, df, smri, fdg, tr, te, is_cn)
        g_tr, g_te = group[tr], group[te]
        cn = g_tr == "CN"
        n_cn_train.append(int(cn.sum()))
        P["cn"][te] = CrossModalRidge("whole", alphas, n_inner, cfg["seed"] + k).fit(zm_tr[cn], zf_tr[cn]).predict(ZM[te])
        P["cohort"][te] = CrossModalRidge("whole", alphas, n_inner, cfg["seed"] + k).fit(zm_tr, zf_tr).predict(ZM[te])
        for s in range(N_SUB):                     # cohort model trained on as many participants as CN training
            idx = rng.choice(len(zm_tr), cn.sum(), replace=False)
            m = CrossModalRidge("whole", alphas, n_inner, cfg["seed"] + 10 * k + s).fit(zm_tr[idx], zf_tr[idx])
            P_sub[s][te] = m.predict(ZM[te])
        # stage means of the training set (uses labels; explanatory control only)
        stages = np.unique(g_tr)
        mu_m = {g: zm_tr[g_tr == g].mean(0) for g in stages}
        mu_f = {g: zf_tr[g_tr == g].mean(0) for g in stages}
        Mtr, Ftr = np.array([mu_m[g] for g in g_tr]), np.array([mu_f[g] for g in g_tr])
        Mte, Fte = np.array([mu_m[g] for g in g_te]), np.array([mu_f[g] for g in g_te])
        P["stage_mean"][te] = Fte
        for kind in ("whole", "local"):
            m = CrossModalRidge(kind, alphas, n_inner, cfg["seed"] + k).fit(zm_tr - Mtr, zf_tr - Ftr)
            P[f"{kind}_adj"][te] = Fte + m.predict(ZM[te] - Mte)

    out = {"n_cn_train_per_fold": n_cn_train}
    cn_mask = is_cn
    out["cn_model_on_cn"] = summary(r2(ZF[cn_mask], P["cn"][cn_mask]), thr)
    out["cohort_model_all"] = summary(r2(ZF, P["cohort"]), thr)
    out["cohort_model_on_cn"] = summary(r2(ZF[cn_mask], P["cohort"][cn_mask]), thr)
    subs = [summary(r2(ZF, P_sub[s]), thr) for s in range(N_SUB)]
    subs_cn = [summary(r2(ZF[cn_mask], P_sub[s][cn_mask]), thr) for s in range(N_SUB)]
    out["cohort_size_matched_all"] = {"median_r2": [d["median_r2"] for d in subs], "n_pass": [d["n_pass"] for d in subs]}
    out["cohort_size_matched_on_cn"] = {"median_r2": [d["median_r2"] for d in subs_cn],
                                        "n_pass": [d["n_pass"] for d in subs_cn]}
    for k in ("stage_mean", "whole_adj", "local_adj"):
        r = r2(ZF, P[k])
        out[k] = summary(r, thr)
    out["whole_adj_better_rois"] = int((r2(ZF, P["whole_adj"]) > r2(ZF, P["local_adj"])).sum())
    log.info("CN training size per fold: %s", n_cn_train)
    log.info("CN-trained model on CN: median R2 %.3f (%d ROIs >= %.2f)", out["cn_model_on_cn"]["median_r2"],
             out["cn_model_on_cn"]["n_pass"], thr)
    log.info("Cohort model (full training set): all %.3f (%d), CN only %.3f", out["cohort_model_all"]["median_r2"],
             out["cohort_model_all"]["n_pass"], out["cohort_model_on_cn"]["median_r2"])
    log.info("Cohort model, size-matched to CN training: all median R2 %s, n pass %s; on CN %s",
             np.round(out["cohort_size_matched_all"]["median_r2"], 3), out["cohort_size_matched_all"]["n_pass"],
             np.round(out["cohort_size_matched_on_cn"]["median_r2"], 3))
    log.info("Stage-mean predictor %.3f (%d); stage-adjusted whole %.3f (%d) vs local %.3f (%d); whole better in %d ROIs",
             out["stage_mean"]["median_r2"], out["stage_mean"]["n_pass"], out["whole_adj"]["median_r2"],
             out["whole_adj"]["n_pass"], out["local_adj"]["median_r2"], out["local_adj"]["n_pass"],
             out["whole_adj_better_rois"])

    # Participant-level bootstrap of the stage coupling measures (cohort whole-brain out-of-fold predictions of m01)
    part = pd.read_csv(module_dir(cfg, "m01_dir") / cfg["outputs"]["m01_participants"])
    rois = roi["roi"].tolist()
    zm = part[[f"zM_{r}" for r in rois]].to_numpy()
    zf = part[[f"zF_{r}" for r in rois]].to_numpy()
    zh = part[[f"zFhat_{r}" for r in rois]].to_numpy()
    grp = part["group"].to_numpy()
    rows, boot = [], {g: {"r2": [], "r": []} for g in STAGES}
    for g in STAGES:
        idx = np.flatnonzero(grp == g)
        est_r2, est_r = np.median(r2(zf[idx], zh[idx])), np.median(same_roi_r(zm[idx], zf[idx]))
        for _ in range(N_BOOT):
            i = rng.choice(idx, len(idx), replace=True)
            boot[g]["r2"].append(np.median(r2(zf[i], zh[i])))
            boot[g]["r"].append(np.median(same_roi_r(zm[i], zf[i])))
        rows.append({"stage": g, "n": len(idx), "median_r2": est_r2,
                     "r2_CI_low": np.percentile(boot[g]["r2"], 2.5), "r2_CI_high": np.percentile(boot[g]["r2"], 97.5),
                     "median_same_roi_r": est_r, "r_CI_low": np.percentile(boot[g]["r"], 2.5),
                     "r_CI_high": np.percentile(boot[g]["r"], 97.5)})
    stage = pd.DataFrame(rows)
    for m, col in (("r2", "median_r2"), ("r", "median_same_roi_r")):
        diff = np.array(boot["ADD"][m]) - np.array(boot["CN"][m])
        est = stage.set_index("stage").loc["ADD", col] - stage.set_index("stage").loc["CN", col]
        out[f"ADD_minus_CN_{m}"] = {"estimate": float(est), "CI": np.percentile(diff, [2.5, 97.5]).tolist()}
    stage.to_csv(res_dir / "e1_stage_bootstrap.csv", index=False)

    # Stage-wise error, calibration and outcome variance (medians over ROIs), with ADD minus CN bootstrap CIs
    def stage_metrics(i):
        res = zf[i] - zh[i]
        return {"var_zF": np.median(zf[i].var(0, ddof=1)), "rmse": np.median(np.sqrt((res ** 2).mean(0))),
                "mae": np.median(np.abs(res).mean(0)), "slope": np.median(calibration_slope(zf[i], zh[i])),
                "r2": np.median(r2(zf[i], zh[i]))}
    err_rows, err_boot = [], {g: [] for g in ("CN", "ADD")}
    for g in STAGES:
        idx = np.flatnonzero(grp == g)
        err_rows.append({"stage": g, "n": len(idx), **stage_metrics(idx)})
        if g in err_boot:
            for _ in range(N_BOOT):
                err_boot[g].append(stage_metrics(rng.choice(idx, len(idx), replace=True)))
    err = pd.DataFrame(err_rows)
    err.to_csv(res_dir / "m02_stage_errors.csv", index=False)
    out["stage_errors"] = err.to_dict("records")
    for m in ("var_zF", "rmse", "mae", "slope"):
        diff = np.array([a[m] - b[m] for a, b in zip(err_boot["ADD"], err_boot["CN"])])
        est = err.set_index("stage").loc["ADD", m] - err.set_index("stage").loc["CN", m]
        out[f"ADD_minus_CN_{m}"] = {"estimate": float(est), "CI": np.percentile(diff, [2.5, 97.5]).tolist()}
    log.info("Stage-wise error and outcome variance (medians over ROIs):\n%s", err.round(3).to_string(index=False))
    log.info("ADD - CN: variance %s, RMSE %s, MAE %s, slope %s",
             *[f"{out[f'ADD_minus_CN_{m}']['estimate']:.3f} {np.round(out[f'ADD_minus_CN_{m}']['CI'], 3)}"
               for m in ("var_zF", "rmse", "mae", "slope")])
    log.info("Stage coupling with participant-bootstrap 95%% CIs:\n%s", stage.round(3).to_string(index=False))
    log.info("ADD - CN: median R2 %.3f %s; same-ROI r %.3f %s", out["ADD_minus_CN_r2"]["estimate"],
             np.round(out["ADD_minus_CN_r2"]["CI"], 3), out["ADD_minus_CN_r"]["estimate"],
             np.round(out["ADD_minus_CN_r"]["CI"], 3))
    (res_dir / "e1_robustness.json").write_text(json.dumps(out, indent=2))
    log.info("Done.")


if __name__ == "__main__":
    main()
