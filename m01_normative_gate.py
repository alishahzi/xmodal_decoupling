# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m01: held-out prediction gate (CN and cohort references) with global-severity, reverse-direction, amyloid and
repeated-partition checks; fold-safe z-scores, decoupling and XDI (over the ROIs that pass the gate) for all participants."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from xmodal.crossmodal import CrossModalRidge, LocalGlobalRidge, global_features, negative_mean
from xmodal.folds import fold_of, make_folds
from xmodal.metrics import calibration_slope, mae, r2
from xmodal.pipeline import fold_zscores
from xmodal.utils import cli_config, ensure_dir, get_logger, load_dataset, load_roi_table, module_dir, set_seed

MODELS = ("whole", "local", "shuffled")
BASELINES = ("global", "localglobal")   # cohort reference only: global atrophy alone, and own ROI + global atrophy
REFS = ("cn", "cohort")   # cn: trained on training CN; cohort: trained on all training participants (no labels)


def iqr_text(v: np.ndarray) -> str:
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return f"{med:.3f} [{q1:.3f}, {q3:.3f}]"


def same_roi_corr(ZM: np.ndarray, ZF: np.ndarray) -> np.ndarray:
    a, b = ZM - ZM.mean(0), ZF - ZF.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


def perm_median_diff(fn, a_mask, b_mask, n_perm, seed):
    """Median over ROIs of fn(group a) - fn(group b), with a permutation p-value from shuffling membership."""
    obs = np.median(fn(a_mask) - fn(b_mask))
    pool = np.flatnonzero(a_mask | b_mask)
    na = int(a_mask.sum())
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(pool)
        ma, mb = np.zeros_like(a_mask), np.zeros_like(b_mask)
        ma[p[:na]], mb[p[na:]] = True, True
        null[i] = np.median(fn(ma) - fn(mb))
    return float(obs), float((1 + (np.abs(null) >= abs(obs)).sum()) / (n_perm + 1))


def main() -> None:
    cfg = cli_config("m01: held-out prediction gate and fold-safe participant outputs.")
    set_seed(cfg["seed"])
    out = cfg["outputs"]
    res_dir = ensure_dir(module_dir(cfg, "m01_dir"))
    log = get_logger("m01", res_dir / "m01_normative_gate.log")

    df, roi = load_dataset(cfg), load_roi_table(cfg)
    rois, R = roi["roi"].tolist(), len(roi)
    smri, fdg = df[roi["smri_col"]].to_numpy(float), df[roi["fdg_col"]].to_numpy(float)
    group = df["group"].to_numpy()
    is_cn = group == "CN"

    cv, e1 = cfg["cv"], cfg["e1"]
    folds = make_folds(df, cv["n_outer"], cv["n_repeats"], cfg["seed"], cv["stratify"])
    folds.to_csv(res_dir / out["folds"], index=False)
    fold = fold_of(folds, df["Subject_ID"], 0).to_numpy()
    log.info("Folds: %d outer x %d repeats written to %s", cv["n_outer"], cv["n_repeats"], out["folds"])

    n, K, S = len(df), cv["n_outer"], e1["n_shuffles"]
    ZM, ZF = np.full((n, R), np.nan), np.full((n, R), np.nan)
    pred = {(ref, m): np.full((n, R), np.nan) for ref in REFS for m in ("whole", "local")}
    pred_shuf = {ref: np.full((n, R, S), np.nan) for ref in REFS}
    D = {m: np.full((n, R), np.nan) for m in ("whole", "local")}            # cohort reference
    beta = {ref: np.zeros((K, R, R)) for ref in REFS}
    alpha = {(ref, m): np.zeros((K, R)) for ref in REFS for m in ("whole", "local")}

    pred_base = {b: np.full((n, R), np.nan) for b in BASELINES}
    pred_rev = np.full((n, R), np.nan)                                       # FDG -> sMRI, cohort reference
    alphas = cfg["ridge"]["alphas"]
    for k in range(K):
        tr, te = fold != k, fold == k
        trcn = tr & is_cn
        # ComBat on all training participants; normative z-scores from training CN
        zm_tr, zf_tr, ZM[te], ZF[te] = fold_zscores(cfg, df, smri, fdg, tr, te, is_cn)
        cn_in_tr = is_cn[tr]

        seed_k = cfg["seed"] + k
        rng = np.random.default_rng(seed_k)
        for ref in REFS:
            sel = cn_in_tr if ref == "cn" else np.ones(tr.sum(), bool)
            xm, xf = zm_tr[sel], zf_tr[sel]
            for m in ("whole", "local"):
                model = CrossModalRidge(m, alphas, cv["n_inner"], seed_k).fit(xm, xf)
                pred[(ref, m)][te] = model.predict(ZM[te])
                alpha[(ref, m)][k] = model.alpha_
                if m == "whole":
                    beta[ref][k] = model.beta_
                if ref == "cohort":
                    D[m][te] = model.decoupling(ZM[te], ZF[te])
            for s in range(S):
                perm = rng.permutation(len(xm))
                ms = CrossModalRidge("whole", alphas, cv["n_inner"], seed_k).fit(xm[perm], xf)
                pred_shuf[ref][te, :, s] = ms.predict(ZM[te])
        # Cohort reference only: global-severity baselines and the reverse direction
        g_tr, g_te = global_features(zm_tr, [zm_tr, ZM[te]])
        for b in BASELINES:
            mb = LocalGlobalRidge(alphas, cv["n_inner"], seed_k, include_local=b == "localglobal").fit(zm_tr, g_tr, zf_tr)
            pred_base[b][te] = mb.predict(ZM[te], g_te)
        pred_rev[te] = CrossModalRidge("whole", alphas, cv["n_inner"], seed_k).fit(zf_tr, zm_tr).predict(ZF[te])
        log.info("Fold %d: train %d (CN %d), test %d (CN %d)", k, tr.sum(), trcn.sum(), te.sum(), (te & is_cn).sum())

    # Per-ROI metrics: CN reference on held-out CN, cohort reference on all held-out participants
    tab = pd.DataFrame({"roi": rois, "cerebral": roi["cerebral"]})
    for ref in REFS:
        ev = is_cn if ref == "cn" else np.ones(n, bool)
        y = ZF[ev]
        for m in MODELS:
            if m == "shuffled":
                P = pred_shuf[ref][ev]
                vals = [np.mean([f(y, P[:, :, s]) for s in range(S)], 0) for f in (r2, mae, calibration_slope)]
            else:
                yhat = pred[(ref, m)][ev]
                vals = [r2(y, yhat), mae(y, yhat), calibration_slope(y, yhat)]
            for name, v in zip(("r2", "mae", "slope"), vals):
                tab[f"{name}_{ref}_{m}"] = v
    for b in BASELINES:
        tab[f"r2_cohort_{b}"] = r2(ZF, pred_base[b])
        tab[f"mae_cohort_{b}"] = mae(ZF, pred_base[b])
        tab[f"slope_cohort_{b}"] = calibration_slope(ZF, pred_base[b])
    tab["r2_reverse_whole"] = r2(ZM, pred_rev)                               # target: sMRI ROI
    amy = df["amyloid_status"].to_numpy()
    cn_pos, cn_neg = is_cn & (amy == "A+"), is_cn & (amy == "A-")
    for lab, ev in (("CN_Apos", cn_pos), ("CN_Aneg", cn_neg)):
        tab[f"r_local_{lab}"] = same_roi_corr(ZM[ev], ZF[ev])
        tab[f"r2_cohort_whole_{lab}"] = r2(ZF[ev], pred[("cohort", "whole")][ev])
    for g in cfg["expected"]["groups"]:
        ev = group == g
        tab[f"r2_cohort_whole_{g}"] = r2(ZF[ev], pred[("cohort", "whole")][ev])
        tab[f"r_local_{g}"] = same_roi_corr(ZM[ev], ZF[ev])
    thr = e1["r2_threshold"]
    tab["pass_cohort_whole"] = tab["r2_cohort_whole"] >= thr
    tab.to_csv(res_dir / "e1_roi_metrics.csv", index=False)

    rows = []
    for ref in REFS:
        for m in MODELS:
            rows.append({"reference": ref, "model": m,
                         "evaluated_on": "held-out CN" if ref == "cn" else "all held-out",
                         "r2_median_iqr": iqr_text(tab[f"r2_{ref}_{m}"]),
                         "mae_median_iqr": iqr_text(tab[f"mae_{ref}_{m}"]),
                         "slope_median_iqr": iqr_text(tab[f"slope_{ref}_{m}"]),
                         "n_roi_r2_ge_threshold": int((tab[f"r2_{ref}_{m}"] >= thr).sum())})
    for b in BASELINES:
        rows.append({"reference": "cohort", "model": b, "evaluated_on": "all held-out",
                     "r2_median_iqr": iqr_text(tab[f"r2_cohort_{b}"]),
                     "mae_median_iqr": iqr_text(tab[f"mae_cohort_{b}"]),
                     "slope_median_iqr": iqr_text(tab[f"slope_cohort_{b}"]),
                     "n_roi_r2_ge_threshold": int((tab[f"r2_cohort_{b}"] >= thr).sum())})
    rows.append({"reference": "cohort", "model": "reverse (FDG to sMRI)", "evaluated_on": "all held-out",
                 "r2_median_iqr": iqr_text(tab["r2_reverse_whole"]), "mae_median_iqr": "", "slope_median_iqr": "",
                 "n_roi_r2_ge_threshold": int((tab["r2_reverse_whole"] >= thr).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(res_dir / "e1_summary.csv", index=False)
    log.info("Per-ROI summary (n_roi with R2 >= %.2f):\n%s", thr, summary.to_string(index=False))

    stage = pd.DataFrame({g: {"n": int((group == g).sum()),
                              "same_roi_r_median_iqr": iqr_text(tab[f"r_local_{g}"]),
                              "cohort_whole_r2_median_iqr": iqr_text(tab[f"r2_cohort_whole_{g}"])}
                          for g in cfg["expected"]["groups"]}).T
    stage.to_csv(res_dir / "e1_coupling_by_group.csv")
    log.info("Coupling by group:\n%s", stage.to_string())

    tests = {}
    for ref in REFS:
        for other in ("local", "shuffled"):
            a, b = tab[f"r2_{ref}_whole"], tab[f"r2_{ref}_{other}"]
            stat, p = wilcoxon(a, b)
            tests[f"{ref}: whole_vs_{other}"] = {"median_r2_difference": float((a - b).median()),
                                                 "n_roi_whole_better": int((a > b).sum()),
                                                 "wilcoxon_W": float(stat), "p": float(p)}
            log.info("%s reference, whole vs %s: median R2 difference %.3f, whole better in %d/%d ROIs, p = %.2g",
                     ref, other, (a - b).median(), (a > b).sum(), R, p)

    for other in BASELINES + ("reverse",):
        a = tab["r2_cohort_whole"]
        b = tab["r2_reverse_whole"] if other == "reverse" else tab[f"r2_cohort_{other}"]
        stat, p = wilcoxon(a, b)
        key = "cohort: forward_vs_reverse" if other == "reverse" else f"cohort: whole_vs_{other}"
        tests[key] = {"median_r2_difference": float((a - b).median()), "n_roi_whole_better": int((a > b).sum()),
                      "wilcoxon_W": float(stat), "p": float(p)}
        log.info("%s: median R2 difference %.3f, first better in %d/%d ROIs, p = %.2g",
                 key, (a - b).median(), (a > b).sum(), R, p)

    # Amyloid within CN: is coupling already stronger in amyloid-positive CN?
    n_perm = e1["n_perm"]
    amyloid = {"n_CN_Apos": int(cn_pos.sum()), "n_CN_Aneg": int(cn_neg.sum())}
    fns = {"same_roi_r": lambda m: same_roi_corr(ZM[m], ZF[m]),
           "cohort_whole_r2": lambda m: r2(ZF[m], pred[("cohort", "whole")][m])}
    for name, fn in fns.items():
        diff, p_perm = perm_median_diff(fn, cn_pos, cn_neg, n_perm, cfg["seed"])
        a, b = fn(cn_pos), fn(cn_neg)
        amyloid[name] = {"median_Apos": float(np.median(a)), "median_Aneg": float(np.median(b)),
                         "median_roi_difference": diff, "n_roi_Apos_higher": int((a > b).sum()),
                         "p_wilcoxon_rois": float(wilcoxon(a, b).pvalue), "p_permutation": p_perm}
        log.info("CN A+ vs A-, %s: median %.3f vs %.3f, A+ higher in %d/%d ROIs, permutation p = %.3g",
                 name, np.median(a), np.median(b), (a > b).sum(), R, p_perm)

    n_pass = int(tab["pass_cohort_whole"].sum())
    gate = {"reference": "cohort", "model": "whole", "r2_threshold": thr, "n_roi": R,
            "n_roi_pass": n_pass, "required": int(np.floor(e1["min_roi_fraction"] * R)) + 1,
            "passed": bool(n_pass > e1["min_roi_fraction"] * R),
            "n_roi_pass_cn_reference": int((tab["r2_cn_whole"] >= thr).sum()),
            "flagged_rois": tab.loc[~tab["pass_cohort_whole"], "roi"].tolist(), "tests": tests,
            "amyloid_within_cn": amyloid}
    (res_dir / "e1_gate.json").write_text(json.dumps(gate, indent=2))
    log.info("Gate (cohort, whole-brain) %s: R2 >= %.2f in %d of %d ROIs; CN reference: %d ROIs",
             "PASSED" if gate["passed"] else "FAILED", thr, n_pass, R, gate["n_roi_pass_cn_reference"])

    # Fold-safe participant outputs (cohort reference) for later modules
    meta = roi.index[roi["roi"].isin(cfg["meta_roi"])].to_numpy()
    if len(meta) != len(cfg["meta_roi"]):
        raise ValueError(f"Meta-ROI regions missing from the {cfg['atlas']} ROI table.")
    passing = np.flatnonzero(tab["pass_cohort_whole"].to_numpy())   # XDI is averaged over gate-passing ROIs only
    meta_fail = [rois[i] for i in meta if i not in set(passing)]
    if meta_fail:
        log.warning("Meta-ROI regions below the gate (kept in XDI_P): %s", ", ".join(meta_fail))
    log.info("XDI over the %d ROIs that pass the gate; XDI_P over the %d meta-ROI regions", len(passing), len(meta))
    zf_hat = pred[("cohort", "whole")]
    part = pd.DataFrame({"Subject_ID": df["Subject_ID"], "group": group, "fold": fold,
                         "A": negative_mean(ZM), "H": negative_mean(ZF), "H_P": negative_mean(ZF, meta),
                         "H_coupled": negative_mean(zf_hat), "XDI": negative_mean(D["whole"], passing),
                         "XDI_P": negative_mean(D["whole"], meta), "XDI_local": negative_mean(D["local"], passing)})
    blocks = [pd.DataFrame(M, columns=[f"{p}_{r}" for r in rois])
              for p, M in (("zM", ZM), ("zF", ZF), ("zFhat", zf_hat), ("d", D["whole"]), ("dloc", D["local"]))]
    part = pd.concat([part] + blocks, axis=1)
    part.to_csv(res_dir / out["m01_participants"], index=False)
    log.info("Participant indices by group (median):\n%s",
             part.groupby("group")[["A", "H", "H_coupled", "XDI", "XDI_P"]].median()
             .loc[list(cfg["expected"]["groups"])].round(3).to_string())

    np.savez_compressed(res_dir / "m01_models.npz", rois=np.array(rois),
                        beta_cn=beta["cn"], beta_cohort=beta["cohort"],
                        **{f"alpha_{ref}_{m}": alpha[(ref, m)] for ref in REFS for m in ("whole", "local")})
    # Robustness: the cohort gate on every outer partition and at several thresholds
    rep_rows = []
    for rep in range(cv["n_repeats"]):
        fr = fold_of(folds, df["Subject_ID"], rep).to_numpy()
        P = {m: np.full((n, R), np.nan) for m in ("whole", "local", "global")}
        Zf = np.full((n, R), np.nan)
        for k in range(K):
            tr, te = fr != k, fr == k
            zm_tr, zf_tr, zm_te, Zf[te] = fold_zscores(cfg, df, smri, fdg, tr, te, is_cn)
            seed_k = cfg["seed"] + 100 * rep + k
            for m in ("whole", "local"):
                P[m][te] = CrossModalRidge(m, alphas, cv["n_inner"], seed_k).fit(zm_tr, zf_tr).predict(zm_te)
            g_tr, g_te = global_features(zm_tr, [zm_tr, zm_te])
            P["global"][te] = LocalGlobalRidge(alphas, cv["n_inner"], seed_k, include_local=False) \
                .fit(zm_tr, g_tr, zf_tr).predict(zm_te, g_te)
        r2s = {m: r2(Zf, P[m]) for m in P}
        for t_ in e1["thresholds"]:
            rep_rows.append({"repeat": rep, "threshold": t_,
                             **{f"n_pass_{m}": int((r2s[m] >= t_).sum()) for m in P},
                             **{f"median_r2_{m}": float(np.median(r2s[m])) for m in P},
                             "n_roi_whole_gt_global": int((r2s["whole"] > r2s["global"]).sum())})
        log.info("Repeat %d: whole-brain R2 >= %.2f in %d ROIs (global %d, local %d)", rep, thr,
                 int((r2s["whole"] >= thr).sum()), int((r2s["global"] >= thr).sum()), int((r2s["local"] >= thr).sum()))
    reps = pd.DataFrame(rep_rows)
    reps.to_csv(res_dir / "e1_repeats.csv", index=False)
    rob = reps.groupby("threshold")[[c for c in reps.columns if c.startswith(("n_pass", "n_roi"))]] \
        .agg(["mean", "min", "max"]).round(1)
    log.info("Robustness over %d partitions (mean, min, max):\n%s", cv["n_repeats"], rob.to_string())
    log.info("Wrote %s and results to %s", out["m01_participants"], res_dir)


if __name__ == "__main__":
    main()
