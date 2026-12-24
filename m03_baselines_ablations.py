# Developed by: Shahzad Ali
# Last modified: 2026-12-11

"""m03: baselines and ablations of the held-out prediction. (1) Whole-brain ridge against a stronger MRI baseline (own ROI,
contralateral ROI, mean atrophy and five principal components of the sMRI deviations), both with an intercept, on the
first and on all ten outer partitions; (2) ablation of the medial temporal predictors (whole-brain models without them
and with them only), and of each lobe's predictors in turn; (3) a shuffled-correspondence control that re-pairs sMRI
and FDG only within clinical stage; (4) participant-level bootstrap confidence intervals for the differences in median
held-out R2; (5) decoupling scores from alternative predictive models (local plus global atrophy; stronger baseline),
compared with those of the whole-brain model."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests

from m05_interpretation import perm_contrast
from xmodal.atlas import LOBES, lobe_of
from xmodal.crossmodal import CrossModalRidge, LocalGlobalRidge, global_features, negative_mean
from xmodal.folds import fold_of
from scipy.stats import wilcoxon

from xmodal.metrics import calibration_slope, r2
from xmodal.pipeline import fold_zscores
from xmodal.utils import cli_config, ensure_dir, get_logger, load_dataset, load_roi_table, module_dir, set_seed

N_PC = 5


def contralateral(rois: list[str]) -> np.ndarray:
    pos = {r: i for i, r in enumerate(rois)}
    out = []
    for i, r in enumerate(rois):
        twin = r[:-2] + ("_R" if r.endswith("_L") else "_L") if r.endswith(("_L", "_R")) else r
        out.append(pos.get(twin, i))
    return np.array(out)


def whole_icpt(zm_tr, zf_tr, zm_te, alphas, n_inner, seed, cols=None):
    """Whole-brain ridge with an intercept (training means removed), optionally restricted to predictor columns."""
    cols = np.arange(zm_tr.shape[1]) if cols is None else cols
    mx, my = zm_tr[:, cols].mean(0), zf_tr.mean(0)
    m = CrossModalRidge("whole", alphas, n_inner, seed).fit(zm_tr[:, cols] - mx, zf_tr - my)
    return my + m.predict(zm_te[:, cols] - mx)


def comparator(zm_tr, zf_tr, zm_te, contra, alphas, n_inner, seed):
    """Per-ROI ridge with an intercept on standardised [own ROI, contralateral ROI, mean atrophy, PC1..PC5]."""
    mu = zm_tr.mean(0)
    _, _, vt = np.linalg.svd(zm_tr - mu, full_matrices=False)
    G_tr = np.column_stack([negative_mean(zm_tr), (zm_tr - mu) @ vt[:N_PC].T])
    G_te = np.column_stack([negative_mean(zm_te), (zm_te - mu) @ vt[:N_PC].T])
    splits = list(KFold(n_inner, shuffle=True, random_state=seed).split(zm_tr))
    out = np.empty((len(zm_te), zf_tr.shape[1]))
    for j in range(zf_tr.shape[1]):
        idx = [j] if contra[j] == j else [j, contra[j]]
        X_tr, X_te = np.column_stack([zm_tr[:, idx], G_tr]), np.column_stack([zm_te[:, idx], G_te])
        m, s = X_tr.mean(0), X_tr.std(0)
        X_tr, X_te, y = (X_tr - m) / s, (X_te - m) / s, zf_tr[:, j]
        solve = lambda X, t, a: np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ (t - t.mean()))
        mse = [sum(((y[b] - y[a_].mean() - X_tr[b] @ solve(X_tr[a_], y[a_], a)) ** 2).sum() for a_, b in splits)
               for a in alphas]
        a = alphas[int(np.argmin(mse))]
        out[:, j] = y.mean() + X_te @ solve(X_tr, y, a)
    return out


def crossfit_sigma(fit_predict, zm_tr, zf_tr, n_inner, seed):
    """Root-mean-square of cross-fitted training residuals (inner folds), as for the whole-brain model."""
    oof = np.empty_like(zf_tr)
    for a, b in KFold(n_inner, shuffle=True, random_state=seed).split(zm_tr):
        oof[b] = fit_predict(zm_tr[a], zf_tr[a], zm_tr[b])
    return np.sqrt(((zf_tr - oof) ** 2).mean(0))


def local_global(zm_tr, zf_tr, zm_te, alphas, n_inner, seed):
    """Own ROI plus global atrophy (mean atrophy and first principal component), as in m01."""
    g_tr, g_te = global_features(zm_tr, [zm_tr, zm_te])
    return LocalGlobalRidge(alphas, n_inner, seed, include_local=True).fit(zm_tr, g_tr, zf_tr).predict(zm_te, g_te)


def bootstrap_delta(ZF, P, pairs, n_boot, seed):
    """Median over ROIs of the difference in held-out R2 between two models, with a 95% CI from resampling
    participants (rows) with replacement; returns one row per pair."""
    rng = np.random.default_rng(seed)
    n = len(ZF)
    models = sorted({m for pr in pairs for m in pr})
    boot = {pr: np.empty(n_boot) for pr in pairs}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        y = ZF[idx]
        r = {m: r2(y, P[m][idx]) for m in models}
        for a, c in pairs:
            boot[(a, c)][b] = np.median(r[a] - r[c])
    rows = []
    for a, c in pairs:
        d = r2(ZF, P[a]) - r2(ZF, P[c])
        lo, hi = np.percentile(boot[(a, c)], [2.5, 97.5])
        rows.append({"model": a, "comparison": c, "median_delta_r2": float(np.median(d)), "CI_low": float(lo),
                     "CI_high": float(hi), "n_roi_model_better": int((d > 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = cli_config("m03: baselines and ablations.")
    set_seed(cfg["seed"])
    res_dir = ensure_dir(module_dir(cfg, "m03_dir"))
    log = get_logger("m03", res_dir / "m03_baselines_ablations.log")
    thr, alphas, n_inner = cfg["e1"]["r2_threshold"], cfg["ridge"]["alphas"], cfg["cv"]["n_inner"]

    df, roi = load_dataset(cfg), load_roi_table(cfg)
    rois = roi["roi"].tolist()
    smri, fdg = df[roi["smri_col"]].to_numpy(float), df[roi["fdg_col"]].to_numpy(float)
    group = df["group"].to_numpy()
    is_cn = group == "CN"
    folds = pd.read_csv(module_dir(cfg, "m01_dir") / cfg["outputs"]["folds"])
    fold = fold_of(folds, df["Subject_ID"], 0).to_numpy()
    n, R = len(df), len(rois)
    contra = contralateral(rois)
    mtl = np.array([lobe_of(r) == "Medial temporal" for r in rois])
    n_shuf = cfg["e1"]["n_shuffles"]
    log.info("%d participants, %d ROIs; %d medial temporal predictors: %s", n, R, mtl.sum(),
             ", ".join(np.array(rois)[mtl]))

    ZF = np.empty((n, R))
    keys = ["whole", "whole_icpt", "comparator", "no_mtl", "mtl_only"]
    lobes = [l for l in LOBES if any(lobe_of(r) == l for r in rois)]
    lobe_mask = {l: np.array([lobe_of(r) == l for r in rois]) for l in lobes}
    extra = ["local", "localglobal"] + [f"no_{l}" for l in lobes]
    P = {k: np.empty((n, R)) for k in keys + extra}
    D_alt = {m: np.empty((n, R)) for m in ("localglobal", "comparator")}
    P_stage = np.empty((n_shuf, n, R))
    for k in range(cfg["cv"]["n_outer"]):
        tr, te = fold != k, fold == k
        zm_tr, zf_tr, zm_te, ZF[te] = fold_zscores(cfg, df, smri, fdg, tr, te, is_cn)
        seed = cfg["seed"] + k
        P["whole"][te] = CrossModalRidge("whole", alphas, n_inner, seed).fit(zm_tr, zf_tr).predict(zm_te)
        P["whole_icpt"][te] = whole_icpt(zm_tr, zf_tr, zm_te, alphas, n_inner, seed)
        P["comparator"][te] = comparator(zm_tr, zf_tr, zm_te, contra, alphas, n_inner, seed)
        for name, cols in (("no_mtl", np.flatnonzero(~mtl)), ("mtl_only", np.flatnonzero(mtl))):
            m = CrossModalRidge("whole", alphas, n_inner, seed).fit(zm_tr[:, cols], zf_tr)
            P[name][te] = m.predict(zm_te[:, cols])
        P["local"][te] = CrossModalRidge("local", alphas, n_inner, seed).fit(zm_tr, zf_tr).predict(zm_te)
        P["localglobal"][te] = local_global(zm_tr, zf_tr, zm_te, alphas, n_inner, seed)
        for l in lobes:                          # grouped anatomical ablation: one lobe's predictors removed
            cols = np.flatnonzero(~lobe_mask[l])
            m = CrossModalRidge("whole", alphas, n_inner, seed).fit(zm_tr[:, cols], zf_tr)
            P[f"no_{l}"][te] = m.predict(zm_te[:, cols])
        alt = {"localglobal": lambda a, b, c: local_global(a, b, c, alphas, n_inner, seed),
               "comparator": lambda a, b, c: comparator(a, b, c, contra, alphas, n_inner, seed)}
        for name, fp in alt.items():             # decoupling from alternative models, scaled as in the main model
            sigma = crossfit_sigma(fp, zm_tr, zf_tr, n_inner, seed)
            D_alt[name][te] = (ZF[te] - P[name][te]) / sigma
        g_tr = group[tr]
        rng = np.random.default_rng(cfg["seed"] + 100 * k)
        for s in range(n_shuf):                 # re-pair participants within clinical stage only
            perm = np.arange(len(g_tr))
            for g in np.unique(g_tr):
                idx = np.flatnonzero(g_tr == g)
                perm[idx] = rng.permutation(idx)
            m = CrossModalRidge("whole", alphas, n_inner, seed).fit(zm_tr[perm], zf_tr)
            P_stage[s][te] = m.predict(zm_te)
        log.info("Fold %d done", k)

    R2 = {k: r2(ZF, P[k]) for k in keys}
    r2_stage = np.array([r2(ZF, P_stage[s]) for s in range(n_shuf)])
    R2["stage_shuffle"] = np.median(r2_stage, 0)
    out = {k: {"median_r2": float(np.median(v)), "n_pass": int((v >= thr).sum())} for k, v in R2.items()}
    out["stage_shuffle"]["median_r2_per_shuffle"] = np.median(r2_stage, 1).tolist()
    SL = {k: calibration_slope(ZF, P[k]) for k in keys}
    SL["stage_shuffle"] = np.median([calibration_slope(ZF, P_stage[s]) for s in range(n_shuf)], 0)
    for k in SL:
        out[k]["r2_IQR"] = np.percentile(R2[k], [25, 75]).tolist()
        out[k]["median_slope"] = float(np.median(SL[k]))
    out["wilcoxon_p"] = {"whole_icpt_vs_comparator": float(wilcoxon(R2["whole_icpt"], R2["comparator"]).pvalue),
                         "whole_vs_stage_shuffle": float(wilcoxon(R2["whole"], R2["stage_shuffle"]).pvalue),
                         "whole_vs_no_mtl": float(wilcoxon(R2["whole"], R2["no_mtl"]).pvalue)}
    out["whole_icpt_better_than_comparator"] = int((R2["whole_icpt"] > R2["comparator"]).sum())
    out["whole_better_than_stage_shuffle"] = int((R2["whole"] > R2["stage_shuffle"]).sum())
    out["whole_better_than_no_mtl"] = int((R2["whole"] > R2["no_mtl"]).sum())
    for k, v in out.items():
        log.info("%s: %s", k, v)
    # Whole-brain (intercept) versus the stronger comparator on all outer partitions
    rep_rows = []
    for rep in sorted(folds["repeat"].unique()):
        f_r = fold_of(folds, df["Subject_ID"], rep).to_numpy()
        Pw, Pc, Z = np.empty((n, R)), np.empty((n, R)), np.empty((n, R))
        for k in range(cfg["cv"]["n_outer"]):
            tr, te = f_r != k, f_r == k
            zm_tr, zf_tr, zm_te, Z[te] = fold_zscores(cfg, df, smri, fdg, tr, te, is_cn)
            Pw[te] = whole_icpt(zm_tr, zf_tr, zm_te, alphas, n_inner, cfg["seed"] + k)
            Pc[te] = comparator(zm_tr, zf_tr, zm_te, contra, alphas, n_inner, cfg["seed"] + k)
        rw, rc = r2(Z, Pw), r2(Z, Pc)
        rep_rows.append({"repeat": rep, "median_r2_whole_icpt": np.median(rw), "median_r2_comparator": np.median(rc),
                         "n_pass_whole_icpt": int((rw >= thr).sum()), "n_pass_comparator": int((rc >= thr).sum()),
                         "n_whole_better": int((rw > rc).sum())})
        log.info("Comparator, partition %d: %s", rep, rep_rows[-1])
    reps = pd.DataFrame(rep_rows)
    reps.to_csv(res_dir / "m03_comparator_partitions.csv", index=False)
    out["comparator_partitions"] = {c: [float(reps[c].min()), float(reps[c].max())] for c in reps.columns if c != "repeat"}
    out["comparator_partitions"]["mean_gain"] = float((reps["median_r2_whole_icpt"] - reps["median_r2_comparator"]).mean())
    log.info("Comparator over %d partitions (min, max): %s", len(reps), out["comparator_partitions"])
    pd.DataFrame({"roi": rois, **{f"r2_{k}": v for k, v in R2.items()}}).to_csv(res_dir / "m03_roi_r2.csv",
                                                                                index=False)


    # Participant-level bootstrap CIs for differences in median held-out R2
    pairs = [("whole", "local"), ("whole", "localglobal"), ("whole_icpt", "comparator"), ("whole", "no_mtl")]
    pairs += [("whole", f"no_{l}") for l in lobes]
    boot = bootstrap_delta(ZF, P, pairs, cfg["e4"]["n_boot"], cfg["seed"])
    boot.to_csv(res_dir / "m03_bootstrap_delta_r2.csv", index=False)
    log.info("Median delta R2 with participant-bootstrap 95%% CI (%d resamples):\n%s", cfg["e4"]["n_boot"],
             boot.round(4).to_string(index=False))

    # Grouped anatomical ablation: each lobe's predictors removed in turn
    lob = []
    for l in lobes:
        r_no = r2(ZF, P[f"no_{l}"])
        b = boot[(boot["model"] == "whole") & (boot["comparison"] == f"no_{l}")].iloc[0]
        lob.append({"lobe": l, "n_predictors_removed": int(lobe_mask[l].sum()), "median_r2_without": float(np.median(r_no)),
                    "n_pass_without": int((r_no >= thr).sum()), "median_delta_r2": b["median_delta_r2"],
                    "CI_low": b["CI_low"], "CI_high": b["CI_high"], "n_roi_full_better": int(b["n_roi_model_better"]),
                    "median_delta_r2_per_predictor": b["median_delta_r2"] / lobe_mask[l].sum()})
    lob = pd.DataFrame(lob).sort_values("median_delta_r2", ascending=False)
    lob.to_csv(res_dir / "m03_lobe_ablation.csv", index=False)
    log.info("Lobe ablation (full whole-brain model median R2 %.3f):\n%s", np.median(R2["whole"]),
             lob.round(4).to_string(index=False))
    out["lobe_ablation"] = lob.to_dict("records")
    out["bootstrap_delta_r2"] = boot.to_dict("records")

    # Decoupling from alternative models versus the whole-brain model (gate-passing ROIs)
    part = pd.read_csv(module_dir(cfg, "m01_dir") / cfg["outputs"]["m01_participants"])
    assert (part["Subject_ID"].to_numpy() == df["Subject_ID"].to_numpy()).all()
    gate = json.loads((module_dir(cfg, "m01_dir") / "e1_gate.json").read_text())
    passing = ~np.isin(rois, gate["flagged_rois"])
    D = {"whole": part[[f"d_{r}" for r in rois]].to_numpy(float), **D_alt}
    sel = np.isin(group, ["sMCI", "pMCI"])
    y = (group[sel] == "pMCI").astype(int)
    xdi = {m: negative_mean(Dm, np.flatnonzero(passing)) for m, Dm in D.items()}
    contrast, alt_rows = {}, []
    for m, Dm in D.items():
        diff, g, p = perm_contrast(Dm[sel][:, passing], y, cfg["e4"]["n_perm"], cfg["seed"])
        q = multipletests(p, method="fdr_bh")[1]
        contrast[m] = {"g": g, "sig": (q < cfg["e4"]["fdr_q"]) & (diff < 0)}
    for m in D:
        alt_rows.append({"model": m, "r_xdi_with_whole": float(np.corrcoef(xdi[m], xdi["whole"])[0, 1]),
                         "median_roi_r_d_with_whole": float(np.median([np.corrcoef(D[m][:, j], D["whole"][:, j])[0, 1]
                                                                        for j in np.flatnonzero(passing)])),
                         "n_sig_pmci_lower": int(contrast[m]["sig"].sum()),
                         "n_sig_shared_with_whole": int((contrast[m]["sig"] & contrast["whole"]["sig"]).sum()),
                         "r_g_with_whole": float(np.corrcoef(contrast[m]["g"], contrast["whole"]["g"])[0, 1]),
                         "xdi_median_sMCI": float(np.median(xdi[m][group == "sMCI"])),
                         "xdi_median_pMCI": float(np.median(xdi[m][group == "pMCI"]))})
    alt_tab = pd.DataFrame(alt_rows)
    alt_tab.to_csv(res_dir / "m03_alt_decoupling.csv", index=False)
    log.info("Decoupling from alternative models (%d gate-passing ROIs; pMCI < sMCI at FDR %.2f):\n%s",
             passing.sum(), cfg["e4"]["fdr_q"], alt_tab.round(3).to_string(index=False))
    out["alt_decoupling"] = alt_rows

    (res_dir / "m03_results.json").write_text(json.dumps(out, indent=2, default=float))
    log.info("Done.")


if __name__ == "__main__":
    main()
