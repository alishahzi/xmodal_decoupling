# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m03: baselines and ablations of the held-out prediction. (1) Whole-brain ridge against a stronger MRI baseline (own ROI,
contralateral ROI, mean atrophy and five principal components of the sMRI deviations), both with an intercept, on the
first and on all ten outer partitions; (2) ablation of the medial temporal predictors (whole-brain models without them
and with them only); (3) a shuffled-correspondence control that re-pairs sMRI and FDG only within clinical stage."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from xmodal.atlas import lobe_of
from xmodal.crossmodal import CrossModalRidge, negative_mean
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
    P = {k: np.empty((n, R)) for k in keys}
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

    (res_dir / "m03_results.json").write_text(json.dumps(out, indent=2, default=float))
    log.info("Done.")


if __name__ == "__main__":
    main()
