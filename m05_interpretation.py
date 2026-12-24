# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""m05: spatial interpretation of the cross-modal model; bootstrap stability of coupling coefficients and of group-level local and
remote contributions, ROI-wise decoupling differences between stages, ordered trend of XDI across stages, and the
association of the decomposition with CDR-SB, and the pMCI versus sMCI decoupling contrast adjusted for age, sex,
ADNI phase and site."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from xmodal.atlas import full_name, hemisphere_of, lobe_of
from xmodal.crossmodal import _coef_per_target
from xmodal.utils import cli_config, ensure_dir, get_logger, load_dataset, load_roi_table, module_dir, set_seed

STAGES = ["CN", "sMCI", "pMCI", "ADD"]
CONTRASTS = {"sMCI_vs_pMCI": ("sMCI", "pMCI"), "CN_vs_ADD": ("CN", "ADD")}
COVARIATES = ["age", "female", "education"]


def roi_label(roi: str) -> str:
    h = hemisphere_of(roi)
    return full_name(roi) + ("" if h == "M" else f" ({h})")


def bootstrap_coupling(ZM, ZF, lam, groups, n_boot, seed):
    """Full-sample coefficients and stage-mean contributions, with their bootstrap resamples.

    Contributions of sMRI ROI i to the expected FDG deviation of ROI j in stage g: B_ij * mean_g(zM_i)."""
    B = _coef_per_target(ZM, ZF, lam, local=False)
    means = {g: ZM[groups == g].mean(0) for g in STAGES}
    rng = np.random.default_rng(seed)
    R, n = ZM.shape[1], len(ZM)
    B_boot = np.empty((n_boot, R, R), np.float32)
    M_boot = {g: np.empty((n_boot, R)) for g in STAGES}
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        B_boot[b] = _coef_per_target(ZM[i], ZF[i], lam, local=False)
        for g in STAGES:
            sel = i[groups[i] == g]
            M_boot[g][b] = ZM[sel].mean(0)
    return B, means, B_boot, M_boot


def perm_contrast(D, y, n_perm, seed):
    """Mean difference (y = 1 minus y = 0) per column, Hedges' g and a two-sided permutation p-value."""
    pos, neg = D[y == 1], D[y == 0]
    diff = pos.mean(0) - neg.mean(0)
    n1, n0 = len(pos), len(neg)
    sp = np.sqrt(((n1 - 1) * pos.var(0, ddof=1) + (n0 - 1) * neg.var(0, ddof=1)) / (n1 + n0 - 2))
    g = diff / sp * (1 - 3 / (4 * (n1 + n0) - 9))
    rng = np.random.default_rng(seed)
    exceed = np.zeros(D.shape[1])
    for start in range(0, n_perm, 500):
        k = min(500, n_perm - start)
        L = np.array([rng.permutation(y) for _ in range(k)], float)
        null = L @ D / n1 - (1 - L) @ D / n0
        exceed += (np.abs(null) >= np.abs(diff)).sum(0)
    return diff, g, (1 + exceed) / (n_perm + 1)


def trend_test(df, col, n_perm, seed):
    """Coefficient of stage order (CN 0, sMCI 1, pMCI 2, ADD 3) on a standardised index, adjusted for age and sex,
    with a permutation p-value from shuffling stage labels."""
    y = (df[col] - df[col].mean()) / df[col].std(ddof=1)
    stage = df["group"].map({g: k for k, g in enumerate(STAGES)}).to_numpy(float)
    cov = df[["age", "female"]].to_numpy(float)

    def coef(s):
        X = np.column_stack([np.ones(len(s)), s, cov])
        return np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0][1]

    obs = coef(stage)
    rng = np.random.default_rng(seed)
    null = np.array([coef(rng.permutation(stage)) for _ in range(n_perm)])
    return {"beta_per_stage_SD": float(obs), "p_perm": float((1 + (np.abs(null) >= abs(obs)).sum()) / (n_perm + 1)),
            "median_by_stage": {g: float(df.loc[df["group"] == g, col].median()) for g in STAGES}}


def cdr_model(df, terms, label, model):
    """OLS of CDR-SB on standardised imaging terms and covariates, with HC3 standard errors."""
    d = df.dropna(subset=["cdr_sb"] + terms + COVARIATES).copy()
    for t in terms:
        d[t] = (d[t] - d[t].mean()) / d[t].std(ddof=1)
    X = sm.add_constant(d[terms + COVARIATES].astype(float))
    res = sm.OLS(d["cdr_sb"].astype(float), X).fit(cov_type="HC3")
    ci = res.conf_int()
    Xv = X.to_numpy()
    rows = [{"sample": label, "model": model, "n": int(len(d)), "term": t, "beta": float(res.params[t]),
             "CI_low": float(ci.loc[t, 0]), "CI_high": float(ci.loc[t, 1]), "p": float(res.pvalues[t]),
             "VIF": float(variance_inflation_factor(Xv, i + 1)), "R2": float(res.rsquared)}
            for i, t in enumerate(terms)]
    return rows


def adjusted_pmci_smci(cfg: dict, df: pd.DataFrame, rois: list[str], res_dir, log) -> dict:
    """pMCI versus sMCI decoupling per gate-passing ROI by OLS adjusted for age, sex, ADNI phase (field strength if not
    nested in phase) and site, with small sites pooled or all sites kept; FDR over ROIs. Sensitivity analyses: the same
    contrast additionally adjusted for baseline CDR-SB, and restricted to amyloid-positive MCI (unadjusted permutation
    test and site-pooled regression)."""
    group = df["group"].to_numpy()
    out = {}
    part = pd.read_csv(module_dir(cfg, "m01_dir") / cfg["outputs"]["m01_participants"])
    assert (part["Subject_ID"].to_numpy() == df["Subject_ID"].to_numpy()).all()
    gate = json.loads((module_dir(cfg, "m01_dir") / "e1_gate.json").read_text())
    passing = ~np.isin(rois, gate["flagged_rois"])
    sel = np.isin(group, ["sMCI", "pMCI"])
    d = df.loc[sel, ["age", "sex", "field_strength", "study", "site", "cdr_sb", "amyloid_status"]].copy()
    d["pmci"] = (group[sel] == "pMCI").astype(int)
    d["site"] = d["site"].astype(str)
    small = d["site"].map(d["site"].value_counts()) < cfg["data"]["min_site_n"]
    d["site_pooled"] = d["site"].where(~small, "pooled")
    nested = pd.crosstab(d["study"], d["field_strength"]).gt(0).sum(1).eq(1).all()
    log.info("Field strength nested within ADNI phase in MCI: %s (absorbed by the phase term)", nested)
    unadj = pd.read_csv(res_dir / "e4_roi_decoupling.csv")
    unadj = unadj[(unadj["contrast"] == "sMCI_vs_pMCI") & unadj["passes_gate"]].set_index("roi")
    unadj_sig = set(unadj.index[unadj["q_fdr"] < cfg["e4"]["fdr_q"]])
    terms = "age + C(sex) + C(study)" + ("" if nested else " + C(field_strength)")
    apos = (d["amyloid_status"] == "A+").to_numpy()
    variants = (("site_pooled", "site_pooled", "", None), ("site_all", "site", "", None),
                ("site_pooled_cdrsb", "site_pooled", " + cdr_sb", None), ("apos_site_pooled", "site_pooled", "", apos))
    for label, site, extra, keep in variants:
        rows = []
        dd = d if keep is None else d[keep]
        for j in np.flatnonzero(passing):
            dd = dd.assign(y=part.loc[sel, f"d_{rois[j]}"].to_numpy()[keep if keep is not None else slice(None)])
            f = smf.ols(f"y ~ pmci + {terms} + C({site}){extra}", dd.dropna(subset=["y"] + (["cdr_sb"] if extra else []))).fit()
            rows.append({"roi": rois[j], "lobe": lobe_of(rois[j]), "difference_adj": f.params["pmci"],
                         "CI_low": f.conf_int().loc["pmci", 0], "CI_high": f.conf_int().loc["pmci", 1],
                         "p": f.pvalues["pmci"]})
        adj = pd.DataFrame(rows)
        adj["q_fdr"] = multipletests(adj["p"], method="fdr_bh")[1]
        sig = adj["q_fdr"] < cfg["e4"]["fdr_q"]
        adj["sig_unadjusted"] = adj["roi"].isin(unadj_sig)
        adj.to_csv(res_dir / f"m05_pmci_smci_adjusted_{label}.csv", index=False)
        out[f"pmci_smci_adjusted_{label}"] = {
            "n": int(len(dd)), "n_pmci": int(dd["pmci"].sum()), "n_site_levels": int(dd[site].nunique()),
            "n_sig": int(sig.sum()),
            "n_sig_lower": int((sig & (adj["difference_adj"] < 0)).sum()),
            "n_sig_also_unadjusted": int((sig & adj["sig_unadjusted"]).sum()), "n_sig_unadjusted": len(unadj_sig),
            "sig_by_lobe": adj[sig].groupby("lobe").size().to_dict(),
            "sig_rois": adj.loc[sig, "roi"].tolist(),
            "largest": adj[sig].nsmallest(6, "difference_adj")[["roi", "difference_adj", "q_fdr"]].to_dict("records")}
        log.info("pMCI vs sMCI adjusted (%s): %s", label, out[f"pmci_smci_adjusted_{label}"])

    # Amyloid-positive MCI only: unadjusted permutation contrast as in the main analysis
    D = part.loc[sel, [f"d_{r}" for r in rois]].to_numpy(float)[apos][:, passing]
    diff, g, p = perm_contrast(D, d["pmci"].to_numpy()[apos], cfg["e4"]["n_perm"], cfg["seed"])
    q = multipletests(p, method="fdr_bh")[1]
    sig = (q < cfg["e4"]["fdr_q"]) & (diff < 0)
    names = np.array(rois)[passing]
    out["pmci_smci_unadjusted_apos"] = {
        "n": int(apos.sum()), "n_pmci": int(d["pmci"].to_numpy()[apos].sum()), "n_sig_lower": int(sig.sum()),
        "n_sig_also_unadjusted": int(np.isin(names[sig], list(unadj_sig)).sum()),
        "largest": [{"roi": names[k], "hedges_g": float(g[k]), "q_fdr": float(q[k])} for k in np.argsort(g)[:6]]}
    log.info("pMCI vs sMCI, amyloid-positive MCI, unadjusted: %s", out["pmci_smci_unadjusted_apos"])
    return out


def main() -> None:
    cfg = cli_config("m05: spatial interpretation; stability, stage differences and clinical severity.")
    set_seed(cfg["seed"])
    e4 = cfg["e4"]
    res_dir = ensure_dir(module_dir(cfg, "m05_dir"))
    log = get_logger("m05", res_dir / "m05_interpretation.log")

    df, roi = load_dataset(cfg), load_roi_table(cfg)
    rois, R = roi["roi"].tolist(), len(roi)
    m01 = module_dir(cfg, "m01_dir")
    part = pd.read_csv(m01 / cfg["outputs"]["m01_participants"])
    assert (part["Subject_ID"].to_numpy() == df["Subject_ID"].to_numpy()).all()
    gate = json.loads((m01 / "e1_gate.json").read_text())
    passing = ~np.isin(rois, gate["flagged_rois"])
    models = np.load(m01 / "m01_models.npz")
    lam = np.median(models["alpha_cohort_whole"], 0)
    log.info("Inputs: %d participants, %d ROIs (%d pass the gate); ridge penalty per FDG ROI = median over folds",
             len(df), R, passing.sum())

    ZM = part[[f"zM_{r}" for r in rois]].to_numpy()
    ZF = part[[f"zF_{r}" for r in rois]].to_numpy()
    Dw = part[[f"d_{r}" for r in rois]].to_numpy()
    groups = part["group"].to_numpy()

    # 1. Bootstrap stability of coefficients and of stage-level contributions (out-of-fold z-scores, all participants)
    B, means, B_boot, M_boot = bootstrap_coupling(ZM, ZF, lam, groups, e4["n_boot"], cfg["seed"])
    B_se = B_boot.std(0, ddof=1)
    off = ~np.eye(R, dtype=bool)
    stable_B = np.abs(B / B_se) >= e4["bsr"]
    log.info("Coefficients: %d of %d remote coefficients stable (|B/SE| >= %.2f); %d of %d local",
             (stable_B & off).sum(), off.sum(), e4["bsr"], np.diag(stable_B).sum(), R)

    contrib, edges = {}, []
    for g in STAGES:
        C = B * means[g][:, None]
        C_boot = B_boot * M_boot[g][:, :, None]
        C_se = C_boot.std(0, ddof=1)
        lo, hi = np.percentile(C_boot, [2.5, 97.5], axis=0)
        contrib[g] = {"C": C, "se": C_se, "stable": np.abs(C / C_se) >= e4["bsr"], "lo": lo, "hi": hi}
        tot_boot = C_boot.sum(1)                                        # expected deviation of each target
        rem_boot = (C_boot * off[None]).sum(1)
        contrib[g]["remote"], contrib[g]["remote_se"] = (C * off).sum(0), rem_boot.std(0, ddof=1)
        contrib[g]["local"], contrib[g]["total"] = np.diag(C), C.sum(0)
        contrib[g]["remote_frac"] = rem_boot[:, passing].sum(1) / tot_boot[:, passing].sum(1)
    A = contrib["ADD"]
    frac = float((A["remote"][passing]).sum() / A["total"][passing].sum())
    frac_ci = np.percentile(contrib["ADD"]["remote_frac"], [2.5, 97.5])
    log.info("ADD: remote share of the expected deviation summed over passing ROIs %.1f%% (bootstrap 95%% CI %.1f to %.1f)",
             100 * frac, 100 * frac_ci[0], 100 * frac_ci[1])

    src, tgt = np.nonzero(off)
    for g in STAGES:
        c = contrib[g]
        for i, j in zip(src, tgt):
            if c["stable"][i, j] and passing[j]:
                edges.append({"stage": g, "source": rois[i], "target": rois[j], "source_lobe": lobe_of(rois[i]),
                              "target_lobe": lobe_of(rois[j]), "beta": B[i, j], "beta_se": B_se[i, j],
                              "contribution": c["C"][i, j], "contribution_se": c["se"][i, j],
                              "CI_low": c["lo"][i, j], "CI_high": c["hi"][i, j]})
    edges = pd.DataFrame(edges)
    edges["abs"] = edges["contribution"].abs()
    edges = edges.sort_values(["stage", "abs"], ascending=[True, False]).drop(columns="abs")
    edges.to_csv(res_dir / "e4_stable_contributions.csv", index=False)

    ea = edges[edges["stage"] == "ADD"]
    neg = ea[ea["contribution"] < 0]
    top = ea.head(e4["n_top"])
    by_source = neg.groupby("source_lobe")["contribution"].sum().abs().sort_values(ascending=False)
    by_target = neg.groupby("target_lobe")["contribution"].sum().abs().sort_values(ascending=False)
    log.info("ADD: %d stable remote contributions to passing targets (%d negative)", len(ea), len(neg))
    log.info("Share of negative stable remote contribution by source lobe:\n%s",
             (by_source / by_source.sum()).round(3).to_string())
    log.info("by target lobe:\n%s", (by_target / by_target.sum()).round(3).to_string())
    log.info("Strongest %d stable remote contributions in ADD:\n%s", e4["n_top"],
             "\n".join(f"  {roi_label(r.source)} -> {roi_label(r.target)}: {r.contribution:+.3f} "
                       f"[{r.CI_low:+.3f}, {r.CI_high:+.3f}]" for r in top.itertuples()))

    target = pd.DataFrame({"roi": rois, "lobe": [lobe_of(r) for r in rois], "passes_gate": passing})
    for g in STAGES:
        c = contrib[g]
        target[f"expected_{g}"] = c["total"]
        target[f"local_{g}"] = c["local"]
        target[f"remote_{g}"] = c["remote"]
        target[f"remote_se_{g}"] = c["remote_se"]
        target[f"n_stable_sources_{g}"] = (c["stable"] & off).sum(0)
    target["remote_stable_ADD"] = np.abs(target["remote_ADD"] / target["remote_se_ADD"]) >= e4["bsr"]
    target.to_csv(res_dir / "e4_target_contributions.csv", index=False)

    # 2. ROI-wise decoupling differences between stages (ROIs passing the gate; BH-FDR)
    rows = []
    for name, (a, b) in CONTRASTS.items():
        sel = np.isin(groups, [a, b])
        y = (groups[sel] == b).astype(int)
        diff, hg, p = perm_contrast(Dw[sel], y, e4["n_perm"], cfg["seed"])
        q = np.full(R, np.nan)
        q[passing] = multipletests(p[passing], method="fdr_bh")[1]
        for j in range(R):
            rows.append({"contrast": name, "roi": rois[j], "lobe": lobe_of(rois[j]), "passes_gate": passing[j],
                         f"mean_{a}": Dw[sel][y == 0, j].mean(), f"mean_{b}": Dw[sel][y == 1, j].mean(),
                         "difference": diff[j], "hedges_g": hg[j], "p_perm": p[j], "q_fdr": q[j]})
        sig = passing & (q < e4["fdr_q"])
        lower = sig & (diff < 0)
        log.info("%s decoupling: %d of %d passing ROIs differ at FDR %.2f (%d lower in %s); largest: %s",
                 name, sig.sum(), passing.sum(), e4["fdr_q"], lower.sum(), b,
                 ", ".join(f"{roi_label(rois[j])} g = {hg[j]:.2f}" for j in np.argsort(hg)[:5] if passing[j]))
    roi_tab = pd.DataFrame(rows)
    roi_tab.to_csv(res_dir / "e4_roi_decoupling.csv", index=False)

    # 3. Ordered trend across stages; 4. CDR-SB
    d = df[["Subject_ID", "group", "age", "sex", "education", "cdr_sb", "amyloid_status"]].copy()
    d["female"] = (d["sex"] == "F").astype(int)
    d = pd.concat([d, part[["A", "H", "H_P", "H_coupled", "XDI", "XDI_P"]]], axis=1)
    cont = d[d["group"].isin(STAGES)]
    trends = {c: trend_test(cont, c, e4["n_perm"], cfg["seed"]) for c in ("A", "H", "H_coupled", "XDI", "XDI_P")}
    for c, t in trends.items():
        log.info("Trend %s: %.3f SD per stage, permutation p = %.3g; medians %s", c, t["beta_per_stage_SD"],
                 t["p_perm"], ", ".join(f"{g} {v:.2f}" for g, v in t["median_by_stage"].items()))

    cdr = []
    samples = {"all": d, "MCI": d[d["group"].isin(["sMCI", "pMCI", "MCI_lt36"])],
               "MCI_Apos": d[d["group"].isin(["sMCI", "pMCI", "MCI_lt36"]) & (d["amyloid_status"] == "A+")]}
    for label, s in samples.items():
        cdr += cdr_model(s, ["A", "H"], label, "measured FDG")
        cdr += cdr_model(s, ["A", "H", "XDI"], label, "burden-adjusted (pre-specified)")
        cdr += cdr_model(s, ["A", "H_P"], label, "measured FDG, meta-ROI")
        cdr += cdr_model(s, ["A", "H_P", "XDI_P"], label, "burden-adjusted, meta-ROI")
        cdr += cdr_model(s, ["A", "H_coupled", "XDI"], label, "decomposition")
        cdr += cdr_model(s, ["A", "H_coupled", "XDI_P"], label, "decomposition, meta-ROI")
    cdr = pd.DataFrame(cdr)
    cdr.to_csv(res_dir / "e4_cdrsb.csv", index=False)
    log.info("CDR-SB associations (points per SD):\n%s",
             cdr[["sample", "model", "n", "term", "beta", "CI_low", "CI_high", "p", "VIF"]].round(4).to_string(index=False))

    np.savez_compressed(res_dir / "e4_bootstrap.npz", rois=np.array(rois), lam=lam, B=B, B_se=B_se,
                        **{f"C_{g}": contrib[g]["C"] for g in STAGES}, **{f"C_se_{g}": contrib[g]["se"] for g in STAGES})
    results = {"n_boot": e4["n_boot"], "bsr": e4["bsr"], "n_roi_passing": int(passing.sum()),
               "n_remote_coef_stable": int((stable_B & off).sum()), "n_local_coef_stable": int(np.diag(stable_B).sum()),
               "ADD_remote_fraction": frac, "ADD_remote_fraction_CI": frac_ci.tolist(),
               "ADD_n_stable_remote_contributions": int(len(ea)), "ADD_n_negative": int(len(neg)),
               "ADD_negative_share_by_source_lobe": (by_source / by_source.sum()).to_dict(),
               "ADD_negative_share_by_target_lobe": (by_target / by_target.sum()).to_dict(),
               "roi_contrasts": {n: {"n_sig": int(((roi_tab["contrast"] == n) & (roi_tab["q_fdr"] < e4["fdr_q"])).sum()),
                                     "n_sig_lower": int(((roi_tab["contrast"] == n) & (roi_tab["q_fdr"] < e4["fdr_q"])
                                                         & (roi_tab["difference"] < 0)).sum())} for n in CONTRASTS},
               "trends": trends}
    (res_dir / "e4_results.json").write_text(json.dumps(results, indent=2))
    adjusted = adjusted_pmci_smci(cfg, df, rois, res_dir, log)
    (res_dir / "m05_pmci_smci_adjusted.json").write_text(json.dumps(adjusted, indent=2, default=float))
    log.info("Done.")


if __name__ == "__main__":
    main()
