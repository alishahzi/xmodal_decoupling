# Developed by: Shahzad Ali
# Last modified: 2026-12-08

"""Fold-safe preprocessing shared by the analysis modules: ComBat and CN-normative z-scores for one outer fold."""
from __future__ import annotations


from xmodal.harmonize import Combat
from xmodal.normative import NormativeModel


def fold_zscores(cfg, df, smri, fdg, tr, te, is_cn, combat=("smri", "fdg")):
    """ComBat fitted on the training participants and normative z-scores from the training CN, for one fold.

    Returns sMRI and FDG z-scores of the training participants and of the test participants (rows in the order
    of the boolean masks tr and te). combat names the modalities to harmonise (sensitivity analyses may skip
    one or both); is_cn marks the normative reference participants.
    """
    cb, nc = cfg["combat"], cfg["normative"]
    d_tr, d_te = df[tr], df[te]
    trcn = tr & is_cn
    Xm, Xf = smri.astype(float).copy(), fdg.astype(float).copy()
    for name, X, batch in (("smri", Xm, cb["smri_batch"]), ("fdg", Xf, cb["fdg_batch"])):
        if name in combat:
            c = Combat(batch, cb["covariates"]).fit(X[tr], d_tr)
            X[tr], X[te] = c.transform(X[tr], d_tr), c.transform(X[te], d_te)
    nm = NormativeModel(nc["smri_covariates"]).fit(Xm[trcn], df[trcn])
    nf = NormativeModel(nc["fdg_covariates"]).fit(Xf[trcn], df[trcn])
    return (nm.transform(Xm[tr], d_tr), nf.transform(Xf[tr], d_tr),
            nm.transform(Xm[te], d_te), nf.transform(Xf[te], d_te))
