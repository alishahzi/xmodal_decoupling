# Developed by: Shahzad Ali
# Last modified: 2026-12-06

"""Stratified outer partitions shared by all experiments."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_folds(df: pd.DataFrame, n_splits: int, n_repeats: int, seed: int,
               stratify: str = "group") -> pd.DataFrame:
    """Return one row per participant and repeat with its outer test fold (0-based)."""
    rows = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        for fold, (_, test) in enumerate(skf.split(df, df[stratify])):
            rows.append(pd.DataFrame({"Subject_ID": df["Subject_ID"].iloc[test].values,
                                      "repeat": rep, "fold": fold}))
    return pd.concat(rows, ignore_index=True)


def fold_of(folds: pd.DataFrame, subject_ids: pd.Series, repeat: int = 0) -> pd.Series:
    """Outer test fold of each participant for one repeat, aligned with subject_ids."""
    f = folds[folds["repeat"] == repeat].set_index("Subject_ID")["fold"]
    return subject_ids.map(f)
