"""Scoring engine for the P1 two-stage entity prioritization framework.

Paper §3.2–3.4, §3.9:
- Composite score S = Σ wᵢ·Cᵢ, where Cᵢ is the "normalized rank score" for
  criterion i. The paper does not give the normalization formula (§3.4 eq. 2 is
  an open content gap), so this is a CALIBRATION CHOICE (see BUILD_LOG.md):
  dataset-wide ranks (1 = best) normalized to [0, 1] via
  score = 1 − (rank − 1)/(N − 1). Higher = better for all four active criteria.
- Final ranking: tier ascending (hard constraint), then S descending within tier;
  tiebreaker ADTV descending (the paper's tiebreaker uses committed/addressable/
  historical volume; ADTV is the only volume in the synthetic data).
- C4 (Operational Compliance) is NOT generated and is excluded; the four active
  criteria are re-normalized so weights sum to 1.0 (paper Table 7 note).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CRITERIA = ["C1", "C2", "C3", "C5"]  # synthetic mode: C4 not generated
CRITERIA_5 = ["C1", "C2", "C3", "C4", "C5"]  # real-data mode: C4 populated

# Paper Table 7/8: baseline weights over the 4 active criteria (renormalized).
# Exact fractions 4/9, 2/9, 2/9, 1/9 (paper prints rounded 44.4/22.2/22.2/11.1).
BASELINE_WEIGHTS = {"C1": 4 / 9, "C2": 2 / 9, "C3": 2 / 9, "C5": 1 / 9}

# Implied 5-criterion weights (paper Table 13: w2 = w3 = 0.20; ordinal scheme
# Highest / Second Highest / Third Highest). Used in real-data mode only,
# where C4 is populated (1 - cancellation rate).
BASELINE_WEIGHTS_5 = {"C1": 0.40, "C2": 0.20, "C3": 0.20, "C4": 0.10,
                      "C5": 0.10}

# Paper Table 8 (weight scenarios), columns C1/C2/C3/C5.
SCENARIOS = {
    "Baseline": {"C1": 0.444, "C2": 0.222, "C3": 0.222, "C5": 0.111},
    "A: OTC-Heavy": {"C1": 0.17, "C2": 0.44, "C3": 0.26, "C5": 0.13},
    "B: Balanced Alt.": {"C1": 0.26, "C2": 0.29, "C3": 0.29, "C5": 0.16},
    "C: FHC-Heavy": {"C1": 0.14, "C2": 0.21, "C3": 0.55, "C5": 0.10},
}

# 5-criterion scenario analogues for real-data mode: the paper's 4-criterion
# scenario weights, rescaled to 90%, with C4 at its baseline 10% share.
# (Documented mapping choice; the paper's scenarios are 4-criterion.)
SCENARIOS_5 = {
    "Baseline": dict(BASELINE_WEIGHTS_5),
    "A: OTC-Heavy": {"C1": 0.153, "C2": 0.396, "C3": 0.234, "C4": 0.10,
                     "C5": 0.117},
    "B: Balanced Alt.": {"C1": 0.234, "C2": 0.261, "C3": 0.261, "C4": 0.10,
                         "C5": 0.144},
    "C: FHC-Heavy": {"C1": 0.126, "C2": 0.189, "C3": 0.495, "C4": 0.10,
                     "C5": 0.09},
}


def weights_for(criteria: list) -> dict:
    """Baseline weights renormalized over the active criterion subset.

    The paper's 5-criterion baseline is C1 0.40 / C2 0.20 / C3 0.20 /
    C4 0.10 / C5 0.10 (Highest / Second Highest / Third Highest). When a
    dataset cannot populate a criterion, drop it and renormalize the rest
    so the weights still sum to 1.0 — the ordinal scheme is preserved.
    """
    total = sum(BASELINE_WEIGHTS_5[c] for c in criteria)
    return {c: BASELINE_WEIGHTS_5[c] / total for c in criteria}


def scenarios_for(criteria: list) -> dict:
    """Scenario weights renormalized over the active criterion subset."""
    out = {}
    for name, w in SCENARIOS_5.items():
        total = sum(w[c] for c in criteria)
        out[name] = {c: w[c] / total for c in criteria}
    return out


def rank_scores(df: pd.DataFrame,
                criteria: list = None) -> pd.DataFrame:
    """Dataset-wide normalized rank scores per criterion (1 = best -> score 1.0).

    Returns a DataFrame with columns score_<criterion>.
    """
    if criteria is None:
        criteria = CRITERIA
    n = len(df)
    out = pd.DataFrame(index=df.index)
    for c in criteria:
        # Higher criterion value = better -> rank 1. Missing values (NaN)
        # default to the worst rank (paper §3.9 missing-data rule: maximum
        # rank value / last place within the tier band).
        r = df[c].rank(method="average", ascending=False, na_option="bottom")
        out[f"score_{c}"] = 1.0 - (r - 1) / (n - 1)
    return out


def composite_score(df: pd.DataFrame, weights: dict,
                    criteria: list = None) -> pd.Series:
    """Weighted composite S = Σ wᵢ·scoreᵢ over the active criteria."""
    if criteria is None:
        criteria = CRITERIA
    scores = rank_scores(df, criteria)
    s = pd.Series(0.0, index=df.index)
    for c in criteria:
        s = s + weights[c] * scores[f"score_{c}"]
    return s


def rank_entities(df: pd.DataFrame, weights: dict,
                  criteria: list = None) -> pd.DataFrame:
    """Rank all entities under a weight vector.

    Returns a copy of df with columns: score (composite S), rank (overall 1..N),
    within_tier_rank. Sorting: tier ascending, S descending, ADTV descending.
    The tier-first sort is the hard constraint: no weight vector can move an
    entity across tiers.
    """
    if criteria is None:
        criteria = CRITERIA
    out = df.copy()
    out["score"] = composite_score(df, weights, criteria)
    out = out.sort_values(
        ["tier", "score", "adtv"], ascending=[True, False, False],
        kind="mergesort").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["within_tier_rank"] = out.groupby("tier").cumcount() + 1
    return out


def spearman_corr(df: pd.DataFrame, a: str, b: str) -> float:
    """Spearman correlation between two criterion value columns."""
    sub = df[[a, b]].dropna()
    return float(spearmanr(sub[a], sub[b]).statistic)


def criterion_correlations(df: pd.DataFrame,
                           criteria: list = None) -> dict:
    """All pairwise Spearman correlations among the active criteria."""
    if criteria is None:
        criteria = CRITERIA
    pairs = [(criteria[i], criteria[j])
             for i in range(len(criteria))
             for j in range(i + 1, len(criteria))]
    return {f"{a}-{b}": spearman_corr(df, a, b) for a, b in pairs}
