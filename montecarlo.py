"""Monte Carlo validation engine for the P1 framework (paper §4.1–4.5).

- Weight vectors drawn uniformly from the simplex over the active criteria
  (Dirichlet(1,...,1)), weights sum to 1.0 (paper Table 7).
- Rank scores are fixed per dataset (they depend only on criterion values), so
  each iteration is a fast numpy weighted sum + within-tier argsort.
- The tier-first sort is the hard constraint: cross-tier violations are
  structurally impossible; the engine verifies the rank bands every iteration
  and reports the count (paper: 0 in all 1,000 iterations).
- Parameterized by criteria + weights so both modes work: synthetic mode uses
  the 4 active criteria (C4 excluded); real-data mode uses all 5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from generator import generate_dataset, TIER_SIZES
from scoring import CRITERIA, BASELINE_WEIGHTS, SCENARIOS, rank_scores


def tier_bands(tier_sizes: dict) -> dict:
    """Overall rank band (lo, hi) per tier, from tier sizes in tier order."""
    bands, lo = {}, 1
    for t in sorted(tier_sizes):
        hi = lo + tier_sizes[t] - 1
        bands[t] = (lo, hi)
        lo = hi + 1
    return bands


def _score_matrix(df: pd.DataFrame, criteria: list) -> np.ndarray:
    """N x k matrix of normalized rank scores, columns in criteria order."""
    scores = rank_scores(df, criteria)
    return np.column_stack([scores[f"score_{c}"].to_numpy()
                            for c in criteria])


def _within_tier_ranks(tiers: np.ndarray, s: np.ndarray,
                       tier_list: list) -> np.ndarray:
    """Within-tier rank (1 = best) of each entity under composite scores s."""
    out = np.empty(len(s), dtype=int)
    for t in tier_list:
        idx = np.where(tiers == t)[0]
        order = idx[np.argsort(-s[idx], kind="mergesort")]
        out[order] = np.arange(1, len(idx) + 1)
    return out


def _overall_rank(tiers: np.ndarray, within: np.ndarray,
                  bands: dict) -> np.ndarray:
    """Overall rank (1..N) from tier + within-tier rank (tier-first order)."""
    out = np.empty(len(tiers), dtype=int)
    for t, (lo, _hi) in bands.items():
        mask = tiers == t
        out[mask] = lo + within[mask] - 1
    return out


def _setup(df: pd.DataFrame, criteria: list, weights: dict):
    """Shared setup: tiers, score matrix, baseline ranks, anchor index."""
    tier_list = sorted(df["tier"].unique().tolist())
    tier_sizes = {t: int((df["tier"] == t).sum()) for t in tier_list}
    bands = tier_bands(tier_sizes)
    tiers = df["tier"].to_numpy()
    X = _score_matrix(df, criteria)
    w0 = np.array([weights[c] for c in criteria])
    s0 = X @ w0
    base_within = _within_tier_ranks(tiers, s0, tier_list)
    base_overall = _overall_rank(tiers, base_within, bands)
    anchor_idx = int(np.argmin(base_overall))  # baseline rank 1
    return tiers, tier_list, tier_sizes, bands, X, base_within, base_overall, \
        anchor_idx


def run_mc(df: pd.DataFrame, n_iter: int = 1000, seed: int = 7,
           full: bool = True, criteria: list = None,
           weights: dict = None) -> dict:
    """Run the Monte Carlo weight-perturbation validation.

    Returns metrics mirroring paper Tables 8/9: cross-tier violations, anchor
    (baseline #1 overall) retention, WTRD per tier, mean within-tier Spearman
    per tier, max displacement per tier. With full=False only the anchor
    retention is tracked (fast path for the 20 replicate datasets).
    """
    if criteria is None:
        criteria = CRITERIA
    if weights is None:
        weights = BASELINE_WEIGHTS
    tiers, tier_list, tier_sizes, bands, X, base_within, base_overall, \
        anchor_idx = _setup(df, criteria, weights)
    k = len(criteria)

    rng = np.random.default_rng(seed)
    weight_vecs = rng.dirichlet(np.ones(k), size=n_iter)

    anchor_ranks = np.empty(n_iter, dtype=int)
    violations = 0
    if full:
        disp_sum = {t: np.zeros(tier_sizes[t]) for t in tier_list}
        spear_sum = {t: 0.0 for t in tier_list}
        max_disp = {t: 0 for t in tier_list}

    for i in range(n_iter):
        s = X @ weight_vecs[i]
        within = _within_tier_ranks(tiers, s, tier_list)
        overall = _overall_rank(tiers, within, bands)
        anchor_ranks[i] = overall[anchor_idx]
        # Verify rank bands (structural check — must be 0 violations).
        for t in tier_list:
            lo, hi = bands[t]
            r = overall[tiers == t]
            if r.min() != lo or r.max() != hi:
                violations += 1
        if full:
            for t in tier_list:
                mask = tiers == t
                d = np.abs(within[mask] - base_within[mask])
                disp_sum[t] += d
                max_disp[t] = max(max_disp[t], int(d.max()))
                spear_sum[t] += float(
                    spearmanr(base_within[mask], within[mask]).statistic)

    out = {
        "n_iter": n_iter,
        "cross_tier_violations": violations,
        "anchor_top3_retention": float((anchor_ranks <= 3).mean()),
        "anchor_rank1_retention": float((anchor_ranks == 1).mean()),
        "anchor_mean_rank": float(anchor_ranks.mean()),
        "anchor_worst_rank": int(anchor_ranks.max()),
    }
    if full:
        out["wtrd"] = {t: float(disp_sum[t].mean() / n_iter)
                       for t in tier_list}
        out["wtrd_pct_tier"] = {t: 100.0 * out["wtrd"][t] / tier_sizes[t]
                                for t in tier_list}
        out["mean_within_tier_spearman"] = {
            t: spear_sum[t] / n_iter for t in tier_list}
        out["max_displacement"] = max_disp
        # Overall WTRD as a % of tier size: size-weighted mean of the per-tier
        # percentages (the paper's Table 9 "All" row convention).
        out["wtrd_all"] = float(
            np.concatenate([disp_sum[t] for t in tier_list]).mean() / n_iter)
        out["wtrd_all_pct"] = float(np.average(
            [out["wtrd_pct_tier"][t] for t in tier_list],
            weights=[tier_sizes[t] for t in tier_list]))
    return out


def scenario_comparison(df: pd.DataFrame, scenarios: dict = None,
                        criteria: list = None) -> dict:
    """Paper §4.4 / Table 10: baseline vs systematic weight scenarios.

    Mean |Δ| = mean absolute within-tier rank change vs baseline (all records);
    Spearman = correlation of the OVERALL ranking vs baseline over all records;
    anchor rank = overall rank of the baseline #1 entity under each scenario.
    """
    if criteria is None:
        criteria = CRITERIA
    if scenarios is None:
        scenarios = SCENARIOS
    tiers, tier_list, tier_sizes, bands, X, base_within, base_overall, \
        anchor_idx = _setup(
            df, criteria,
            {c: scenarios["Baseline"][c] for c in criteria})

    results = {}
    for name, w in scenarios.items():
        if name == "Baseline":
            continue
        wv = np.array([w[c] for c in criteria])
        within = _within_tier_ranks(tiers, X @ wv, tier_list)
        overall = _overall_rank(tiers, within, bands)
        results[name] = {
            "mean_abs_delta": float(np.abs(within - base_within).mean()),
            "spearman_overall": float(spearmanr(base_overall, overall).statistic),
            "anchor_rank": int(overall[anchor_idx]),
            "pct_records_moved": float((within != base_within).mean() * 100),
            "max_move": int(np.abs(within - base_within).max()),
        }
    return results


def dominance_test(df: pd.DataFrame, criteria: list = None,
                   weights: dict = None) -> dict:
    """Paper §4.5: each criterion alone at 100% weight.

    Returns mean within-tier displacement vs baseline per criterion.
    """
    if criteria is None:
        criteria = CRITERIA
    if weights is None:
        weights = BASELINE_WEIGHTS
    tiers, tier_list, tier_sizes, bands, X, base_within, base_overall, \
        anchor_idx = _setup(df, criteria, weights)
    out = {}
    for j, c in enumerate(criteria):
        wv = np.zeros(len(criteria))
        wv[j] = 1.0
        within = _within_tier_ranks(tiers, X @ wv, tier_list)
        out[c] = float(np.abs(within - base_within).mean())
    return out


def replicate_retention(seeds=range(101, 121), n_iter: int = 1000) -> dict:
    """Paper §4.2 key finding: anchor retention across 20 replicate datasets.

    Returns per-seed top-3 / rank-1 retention plus the mean and range.
    Uses the light MC path (anchor tracking only). Synthetic mode only.
    """
    top3, rank1 = [], []
    for seed in seeds:
        df = generate_dataset(seed=int(seed))
        m = run_mc(df, n_iter=n_iter, seed=1000 + int(seed), full=False)
        top3.append(m["anchor_top3_retention"])
        rank1.append(m["anchor_rank1_retention"])
    return {
        "top3": top3,
        "rank1": rank1,
        "top3_mean": float(np.mean(top3)),
        "top3_min": float(np.min(top3)),
        "top3_max": float(np.max(top3)),
        "rank1_mean": float(np.mean(rank1)),
        "rank1_min": float(np.min(rank1)),
        "rank1_max": float(np.max(rank1)),
    }
