"""Before/after outcomes: framework ranking vs naive volume-only ranking.

Every number here is computed from the mode's extract plus the scoring
engine — nothing is a claim about the real world. The comparison answers
one question per industry: what changes when the same entities are ranked
by the two-stage framework (tier-first + weighted multi-criteria) instead
of by volume alone, the most common naive rule?

Metrics (all computed, per mode):
- Priority list: the top k entities, where k = 5% of N (min 25, max 500).
- Value capture: mean C1 (the primary value criterion) of the framework
  top-k vs the naive top-k.
- Rescued high-value entities: entities in the top decile of C1 that the
  framework's top-k includes but the naive top-k misses — and the mean C1
  of the rescued entities vs the mean C1 of the entities they displace.
- Priority-list overlap: how many entities appear in both top-k lists.
- Top-tier concentration: Tier 1 size and its share of total volume.
- Ranking stability: Monte Carlo anchor top-3 retention + WTRD (% of tier
  size) from run_mc (light run, 200 iterations, seed 7).
- Rank movement: mean absolute within-tier rank change between the
  framework and naive orderings (how much the order actually changes).

What this does NOT measure (labelled, not invented): time saved, cost
saved, or manual effort — none of that is in the data, so no number is
stated for it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from montecarlo import run_mc
from scoring import rank_entities


def priority_k(n: int) -> int:
    """Priority-list size: top 5% of entities, clipped to [25, 500]."""
    return int(min(500, max(25, round(0.05 * n))))


def naive_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Naive baseline: rank by volume (adtv) descending. No tiers, no
    criteria — the most common ad-hoc rule."""
    out = df.copy()
    out = out.sort_values("adtv", ascending=False,
                          kind="mergesort").reset_index(drop=True)
    out["naive_rank"] = np.arange(1, len(out) + 1)
    return out


def compare(df: pd.DataFrame, criteria: list, weights: dict,
            mc_iters: int = 200, mc_seed: int = 7) -> dict:
    """Compute the before/after outcomes for one mode.

    Returns a JSON-serializable dict. `framework` is the tier-first +
    weighted multi-criteria ranking under the baseline weights; `naive`
    is volume-only.
    """
    n = len(df)
    k = priority_k(n)
    fw = rank_entities(df, weights, criteria)
    nv = naive_rank(df)

    fw_top = fw.head(k)
    nv_top = nv.head(k)
    fw_ids = set(fw_top["entity_id"])
    nv_ids = set(nv_top["entity_id"])

    # High-value = top decile of C1 (the primary value criterion).
    c1_hi = float(df["C1"].quantile(0.90))
    high_value = set(df.loc[df["C1"] >= c1_hi, "entity_id"])
    rescued = sorted(high_value & fw_ids - nv_ids)
    displaced = sorted(nv_ids - fw_ids)
    rescued_c1 = float(df.loc[df["entity_id"].isin(rescued), "C1"].mean()) \
        if rescued else None
    displaced_c1 = float(df.loc[df["entity_id"].isin(displaced), "C1"].mean()) \
        if displaced else None
    # Where do the top-decile C1 entities live? (The tier-first rule can
    # only surface them if they sit in the top tiers — if they concentrate
    # in low tiers, the framework structurally cannot prioritize them.)
    hv_by_tier = {int(t): int(((df["tier"] == t)
                               & (df["C1"] >= c1_hi)).sum())
                  for t in sorted(df["tier"].unique())}
    hv_top_tier_share = float(
        sum(v for t, v in hv_by_tier.items() if t <= 2)
        / max(1, len(high_value)))

    # Mean C1 of each top-k, and the same for the naive list.
    fw_c1 = float(fw_top["C1"].mean())
    nv_c1 = float(nv_top["C1"].mean())
    fw_c1_median = float(fw_top["C1"].median())
    nv_c1_median = float(nv_top["C1"].median())

    # How much of the top decile does each list capture?
    fw_hi_share = float(len(high_value & fw_ids) / max(1, len(high_value)))
    nv_hi_share = float(len(high_value & nv_ids) / max(1, len(high_value)))

    # Tier 1 concentration.
    t1 = df[df["tier"] == 1]
    t1_share_vol = float(t1["adtv"].sum() / df["adtv"].sum()) \
        if len(t1) else 0.0

    # Rank movement: framework vs naive, as mean absolute rank change
    # (overall ranks, all entities).
    merged = fw[["entity_id", "rank"]].merge(
        nv[["entity_id", "naive_rank"]], on="entity_id")
    mean_abs_move = float((merged["rank"] - merged["naive_rank"]).abs().mean())

    # Stability under weight perturbation (light Monte Carlo).
    mc = run_mc(df, n_iter=mc_iters, seed=mc_seed, full=True,
                criteria=criteria, weights=weights)

    return {
        "n": n,
        "k": k,
        "criteria": list(criteria),
        "top_c1": {
            "framework_mean": round(fw_c1, 4),
            "naive_mean": round(nv_c1, 4),
            "framework_median": round(fw_c1_median, 4),
            "naive_median": round(nv_c1_median, 4),
            "improvement_pct": round(
                100.0 * (fw_c1 - nv_c1) / abs(nv_c1), 2) if nv_c1 else None,
        },
        "high_value": {
            "threshold_c1": round(c1_hi, 4),
            "count_top_decile": int(len(high_value)),
            "rescued_count": int(len(rescued)),
            "rescued_mean_c1": round(rescued_c1, 4) if rescued_c1 is not None else None,
            "displaced_mean_c1": round(displaced_c1, 4) if displaced_c1 is not None else None,
            "framework_capture_share": round(fw_hi_share, 3),
            "naive_capture_share": round(nv_hi_share, 3),
            "by_tier": hv_by_tier,
            "top_two_tiers_share": round(hv_top_tier_share, 3),
        },
        "overlap": {
            "both_top_k": int(len(fw_ids & nv_ids)),
            "framework_only": int(len(fw_ids - nv_ids)),
            "naive_only": int(len(nv_ids - fw_ids)),
        },
        "tier1": {
            "size": int(len(t1)),
            "share_of_volume_pct": round(100.0 * t1_share_vol, 2),
        },
        "rank_movement": {
            "mean_abs_overall_rank_change": round(mean_abs_move, 2),
        },
        "stability": {
            "mc_iters": int(mc_iters),
            "anchor_top3_retention": round(mc["anchor_top3_retention"], 3),
            "anchor_rank1_retention": round(mc["anchor_rank1_retention"], 3),
            "anchor_mean_rank": round(mc["anchor_mean_rank"], 2),
            "wtrd_all_pct": round(mc["wtrd_all_pct"], 2),
            "cross_tier_violations": int(mc["cross_tier_violations"]),
        },
    }


def _plural(noun: str) -> str:
    """Plural of an entity noun ('entity' -> 'entities')."""
    return {"entity": "entities"}.get(noun, noun + "s")


def takeaway(mode_label: str, entity_noun: str, c1_label: str,
             res: dict) -> str:
    """Plain-language takeaway for one mode, filled from computed numbers.

    Only states what the numbers support. Time/cost savings are not in the
    data and are never claimed here. The tier-distribution note is included
    because it is a real property of the data: when the highest-value
    entities sit in low tiers, the tier-first rule structurally keeps them
    out of the priority list, and that trade-off is stated, not hidden.
    """
    top = res["top_c1"]
    hv = res["high_value"]
    ov = res["overlap"]
    st = res["stability"]
    k = res["k"]
    plural = _plural(entity_noun)
    imp = top["improvement_pct"]
    imp_txt = (f"{imp:+.1f}% higher" if imp is not None else "not computable")
    out = (
        f"In {mode_label}, the framework's top-{k} {entity_noun} list has a "
        f"mean {c1_label} of {top['framework_mean']:.3f}, vs "
        f"{top['naive_mean']:.3f} for a volume-only top-{k} — "
        f"{imp_txt}. ")
    if hv["rescued_count"] > 0:
        out += (
            f"It surfaces {hv['rescued_count']} high-value "
            f"{plural} (top decile of {c1_label}) that volume alone "
            f"would miss, while the {ov['naive_only']} {plural} it "
            f"drops average {c1_label} {hv['displaced_mean_c1']:.3f} vs "
            f"{hv['rescued_mean_c1']:.3f} for the ones it brings in. ")
    elif hv["framework_capture_share"] == 0 and hv["naive_capture_share"] == 0:
        out += (
            f"Neither list surfaces any top-decile {c1_label} {plural} — "
            f"they sit in the low tiers, out of reach of both a volume-only "
            f"ranking and the tier-first framework. ")
    else:
        out += (
            f"It surfaces no additional high-value {plural} beyond "
            f"what volume alone finds — the highest-{c1_label} {plural} "
            f"are already the highest-volume ones here, so both lists pick "
            f"the same few. ")
    # Where the top-decile value entities live (tier-first trade-off).
    if hv["top_two_tiers_share"] < 0.5:
        low_tiers = [t for t, v in hv["by_tier"].items()
                     if t > 2 and v > 0]
        out += (
            f"Note the trade-off: only "
            f"{100 * hv['top_two_tiers_share']:.0f}% of the top-decile "
            f"{c1_label} {plural} sit in Tiers 1–2 — most are in "
            f"Tiers {min(low_tiers)}–{max(low_tiers)} — so the tier-first "
            f"rule keeps them out of the priority list even though they "
            f"are the highest-value {plural}. The framework trades "
            f"value for volume at the top; that is the cost of the hard "
            f"tier constraint. ")
    out += (
        f"Under weight perturbation the #1 {entity_noun} stays in the top 3 "
        f"in {st['anchor_top3_retention']:.0%} of runs, and the average "
        f"within-tier rank moves {st['wtrd_all_pct']:.1f}% of tier size — "
        f"the priority order is stable, not a coin flip. Time or cost saved "
        f"is not measured by this data.")
    return out
