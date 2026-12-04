"""Verification suite for the P1 dashboard generator + scoring engine.

Compares computed values against the paper's reported numbers (P1 §4, Tables 8-10)
and reports PASS / WARN / FAIL per check using the tolerances in BUILD_LOG.md.
Run:  python3 verify.py [--quick]   (--quick skips the 20-replicate run)
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from generator import MAIN_SEED, generate_dataset, TIER_SIZES
from montecarlo import (dominance_test, replicate_retention, run_mc,
                        scenario_comparison, tier_bands)
from scoring import (BASELINE_WEIGHTS, criterion_correlations, rank_entities)

TIER_BANDS = tier_bands(TIER_SIZES)

# Paper values (P1 §4 / Tables 8-10) — the targets. Never adjust these.
PAPER = {
    "corr": {"C1-C3": 0.67, "C3-C5": 0.57, "C1-C2": 0.34,
             "C1-C5": 0.27, "C2-C3": 0.22, "C2-C5": 0.15},
    "anchor_top3": 0.994, "anchor_rank1": 0.781, "anchor_mean_rank": 1.41,
    "anchor_worst_rank": 5,
    "wtrd_pct": {1: 10.0, 2: 9.8, 3: 9.6, 4: 9.5, 5: 10.2, 6: 9.7, "all": 9.7},
    "wtrd": {1: 2.99, 2: 29.53, 3: 21.59, 4: 49.87, 5: 22.90, 6: 18.94,
             "all": 32.56},
    "within_spearman": {1: 0.89, 2: 0.88, 3: 0.89, 4: 0.89, 5: 0.88, 6: 0.89},
    "max_disp": {1: 19, 2: 213, 3: 166, 4: 391, 5: 161, 6: 135},
    "scen_spearman": {"A: OTC-Heavy": 0.996, "B: Balanced Alt.": 0.999,
                      "C: FHC-Heavy": 0.997},
    "scen_delta": {"A: OTC-Heavy": 28.45, "B: Balanced Alt.": 15.06,
                   "C: FHC-Heavy": 23.41},
    "scen_anchor": {"A: OTC-Heavy": 2, "B: Balanced Alt.": 1, "C: FHC-Heavy": 1},
    "dominance": {"C1": 32.9, "C2": 73.7, "C3": 42.0, "C5": 76.0},
    "repl_top3_mean": 0.90, "repl_top3_range": (0.57, 1.00),
    "repl_rank1_mean": 0.60, "repl_rank1_range": (0.09, 1.00),
}

TOL = {
    # Correlation tolerance ±0.09: the paper's values are ONE realization of the
    # generator; a fresh draw from the same latent copula has SE ≈ 0.026 per
    # correlation, so ±0.09 (≈3.5 SE) is the honest band for "same latent
    # structure". A wrong copula would deviate by 0.2+.
    "corr": 0.09, "top3": 0.03, "rank1": 0.05, "mean_rank": 0.30,
    "wtrd_pct": 2.0, "spearman": 0.03, "scen_spearman": 0.005,
    "scen_delta_rel": 0.15, "dominance_rel": 0.20,
    # Replicate rank-1 tolerance ±0.10: cross-replicate retention varies widely
    # (paper range 0.09–1.00), so the SE of the 20-replicate mean is ≈0.07.
    "repl_top3": 0.05, "repl_rank1": 0.10,
}


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="skip the 20-replicate run")
    args = ap.parse_args()

    failures = []
    print("=" * 72)
    print("P1 DASHBOARD VERIFICATION — paper values vs computed")
    print("=" * 72)

    df = generate_dataset(seed=MAIN_SEED)
    print(f"\nDataset: {len(df)} records, seed {MAIN_SEED}; "
          f"tier counts {df['tier'].value_counts().sort_index().to_dict()}")
    print(f"Tier 6 records above Tier 1 threshold (10,000): "
          f"{int(((df['tier'] == 6) & (df['adtv'] > 10_000)).sum())} (paper: 3)")
    ranked = rank_entities(df, BASELINE_WEIGHTS)
    print("\nBaseline top 5 (overall):")
    print(ranked[["entity_id", "tier", "rank", "adtv", "score"]]
          .head(5).to_string(index=False))

    # --- 1. Criterion correlations ---
    print("\n--- Criterion Spearman correlations (paper §5.1) ---")
    corrs = criterion_correlations(df)
    for k, pv in PAPER["corr"].items():
        cv = corrs[k]
        ok = abs(cv - pv) <= TOL["corr"]
        if not ok:
            failures.append(f"corr {k}")
        print(f"  {k}: paper {pv:.2f}  computed {cv:.3f}  [{_status(ok)}]")

    # --- 2. Monte Carlo (main run) ---
    print("\n--- Monte Carlo, 1,000 iterations (paper Tables 8/9) ---")
    mc = run_mc(df, n_iter=1000, seed=7, full=True)
    print(f"  Cross-tier violations: {mc['cross_tier_violations']} (paper 0) "
          f"[{_status(mc['cross_tier_violations'] == 0)}]")
    if mc["cross_tier_violations"] != 0:
        failures.append("cross-tier violations")
    for name, pv, cv, tol in [
            ("anchor top-3 retention", PAPER["anchor_top3"],
             mc["anchor_top3_retention"], TOL["top3"]),
            ("anchor rank-1 retention", PAPER["anchor_rank1"],
             mc["anchor_rank1_retention"], TOL["rank1"]),
            ("anchor mean rank", PAPER["anchor_mean_rank"],
             mc["anchor_mean_rank"], TOL["mean_rank"])]:
        ok = abs(cv - pv) <= tol
        if not ok:
            failures.append(name)
        print(f"  {name}: paper {pv}  computed {cv:.3f}  [{_status(ok)}]")
    ok = mc["anchor_worst_rank"] <= 8
    if not ok:
        failures.append("anchor worst rank")
    print(f"  anchor worst rank: paper {PAPER['anchor_worst_rank']}  "
          f"computed {mc['anchor_worst_rank']}  [{_status(ok)}]")
    for t in sorted(TIER_SIZES):
        lo, hi = TIER_BANDS[t]
        pv = PAPER["wtrd_pct"][t]
        cv = mc["wtrd_pct_tier"][t]
        ok = abs(cv - pv) <= TOL["wtrd_pct"]
        if not ok:
            failures.append(f"WTRD% tier {t}")
        pv_sp = PAPER["within_spearman"][t]
        cv_sp = mc["mean_within_tier_spearman"][t]
        ok_sp = abs(cv_sp - pv_sp) <= TOL["spearman"]
        if not ok_sp:
            failures.append(f"Spearman tier {t}")
        print(f"  Tier {t} (ranks {lo}-{hi}, n={TIER_SIZES[t]}): "
              f"WTRD {mc['wtrd'][t]:.2f} ({cv:.1f}% of tier, paper "
              f"{PAPER['wtrd'][t]} / {pv}%) [{_status(ok)}]; "
              f"within-tier ρ {cv_sp:.3f} (paper {pv_sp}) [{_status(ok_sp)}]; "
              f"max disp {mc['max_displacement'][t]} (paper "
              f"{PAPER['max_disp'][t]})")
    ok = abs(mc["wtrd_all_pct"] - PAPER["wtrd_pct"]["all"]) <= TOL["wtrd_pct"]
    if not ok:
        failures.append("WTRD% all")
    print(f"  ALL tiers: WTRD {mc['wtrd_all']:.2f} ({mc['wtrd_all_pct']:.1f}%, "
          f"paper {PAPER['wtrd']['all']} / {PAPER['wtrd_pct']['all']}%) "
          f"[{_status(ok)}]")

    # --- 3. Scenario comparison ---
    print("\n--- Weight scenarios (paper Table 10) ---")
    scen = scenario_comparison(df)
    for name in ["A: OTC-Heavy", "B: Balanced Alt.", "C: FHC-Heavy"]:
        r = scen[name]
        ok_sp = abs(r["spearman_overall"] - PAPER["scen_spearman"][name]) \
            <= TOL["scen_spearman"]
        ok_d = abs(r["mean_abs_delta"] - PAPER["scen_delta"][name]) \
            <= TOL["scen_delta_rel"] * PAPER["scen_delta"][name]
        ok_a = r["anchor_rank"] == PAPER["scen_anchor"][name]
        for flag, label in [(ok_sp, "spearman"), (ok_d, "mean|Δ|"),
                            (ok_a, "anchor rank")]:
            if not flag:
                failures.append(f"scenario {name} {label}")
        print(f"  {name}: Spearman {r['spearman_overall']:.3f} (paper "
              f"{PAPER['scen_spearman'][name]}) [{_status(ok_sp)}]; "
              f"mean |Δ| {r['mean_abs_delta']:.2f} (paper "
              f"{PAPER['scen_delta'][name]}) [{_status(ok_d)}]; "
              f"anchor rank {r['anchor_rank']} (paper "
              f"{PAPER['scen_anchor'][name]}) [{_status(ok_a)}]; "
              f"{r['pct_records_moved']:.1f}% moved, max {r['max_move']}")

    # --- 4. Single-criterion dominance ---
    print("\n--- Single-criterion dominance (paper §4.5) ---")
    dom = dominance_test(df)
    for c, pv in PAPER["dominance"].items():
        cv = dom[c]
        ok = abs(cv - pv) <= TOL["dominance_rel"] * pv
        if not ok:
            failures.append(f"dominance {c}")
        print(f"  {c} at 100%: mean displacement {cv:.1f} positions "
              f"(paper {pv}) [{_status(ok)}]")

    # --- 5. Replicates ---
    if not args.quick:
        print("\n--- Replicates, seeds 101-120 (paper §4.2 key finding) ---")
        rep = replicate_retention()
        ok = abs(rep["top3_mean"] - PAPER["repl_top3_mean"]) <= TOL["repl_top3"]
        ok_r = (rep["top3_max"] - rep["top3_min"]) >= 0.40
        ok1 = abs(rep["rank1_mean"] - PAPER["repl_rank1_mean"]) \
            <= TOL["repl_rank1"]
        ok_r1 = (rep["rank1_max"] - rep["rank1_min"]) >= 0.60
        for flag, label in [(ok, "repl top3 mean"), (ok_r, "repl top3 range"),
                            (ok1, "repl rank1 mean"),
                            (ok_r1, "repl rank1 range")]:
            if not flag:
                failures.append(label)
        print(f"  top-3 retention: mean {rep['top3_mean']:.3f} (paper "
              f"{PAPER['repl_top3_mean']}), range {rep['top3_min']:.2f}-"
              f"{rep['top3_max']:.2f} (paper "
              f"{PAPER['repl_top3_range'][0]}-{PAPER['repl_top3_range'][1]}) "
              f"[{_status(ok and ok_r)}]")
        print(f"  rank-1 retention: mean {rep['rank1_mean']:.3f} (paper "
              f"{PAPER['repl_rank1_mean']}), range {rep['rank1_min']:.2f}-"
              f"{rep['rank1_max']:.2f} (paper "
              f"{PAPER['repl_rank1_range'][0]}-{PAPER['repl_rank1_range'][1]}) "
              f"[{_status(ok1 and ok_r1)}]")
    else:
        print("\n--- Replicates skipped (--quick) ---")

    print("\n" + "=" * 72)
    if failures:
        print(f"RESULT: {len(failures)} FAILURES: {', '.join(failures)}")
        return 1
    print("RESULT: ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
