"""Precompute the before/after outcomes for every mode.

For each mode (synthetic + all real-data industries): load the extract,
run outcomes.compare (framework vs naive volume-only ranking + a light
200-iteration Monte Carlo for stability), and write
data/outcomes_summary.json with the per-mode results, the plain-language
takeaways, and the cross-industry comparison table the Outcomes tab
renders. Re-run after any extract changes.

Run: python3 compute_outcomes.py
"""
from __future__ import annotations

import json
from pathlib import Path

from generator import MAIN_SEED, generate_dataset
from industries import MODES
from outcomes import compare, takeaway
from scoring import BASELINE_WEIGHTS, CRITERIA

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "data" / "outcomes_summary.json"

MC_ITERS = 200


def main() -> None:
    summary = {"modes": {}, "cross_industry": []}

    # Synthetic (paper) mode — the reference.
    df = generate_dataset(seed=MAIN_SEED)
    res = compare(df, CRITERIA, BASELINE_WEIGHTS, mc_iters=MC_ITERS)
    res["label"] = "Synthetic (paper)"
    res["entity_noun"] = "entity"
    res["takeaway"] = takeaway("synthetic validation", "entity",
                               "C1 (cost effectiveness)", res)
    summary["modes"]["synthetic"] = res
    print(f"synthetic: n={res['n']:,}, top-k C1 fw={res['top_c1']['framework_mean']:.3f} "
          f"vs naive={res['top_c1']['naive_mean']:.3f}, "
          f"rescued={res['high_value']['rescued_count']}")

    for mode in MODES:
        key = mode["key"]
        try:
            mdf = mode["loader"]()
        except FileNotFoundError:
            print(f"{key}: extract missing — skipped")
            continue
        res = compare(mdf, mode["criteria"], mode["weights"],
                      mc_iters=MC_ITERS)
        res["label"] = mode["label"]
        res["entity_noun"] = mode["entity_noun"]
        c1_label = mode["labels"]["C1"].split("·", 1)[1].strip() \
            if "·" in mode["labels"]["C1"] else "C1"
        res["takeaway"] = takeaway(mode["label"], mode["entity_noun"],
                                   c1_label, res)
        summary["modes"][key] = res
        print(f"{key}: n={res['n']:,}, top-k C1 fw={res['top_c1']['framework_mean']:.3f} "
              f"vs naive={res['top_c1']['naive_mean']:.3f}, "
              f"rescued={res['high_value']['rescued_count']}")

    # Cross-industry comparison table (real-data modes only; synthetic is
    # the validation reference, not an industry).
    for key, res in summary["modes"].items():
        if key == "synthetic":
            continue
        summary["cross_industry"].append({
            "Industry": res["label"].replace("Real data — ", ""),
            "Entities": res["n"],
            "Priority list (k)": res["k"],
            "Framework top-k mean C1": res["top_c1"]["framework_mean"],
            "Volume-only top-k mean C1": res["top_c1"]["naive_mean"],
            "Improvement (%)": res["top_c1"]["improvement_pct"],
            "High-value rescued": res["high_value"]["rescued_count"],
            "Framework captures top-decile (%)": round(
                100 * res["high_value"]["framework_capture_share"], 1),
            "Volume-only captures top-decile (%)": round(
                100 * res["high_value"]["naive_capture_share"], 1),
            "Anchor top-3 retention (MC)": res["stability"]["anchor_top3_retention"],
            "WTRD (% of tier)": res["stability"]["wtrd_all_pct"],
            "Tier 1 size": res["tier1"]["size"],
        })

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT_JSON} ({len(summary['modes'])} modes)")


if __name__ == "__main__":
    main()
