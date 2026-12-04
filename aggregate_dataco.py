"""Aggregate the raw DataCo supply-chain dataset to customer level.

Reads data/DataCoSupplyChainDataset.csv (95.9 MB, latin-1 encoded — UTF-8
fails on this file) and produces data/dataco_customers.csv, the compact
customer-level extract committed to the repo (the raw CSV is NOT committed).

Mapping (entities = customers; see BUILD_LOG.md for the licence note):
- volume (ADTV analogue) = total Order Item Quantity per customer
- C1 Cost Effectiveness  = mean Order Item Profit Ratio
- C2 OTC proxy           = volume share (customer total quantity / grand total)
- C3 FHC proxy           = average order size (total quantity / order count)
- C4 Operational Compliance = 1 - cancellation rate
  (Delivery Status = 'Shipping canceled'); populated in real-data mode ONLY
- C5 Delivery Performance = on-time rate
  (Delivery Status in {'Shipping on time','Advance shipping'} / non-canceled)
- Tiers: volume bands on total quantity using the paper's proportions
  (T1 top 2%, T2 next 20%, T3 next 15%, T4 next 35%, T5 next 15% by quantile),
  then type-based Tier 6 = Home Office segment, with the Tier 1 volume
  override (a Home Office customer at or above the Tier 1 quantity threshold
  stays in the volume tiers) — mirroring the paper's Tier 6 rule.

Run: python3 aggregate_dataco.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "DataCoSupplyChainDataset.csv"
OUT_CSV = HERE / "data" / "dataco_customers.csv"
OUT_JSON = HERE / "data" / "dataco_aggregation_report.json"

    # Tiers: rank-based volume bands + type-based Tier 6 (Home Office) with
    # the Tier 1 volume override (mirrors the paper's Tier 6 rule).
    # (See the tiering block in main() for why rank-based bands are used.)
TYPE_TIER6_SEGMENT = "Home Office"


def main() -> None:
    raw = pd.read_csv(RAW, low_memory=False, encoding="latin-1")
    raw["order date (DateOrders)"] = pd.to_datetime(
        raw["order date (DateOrders)"])
    print(f"raw: {len(raw):,} lines, {raw['Order Id'].nunique():,} orders, "
          f"{raw['Order Customer Id'].nunique():,} customers")

    g = raw.groupby("Order Customer Id")
    agg = pd.DataFrame({
        "customer_id": g["Order Customer Id"].first().index,
        "segment": g["Customer Segment"].first(),
        "order_count": g["Order Id"].nunique(),
        "line_count": g.size(),
        "total_quantity": g["Order Item Quantity"].sum(),
        "total_sales": g["Sales"].sum(),
        "mean_profit_ratio": g["Order Item Profit Ratio"].mean(),
        "mean_benefit_per_order": g["Benefit per order"].mean(),
        "mean_profit_per_order": g["Order Profit Per Order"].mean(),
        "first_order": g["order date (DateOrders)"].min(),
        "last_order": g["order date (DateOrders)"].max(),
    }).reset_index(drop=True)
    # Delivery-status based rates (computed from the raw lines).
    status = raw.groupby(["Order Customer Id", "Delivery Status"]).size() \
        .unstack(fill_value=0)
    for s in ["Late delivery", "Advance shipping", "Shipping on time",
              "Shipping canceled"]:
        if s not in status.columns:
            status[s] = 0
    agg = agg.set_index("customer_id")
    agg["n_late"] = status["Late delivery"]
    agg["n_advance"] = status["Advance shipping"]
    agg["n_ontime"] = status["Shipping on time"]
    agg["n_canceled"] = status["Shipping canceled"]
    agg["n_total"] = agg[["n_late", "n_advance", "n_ontime", "n_canceled"]] \
        .sum(axis=1)
    agg["cancel_rate"] = agg["n_canceled"] / agg["n_total"]
    agg["ontime_rate"] = (agg["n_advance"] + agg["n_ontime"]) / (
        agg["n_total"] - agg["n_canceled"])
    agg = agg.reset_index()

    # Criteria values (higher = better for all).
    total_qty = agg["total_quantity"].sum()
    agg["C1"] = agg["mean_profit_ratio"]
    agg["C2"] = agg["total_quantity"] / total_qty          # volume share
    agg["C3"] = agg["total_quantity"] / agg["order_count"]  # avg order size
    agg["C4"] = 1.0 - agg["cancel_rate"]                     # compliance
    agg["C5"] = agg["ontime_rate"]                           # delivery

    # Tiers: rank-based volume bands + type-based Tier 6 (Home Office) with
    # the Tier 1 volume override (mirrors the paper's Tier 6 rule).
    # Why rank-based: total_quantity has a huge point mass at 1 (8,383
    # customers, 40.6%, bought a single unit once), so quantile cutoffs
    # collapse at the low end (p28 = 1.0). Ranking by (total_quantity desc,
    # total_sales desc) breaks the ties the way the paper's tiebreaker does
    # (volume first). Bands use the paper's proportions (T1 2%, T2 20%,
    # T3 15%, T4 35%, T5 remainder) applied to the non-Tier-6 population.
    t1_thr = float(agg["total_quantity"].quantile(0.98))
    edges = {"T1_threshold_quantity": t1_thr}
    is_t6 = (agg["segment"] == TYPE_TIER6_SEGMENT) & \
        (agg["total_quantity"] < t1_thr)
    agg["tier"] = 6
    agg.loc[~is_t6, "tier"] = -1  # placeholder for volume tiering
    vol = agg[agg["tier"] == -1].copy()
    # Sort by volume (quantity desc, sales desc as tiebreaker) but KEEP the
    # original agg index so the tier assignment maps back to the right rows.
    vol = vol.sort_values(["total_quantity", "total_sales"],
                          ascending=[False, False])
    n_vol = len(vol)
    cuts = {
        1: int(round(0.02 * n_vol)),
        2: int(round(0.22 * n_vol)),
        3: int(round(0.37 * n_vol)),
        4: int(round(0.72 * n_vol)),
    }
    vol_tier = np.full(n_vol, 5, dtype=int)
    vol_tier[:cuts[1]] = 1
    vol_tier[cuts[1]:cuts[2]] = 2
    vol_tier[cuts[2]:cuts[3]] = 3
    vol_tier[cuts[3]:cuts[4]] = 4
    vol["tier"] = vol_tier
    agg.loc[vol.index, "tier"] = vol["tier"].values
    # Restore the original row order (agg index is the customer order).
    agg = agg.sort_index()
    agg["tier_label"] = "Tier " + agg["tier"].astype(str)
    agg["entity_id"] = "C-" + agg["customer_id"].astype(str)
    agg["adtv"] = agg["total_quantity"]  # volume analogue, for the shared UI

    cols = ["entity_id", "customer_id", "segment", "tier", "tier_label",
            "adtv", "total_quantity", "order_count", "line_count",
            "total_sales", "C1", "C2", "C3", "C4", "C5",
            "mean_profit_ratio", "mean_benefit_per_order",
            "mean_profit_per_order", "cancel_rate", "ontime_rate",
            "first_order", "last_order"]
    out = agg[cols].sort_values(["tier", "total_quantity"],
                                ascending=[True, False]).reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False)

    report = {
        "source": "DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS",
        "doi": "10.17632/8gx2fvg2k6.5",
        "license": "CC BY 4.0 (Mendeley deposit; Kaggle mirror lists CC0 — "
                   "see BUILD_LOG.md)",
        "citation": "Constante, Silva & Pereira (2019), Mendeley Data V5",
        "raw_rows": int(len(raw)),
        "raw_orders": int(raw["Order Id"].nunique()),
        "customers": int(len(out)),
        "date_range": [str(raw["order date (DateOrders)"].min()),
                       str(raw["order date (DateOrders)"].max())],
        "tier_quantity_edges": edges,
        "tier6_rule": "Home Office segment below the Tier 1 quantity "
                      "threshold (volume override above it)",
        "tier_sizes": {str(t): int((out["tier"] == t).sum())
                       for t in sorted(out["tier"].unique())},
        "tier6_home_office_overridden_to_volume_tiers": int(
            ((agg["segment"] == TYPE_TIER6_SEGMENT) &
             (agg["total_quantity"] >= t1_thr)).sum()),
        "criterion_mapping": {
            "C1": "mean Order Item Profit Ratio",
            "C2": "volume share (total quantity / grand total)",
            "C3": "average order size (total quantity / order count)",
            "C4": "1 - cancellation rate (Delivery Status='Shipping canceled')",
            "C5": "on-time rate (Advance shipping + Shipping on time / "
                  "non-canceled lines)",
        },
        "notes": [
            "Criterion values are raw (not rank scores); the scoring engine "
            "converts them to dataset-wide normalized rank scores, exactly "
            "as in synthetic mode.",
            "The dataset's collection process is not fully documented; it is "
            "a widely used public teaching dataset. Results are descriptive "
            "of this dataset, not of the paper's synthetic validation.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_CSV} ({len(out):,} customers)")
    print(f"wrote {OUT_JSON}")
    print("tier sizes:", report["tier_sizes"])
    print("tier quantity edges:", edges)
    print("Home Office customers kept in volume tiers (override):",
          report["tier6_home_office_overridden_to_volume_tiers"])


if __name__ == "__main__":
    main()
