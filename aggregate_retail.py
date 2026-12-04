"""Aggregate the UCI Online Retail II dataset to customer level.

Reads data/online_retail_II.xlsx (two sheets, 2009-2010 and 2010-2011,
~1,067,371 rows total) and produces data/retail_entities.csv, the compact
customer-level extract committed to the repo (the raw .xlsx is NOT committed).

Mapping (entities = customers; source: UCI ML Repository dataset 502):
- volume (ADTV analogue) = total Quantity over NON-cancelled invoices
- C1 Average Unit Price  = mean Price (UnitPrice) over non-cancelled lines
- C2 Volume Share        = total quantity / grand total quantity
- C3 Average Order Size  = total quantity / invoice count
  (invoice count = distinct non-cancelled invoices)
- C4 No-Cancellation     = 1 - cancellation rate
  (cancelled invoices / total invoices; an Invoice starting with 'C'
  is a cancellation; cancelled lines are counted for C4, not in volume)
- C5 NOT available: the dataset has no delivery dates, so no delivery
  performance criterion can be computed.
- Tiers: rank-based volume bands on total quantity using the paper's
  proportions (T1 top 2%, T2 next 20%, T3 next 15%, T4 next 35%,
  T5 remainder), secondary sort by total spend — no type-based Tier 6,
  so tiers 1–5 only.

Memory: each sheet is aggregated by Customer ID first, then the two
per-sheet aggregates are combined, so the full 1M-row frame is never
held alongside a second copy.

Run: python3 aggregate_retail.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mode_utils import assign_tiers, tier_sizes

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "online_retail_II.xlsx"
OUT_CSV = HERE / "data" / "retail_entities.csv"
OUT_JSON = HERE / "data" / "retail_aggregation_report.json"

SOURCE = "Online Retail II"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/502"
LICENSE = "CC BY 4.0 (UCI Machine Learning Repository)"
CITATION = "Chen, D. (2015), UCI Machine Learning Repository"


def aggregate_sheet(df: pd.DataFrame) -> pd.DataFrame:
    """Per-customer aggregates for one sheet (raw lines in, one row out)."""
    df = df.copy()
    df["Invoice"] = df["Invoice"].astype(str)
    df["is_cancelled"] = df["Invoice"].str.startswith("C")
    df["line_spend"] = df["Quantity"] * df["Price"]

    noncan = df[~df["is_cancelled"]]
    g = noncan.groupby("Customer ID")
    agg = pd.DataFrame({
        "total_quantity": g["Quantity"].sum(),
        "invoice_count": g["Invoice"].nunique(),
        "total_spend": g["line_spend"].sum(),
        "price_sum": g["Price"].sum(),
        "price_count": g["Price"].size(),
    })
    # Cancellation counts: distinct invoice numbers per customer.
    cinv = df.groupby(["Customer ID", "is_cancelled"])["Invoice"] \
        .nunique().unstack(fill_value=0)
    for flag in (True, False):
        if flag not in cinv.columns:
            cinv[flag] = 0
    agg["n_cancelled_invoices"] = cinv[True]
    agg["n_total_invoices"] = cinv[True] + cinv[False]
    agg["country"] = df.groupby("Customer ID")["Country"].first()
    return agg.reset_index().rename(columns={"Customer ID": "customer_id"})


def main() -> None:
    sheets = pd.read_excel(RAW, sheet_name=None, engine="openpyxl")
    print(f"sheets: {list(sheets.keys())}")

    total_raw = 0
    total_dropped_null_customer = 0
    per_sheet = []
    for name, sheet in sheets.items():
        n_raw = len(sheet)
        n_null = int(sheet["Customer ID"].isna().sum())
        sheet = sheet[sheet["Customer ID"].notna()].copy()
        sheet["Customer ID"] = sheet["Customer ID"].astype(int)
        total_raw += n_raw
        total_dropped_null_customer += n_null
        print(f"sheet {name!r}: {n_raw:,} rows, {n_null:,} dropped "
              f"(null Customer ID), {len(sheet):,} kept")
        per_sheet.append(aggregate_sheet(sheet))

    # Combine the two per-sheet aggregates (a customer may appear in both).
    combined = pd.concat(per_sheet, ignore_index=True)
    g = combined.groupby("customer_id")
    agg = pd.DataFrame({
        "total_quantity": g["total_quantity"].sum(),
        "invoice_count": g["invoice_count"].sum(),
        "total_spend": g["total_spend"].sum(),
        "price_sum": g["price_sum"].sum(),
        "price_count": g["price_count"].sum(),
        "n_cancelled_invoices": g["n_cancelled_invoices"].sum(),
        "n_total_invoices": g["n_total_invoices"].sum(),
        "country": g["country"].first(),
    }).reset_index()

    # Criteria values (higher = better for all).
    agg["C1"] = agg["price_sum"] / agg["price_count"]
    grand_qty = agg["total_quantity"].sum()
    agg["C2"] = agg["total_quantity"] / grand_qty
    agg["C3"] = agg["total_quantity"] / agg["invoice_count"]
    agg["C4"] = 1.0 - agg["n_cancelled_invoices"] / agg["n_total_invoices"]

    agg = assign_tiers(agg, "total_quantity", secondary_col="total_spend")
    t1_thr = float(agg.attrs.get("t1_threshold"))
    agg["entity_id"] = "R-" + agg["customer_id"].astype(str)
    agg["adtv"] = agg["total_quantity"]  # volume analogue, for the shared UI

    cols = ["entity_id", "customer_id", "country", "tier", "tier_label",
            "adtv", "total_quantity", "invoice_count", "total_spend",
            "C1", "C2", "C3", "C4"]
    out = agg[cols].sort_values(["tier", "total_quantity"],
                                ascending=[True, False]).reset_index(drop=True)
    # C2 (volume share) is NOT rounded: it is tiny and 4-decimal rounding
    # would collapse almost every entity to 0.0000, creating massive ties
    # for the rank-based scoring engine.
    out = out.round({"total_spend": 4, "C1": 4, "C3": 4, "C4": 4})
    out.to_csv(OUT_CSV, index=False)

    n_neg_qty = int((out["total_quantity"] < 0).sum())
    report = {
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "citation": CITATION,
        "raw_rows": int(total_raw),
        "rows_dropped_null_customer_id": int(total_dropped_null_customer),
        "entities": int(len(out)),
        "tier_sizes": {str(k): v for k, v in tier_sizes(out).items()},
        "tier1_threshold_total_quantity": t1_thr,
        "customers_with_negative_total_quantity": n_neg_qty,
        "criterion_mapping": {
            "C1": "mean UnitPrice (Price column) over non-cancelled lines",
            "C2": "volume share (total quantity / grand total quantity, "
                  "non-cancelled lines only)",
            "C3": "average order size (total quantity / distinct "
                  "non-cancelled invoice count)",
            "C4": "1 - cancellation rate (cancelled invoices / total "
                  "invoices; Invoice starting with 'C' is a cancellation)",
        },
        "notes": [
            "C5 (delivery performance) is NOT available in this dataset: "
            "there are no delivery dates, so no on-time / delivery "
            "criterion can be computed. Active criteria are C1-C4 only.",
            f"Rows with null Customer ID ({total_dropped_null_customer}) "
            "were dropped before aggregation (standard for this dataset).",
            "Cancelled lines are counted for C4 only; volume, spend, "
            "invoice count and C1 use non-cancelled lines only.",
            "C1 is the mean UnitPrice over non-cancelled lines (not "
            "spend-weighted).",
            f"{n_neg_qty} customer(s) have a negative total quantity "
            "(returns / adjustments recorded on non-cancelled lines); "
            "their C2 is negative and C3 reflects the net quantity.",
            "Criterion values are raw (not rank scores); the scoring engine "
            "converts them to dataset-wide normalized rank scores, exactly "
            "as in synthetic mode.",
            "Results are descriptive of this dataset, not of the paper's "
            "synthetic validation.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_CSV} ({len(out):,} customers)")
    print(f"wrote {OUT_JSON}")
    print("tier sizes:", report["tier_sizes"])
    print("rows dropped (null Customer ID):", total_dropped_null_customer)
    print("customers with negative total quantity:", n_neg_qty)


if __name__ == "__main__":
    main()
