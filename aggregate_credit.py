"""Aggregate the UCI Default of Credit Card Clients dataset to cardholder level.

Reads data/"default of credit card clients.xls" (30,000 rows) and produces
data/credit_entities.csv, the compact cardholder-level extract committed to
the repo (the raw .xls is NOT committed).

Mapping (entities = cardholders; source: UCI ML Repository dataset 350):
- volume (ADTV analogue) = LIMIT_BAL (credit limit)
- C1 Payment Ratio        = total payments / total bills
  (sum PAY_AMT1..6 / sum BILL_AMT1..6); guard: total bill <= 0 -> C1 = 0
- C2 Volume Share         = LIMIT_BAL / grand total LIMIT_BAL
- C3 Average Monthly Bill = mean BILL_AMT1..6
- C4 No-Default           = 1 - default flag (1 = no default next month)
- C5 On-Time Payment Rate = fraction of PAY_0..PAY_6 values <= 0
  (PAY <= 0 means paid on time / no delay; values 1+ are months of delay)
- Tiers: rank-based volume bands on LIMIT_BAL using the paper's proportions
  (T1 top 2%, T2 next 20%, T3 next 15%, T4 next 35%, T5 remainder),
  secondary sort by total bill — no type-based Tier 6, so tiers 1–5 only.

Run: python3 aggregate_credit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mode_utils import assign_tiers, tier_sizes

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "default of credit card clients.xls"
OUT_CSV = HERE / "data" / "credit_entities.csv"
OUT_JSON = HERE / "data" / "credit_aggregation_report.json"

SOURCE = "Default of Credit Card Clients"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/350"
LICENSE = "CC BY 4.0 (UCI Machine Learning Repository)"
CITATION = "Yeh, I.-C. & Lien, C.-H. (2009), UCI Machine Learning Repository"

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
DEFAULT_COL = "default payment next month"


def main() -> None:
    # The file's first row is X1..X23,Y labels; the real header is row 2.
    raw = pd.read_excel(RAW, engine="xlrd", header=1)
    print(f"raw: {len(raw):,} cardholders, columns: {list(raw.columns)}")

    df = raw.rename(columns={
        "ID": "id",
        "LIMIT_BAL": "limit_bal",
        "SEX": "sex",
        "EDUCATION": "education",
        "MARRIAGE": "marriage",
        "AGE": "age",
        DEFAULT_COL: "default_next_month",
    }).copy()
    df["total_bill"] = df[BILL_COLS].sum(axis=1)
    df["total_pay"] = df[PAYAMT_COLS].sum(axis=1)
    df["mean_bill"] = df[BILL_COLS].mean(axis=1)

    # C1 guard: total bill <= 0 -> C1 = 0 (no bill to repay against).
    guard_mask = df["total_bill"] <= 0
    n_guard = int(guard_mask.sum())
    df["C1"] = 0.0
    df.loc[~guard_mask, "C1"] = (
        df.loc[~guard_mask, "total_pay"] / df.loc[~guard_mask, "total_bill"])

    total_limit = df["limit_bal"].sum()
    df["C2"] = df["limit_bal"] / total_limit
    df["C3"] = df["mean_bill"]
    df["C4"] = 1.0 - df["default_next_month"].astype(float)
    df["C5"] = (df[PAY_COLS] <= 0).sum(axis=1) / len(PAY_COLS)

    df = assign_tiers(df, "limit_bal", secondary_col="total_bill")
    t1_thr = float(df.attrs.get("t1_threshold"))
    df["entity_id"] = "B-" + df["id"].astype(str)
    df["adtv"] = df["limit_bal"]  # volume analogue, for the shared UI

    cols = ["entity_id", "id", "limit_bal", "age", "sex", "education",
            "marriage", "tier", "tier_label", "adtv", "total_bill",
            "total_pay", "C1", "C2", "C3", "C4", "C5"]
    out = df[cols].sort_values(["tier", "limit_bal"],
                               ascending=[True, False]).reset_index(drop=True)
    # C2 (volume share) is NOT rounded: it is tiny (max ~1e-4 scale) and
    # 4-decimal rounding would collapse almost every entity to 0.0000,
    # creating massive ties for the rank-based scoring engine.
    out = out.round({"C1": 4, "C3": 4, "C4": 4, "C5": 4})
    out.to_csv(OUT_CSV, index=False)

    report = {
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "citation": CITATION,
        "raw_rows": int(len(raw)),
        "entities": int(len(out)),
        "tier_sizes": {str(k): v for k, v in tier_sizes(out).items()},
        "tier1_threshold_limit_bal": t1_thr,
        "c1_zero_bill_guard_rows": n_guard,
        "default_rate": round(float(df["default_next_month"].mean()), 4),
        "criterion_mapping": {
            "C1": "payment ratio (sum PAY_AMT1..6 / sum BILL_AMT1..6); "
                  "0 when total bill <= 0",
            "C2": "volume share (LIMIT_BAL / grand total LIMIT_BAL)",
            "C3": "average monthly bill (mean BILL_AMT1..6)",
            "C4": "1 - default flag (1 = no default next month)",
            "C5": "on-time payment rate (fraction of PAY_0..PAY_6 <= 0; "
                  "PAY <= 0 means paid on time / no delay)",
        },
        "notes": [
            "All five criteria are available in this dataset; no criterion "
            "is missing.",
            f"C1 guard applied to {n_guard} cardholder(s) with total bill "
            "<= 0 (C1 set to 0).",
            "Criterion values are raw (not rank scores); the scoring engine "
            "converts them to dataset-wide normalized rank scores, exactly "
            "as in synthetic mode.",
            "PAY values: -2 = paid in full early, -1 = paid on time, "
            "0 = revolving (paid on time, balance carried), 1+ = months of "
            "payment delay. C5 treats PAY <= 0 as on time.",
            "Results are descriptive of this dataset, not of the paper's "
            "synthetic validation.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_CSV} ({len(out):,} cardholders)")
    print(f"wrote {OUT_JSON}")
    print("tier sizes:", report["tier_sizes"])
    print("C1 zero-bill guard rows:", n_guard)
    print("default rate:", report["default_rate"])


if __name__ == "__main__":
    main()
