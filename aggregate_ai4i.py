"""Aggregate the raw AI4I 2020 Predictive Maintenance dataset to machine level.

Reads data/ai4i2020.csv (10,000 rows, one row per machine) and produces
data/ai4i_entities.csv, the compact machine-level extract committed to the
repo (the raw CSV is NOT committed).

Mapping (entities = machines; UDI is the unique machine id):
- volume (ADTV analogue) = Tool wear [min] (accumulated work)
- C1 Throughput          = Rotational speed [rpm] (higher = more productive)
- C2 Volume share        = Tool wear / total Tool wear
- C3 Load capacity       = Torque [Nm] (higher = handles heavier work)
- C4 Operational health  = 1 - Machine failure (1 = no failure recorded)
- C5 NOT available: there is no delivery concept in this dataset.
- Tiers: rank-based volume bands on Tool wear using the paper's proportions
  (T1 top 2%, T2 next 20%, T3 next 15%, T4 next 35%, T5 remainder),
  then type-based Tier 6 = Type L (low variant), with the Tier 1 volume
  override (a Type L machine at or above the Tier 1 Tool wear threshold
  stays in the volume tiers) — via the shared mode_utils.assign_tiers.

Run: .venv/bin/python aggregate_ai4i.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mode_utils import assign_tiers, tier_sizes

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "ai4i2020.csv"
OUT_CSV = HERE / "data" / "ai4i_entities.csv"
OUT_JSON = HERE / "data" / "ai4i_aggregation_report.json"

SOURCE = "AI4I 2020 Predictive Maintenance Dataset"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/601"
LICENSE = "CC BY 4.0 (UCI Machine Learning Repository)"
CITATION = "Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. " \
            "UCI Machine Learning Repository, dataset 601."


def main() -> None:
    raw = pd.read_csv(RAW)
    print(f"raw: {len(raw):,} machines, "
          f"{raw['Machine failure'].sum():,} with a recorded failure, "
          f"types: {raw['Type'].value_counts().to_dict()}")

    df = raw.rename(columns={
        "Product ID": "product_id",
        "Type": "type",
        "Rotational speed [rpm]": "rotational_speed",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": "machine_failure",
    })
    df["entity_id"] = "M-" + df["UDI"].astype(str)
    df["adtv"] = df["tool_wear"]  # volume analogue, for the shared UI

    # Criteria values (higher = better for all).
    total_wear = df["tool_wear"].sum()
    df["C1"] = df["rotational_speed"]
    df["C2"] = df["tool_wear"] / total_wear  # volume share
    df["C3"] = df["torque"]
    df["C4"] = 1 - df["machine_failure"]  # 1 = no failure recorded

    # Tiers: rank-based volume bands + type-based Tier 6 (Type L) with the
    # Tier 1 volume override, via the shared helper.
    df = assign_tiers(df, "tool_wear", secondary_col="rotational_speed",
                      type_col="type", tier6_value="L")
    t1_thr = df.attrs["t1_threshold"]

    cols = ["entity_id", "product_id", "type", "tier", "tier_label",
            "adtv", "rotational_speed", "torque", "machine_failure",
            "C1", "C2", "C3", "C4"]
    out = df[cols].sort_values(["tier", "adtv"],
                               ascending=[True, False]).reset_index(drop=True)
    # C2 is a tiny volume share (max ~0.0002) — 4-decimal rounding would
    # collapse it to 0.0000 for nearly every machine and tie the rank
    # scores, so keep C2 at 8 decimals.
    out = out.round({"C1": 4, "C2": 8, "C3": 4, "C4": 4})
    out.to_csv(OUT_CSV, index=False)

    sizes = tier_sizes(out)
    report = {
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "citation": CITATION,
        "raw_rows": int(len(raw)),
        "entities": int(len(out)),
        "tier_sizes": {str(t): int(n) for t, n in sizes.items()},
        "t1_threshold_tool_wear_min": round(float(t1_thr), 4),
        "tier6_rule": "Type L (low variant) below the Tier 1 Tool wear "
                      "threshold (volume override above it)",
        "tier6_type_l_overridden_to_volume_tiers": int(
            df.attrs["tier6_overridden_to_volume_tiers"]),
        "criterion_mapping": {
            "C1": "Rotational speed [rpm] (throughput; higher = more "
                  "productive)",
            "C2": "volume share (Tool wear / total Tool wear)",
            "C3": "Torque [Nm] (load capacity; higher = handles heavier "
                  "work)",
            "C4": "1 - Machine failure (1 = no failure recorded, "
                  "0 = failure recorded)",
        },
        "notes": [
            "Criterion values are raw (not rank scores); the scoring engine "
            "converts them to dataset-wide normalized rank scores, exactly "
            "as in synthetic mode.",
            "C5 (Delivery Performance) is NOT available in this dataset: "
            "there is no delivery concept — machines are not shipped or "
            "delivered to customers — so only C1–C4 are active.",
            "120 machines have Tool wear of 0 (no accumulated work "
            "recorded); their C2 volume share is 0. This is a genuine "
            "value, not missing data — there are no NaNs in any criterion "
            "column.",
            "The detailed failure-type flags (TWF, HDF, PWF, OSF, RNF) are "
            "not carried into the extract; only the aggregate Machine "
            "failure flag is used (C4).",
            "Results are descriptive of this dataset, not of the paper's "
            "synthetic validation.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_CSV} ({len(out):,} machines)")
    print(f"wrote {OUT_JSON}")
    print("tier sizes:", report["tier_sizes"])
    print("T1 Tool wear threshold:", report["t1_threshold_tool_wear_min"])
    print("Type L machines kept in volume tiers (override):",
          report["tier6_type_l_overridden_to_volume_tiers"])


if __name__ == "__main__":
    main()
