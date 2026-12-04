"""Aggregate the raw Bike Sharing dataset (day level) to day level.

Reads data/day.csv (731 days) and data/hour.csv (17,379 hours; needed for
the peak-hour spread criterion C3) and produces data/bike_entities.csv,
the compact day-level extract committed to the repo (the raw CSVs are NOT
committed).

Mapping (entities = days; dteday is the unique day id):
- volume (ADTV analogue) = cnt (total rentals that day)
- C1 Committed demand share = registered / cnt (guarded: cnt > 0)
- C2 Volume share           = cnt / total cnt
- C3 Demand spread          = 1 - (peak hour cnt / daily cnt), where peak
  hour cnt = max hourly cnt for that dteday from hour.csv (flatter demand
  across the day = easier to serve)
- C4 Weather suitability    = 1 - (weathersit - 1) / 3 (1=clear -> 1.0,
  4=heavy rain -> 0.0)
- C5 NOT available: there is no delivery concept in this dataset.
- Tiers: rank-based volume bands on cnt using the paper's proportions
  (T1 top 2%, T2 next 20%, T3 next 15%, T4 next 35%, T5 remainder),
  then type-based Tier 6 = holiday days (holiday == 1), with the Tier 1
  volume override (a holiday at or above the Tier 1 cnt threshold stays
  in the volume tiers) — via the shared mode_utils.assign_tiers.

Run: .venv/bin/python aggregate_bike.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mode_utils import assign_tiers, tier_sizes

HERE = Path(__file__).resolve().parent
RAW_DAY = HERE / "data" / "day.csv"
RAW_HOUR = HERE / "data" / "hour.csv"
OUT_CSV = HERE / "data" / "bike_entities.csv"
OUT_JSON = HERE / "data" / "bike_aggregation_report.json"

SOURCE = "Bike Sharing Dataset"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/275"
LICENSE = "CC BY 4.0 (UCI Machine Learning Repository)"
CITATION = "Fanaee-T, H. & Gama, J. (2013). Bike Sharing Dataset. " \
            "UCI Machine Learning Repository, dataset 275."


def main() -> None:
    day = pd.read_csv(RAW_DAY)
    hour = pd.read_csv(RAW_HOUR)
    print(f"raw day: {len(day):,} days, {day['dteday'].min()} to "
          f"{day['dteday'].max()}")
    print(f"raw hour: {len(hour):,} hours across "
          f"{hour['dteday'].nunique():,} days")

    # Cross-check: hourly rentals must sum to the daily totals.
    hour_sum = hour.groupby("dteday")["cnt"].sum()
    day_sum = day.set_index("dteday")["cnt"]
    mismatch = (hour_sum - day_sum).abs().max()
    assert mismatch == 0, f"hour/day cnt mismatch: max diff {mismatch}"
    print("hour/day cnt cross-check passed (hourly sums == daily cnt)")

    peak = hour.groupby("dteday")["cnt"].max().rename("peak_hour_cnt")
    df = day.merge(peak, on="dteday", how="left")
    assert df["peak_hour_cnt"].notna().all(), \
        "some days have no hourly rows"
    df["entity_id"] = "D-" + df["dteday"].astype(str)
    df["adtv"] = df["cnt"]  # volume analogue, for the shared UI

    # Criteria values (higher = better for all).
    total_cnt = df["cnt"].sum()
    df["C1"] = df.apply(
        lambda r: r["registered"] / r["cnt"] if r["cnt"] > 0 else 0.0,
        axis=1)  # committed demand share; guard cnt > 0
    df["C2"] = df["cnt"] / total_cnt  # volume share
    df["C3"] = 1.0 - df["peak_hour_cnt"] / df["cnt"]  # demand spread
    df["C4"] = 1.0 - (df["weathersit"] - 1) / 3.0  # weather suitability

    # Tiers: rank-based volume bands + type-based Tier 6 (holiday days)
    # with the Tier 1 volume override, via the shared helper.
    df = assign_tiers(df, "cnt", secondary_col="registered",
                      type_col="holiday", tier6_value=1)
    t1_thr = df.attrs["t1_threshold"]

    cols = ["entity_id", "dteday", "season", "yr", "mnth", "holiday",
            "weekday", "workingday", "weathersit", "temp", "casual",
            "registered", "cnt", "adtv", "tier", "tier_label",
            "C1", "C2", "C3", "C4"]
    out = df[cols].sort_values(["tier", "adtv"],
                               ascending=[True, False]).reset_index(drop=True)
    # C2 is a tiny volume share (max ~0.0026) — 4-decimal rounding would
    # collapse most days to 0.0000 and tie the rank scores, so keep C2 at
    # 8 decimals.
    out = out.round({"C1": 4, "C2": 8, "C3": 4, "C4": 4})
    out.to_csv(OUT_CSV, index=False)

    sizes = tier_sizes(out)
    report = {
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "citation": CITATION,
        "raw_rows": int(len(day)),
        "raw_hour_rows": int(len(hour)),
        "entities": int(len(out)),
        "date_range": [str(day["dteday"].min()), str(day["dteday"].max())],
        "tier_sizes": {str(t): int(n) for t, n in sizes.items()},
        "t1_threshold_cnt": round(float(t1_thr), 4),
        "tier6_rule": "holiday days (holiday == 1) below the Tier 1 cnt "
                      "threshold (volume override above it)",
        "tier6_holiday_overridden_to_volume_tiers": int(
            df.attrs["tier6_overridden_to_volume_tiers"]),
        "criterion_mapping": {
            "C1": "registered / cnt (committed demand share; guarded "
                  "cnt > 0)",
            "C2": "volume share (cnt / total cnt)",
            "C3": "1 - (peak hour cnt / daily cnt), peak hour cnt = max "
                  "hourly cnt for that dteday from hour.csv (demand spread "
                  "across the day; flatter = easier to serve)",
            "C4": "1 - (weathersit - 1) / 3 (weather suitability: "
                  "1=clear -> 1.0, 4=heavy rain -> 0.0)",
        },
        "notes": [
            "Criterion values are raw (not rank scores); the scoring engine "
            "converts them to dataset-wide normalized rank scores, exactly "
            "as in synthetic mode.",
            "C5 (Delivery Performance) is NOT available in this dataset: "
            "there is no delivery concept — days are not shipped or "
            "delivered — so only C1–C4 are active.",
            "Hourly and daily totals cross-check exactly: the sum of "
            "hour.csv cnt per dteday equals day.csv cnt for every one of "
            "the 731 days, so the C3 peak-hour join is exact.",
            "weathersit value 4 (heavy rain / ice pellets / thunderstorm / "
            "mist / snow / fog) does not occur in this 731-day window "
            "(observed values 1–3 only), so the lowest observed C4 is "
            "0.3333, not 0.0.",
            "There are no NaNs in any criterion column; daily cnt is never "
            "0 (min 22), so the C1 cnt > 0 guard never triggers.",
            "Results are descriptive of this dataset, not of the paper's "
            "synthetic validation.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_CSV} ({len(out):,} days)")
    print(f"wrote {OUT_JSON}")
    print("tier sizes:", report["tier_sizes"])
    print("T1 cnt threshold:", report["t1_threshold_cnt"])
    print("Holiday days kept in volume tiers (override):",
          report["tier6_holiday_overridden_to_volume_tiers"])


if __name__ == "__main__":
    main()
