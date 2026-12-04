"""Aggregate the UCI Diabetes 130-US hospitals (1999-2008) dataset to
patient level.

Reads data/diabetic_data.csv (101,766 encounters, ~19 MB) and produces
data/diabetes_entities.csv, the compact patient-level extract, plus
data/diabetes_aggregation_report.json.

Mapping (entities = patients; encounters aggregated by patient_nbr):
- volume (ADTV analogue) = total time_in_hospital summed across the
  patient's encounters
- C1 = mean (num_lab_procedures + num_procedures) per encounter
  (care intensity)
- C2 = total time_in_hospital / grand total time_in_hospital
  (volume share)
- C3 = total time_in_hospital / encounter count (average stay length)
- C4 = 1 - readmission rate, where readmission rate = fraction of the
  patient's encounters with readmitted != 'NO' (readmitted values are
  '<30', '>30', 'NO')
- C5 = fraction of the patient's encounters with number_emergency == 0
  (share of encounters with no preceding emergency visit)
- Tiers: rank-based volume bands on total_time_in_hospital with
  encounter_count as tiebreaker, via mode_utils.assign_tiers
  (T1 top 2%, T2 next 20%, T3 next 15%, T4 next 35%, T5 remainder).
  NO type-based Tier 6, so tiers 1-5 only.
- Display columns age / gender / race were DROPPED from the extract:
  with C2 kept at usable precision the CSV exceeded the 5 MB limit
  (7.1 MB), so per spec the display columns were removed — the extract
  keeps only what the app needs plus patient_nbr. (They are the patient's
  first-encounter values in the raw file if ever needed.)
- C2 is rounded to 8 decimals (not 4): a volume share this small (max
  ~0.0002) collapses to 0.0000 ties at 4 decimals, while 8 decimals
  preserves distinct values (resolution 1e-8 vs. value spacing ~2.5e-6).

Run: .venv/bin/python aggregate_diabetes.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mode_utils import assign_tiers, tier_sizes

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "diabetic_data.csv"
OUT_CSV = HERE / "data" / "diabetes_entities.csv"
OUT_JSON = HERE / "data" / "diabetes_aggregation_report.json"

SOURCE = "Diabetes 130-US hospitals for years 1999-2008"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/296"
LICENSE = "CC BY 4.0 (UCI Machine Learning Repository)"
CITATION = "Strack, B. et al. (2014)"


def main() -> None:
    raw = pd.read_csv(RAW, low_memory=False)
    print(f"raw: {len(raw):,} encounters, "
          f"{raw['patient_nbr'].nunique():,} unique patients")
    print("readmitted values:",
          raw["readmitted"].value_counts().to_dict())

    g = raw.groupby("patient_nbr")
    agg = pd.DataFrame({
        "patient_nbr": g["patient_nbr"].first().index,
        "age": g["age"].first(),
        "gender": g["gender"].first(),
        "race": g["race"].first(),
        "encounter_count": g.size(),
        "total_time_in_hospital": g["time_in_hospital"].sum(),
        "mean_procedures_per_encounter":
            g.apply(lambda x: (x["num_lab_procedures"]
                               + x["num_procedures"]).mean(),
                    include_groups=False),
        "n_readmitted": g.apply(lambda x: (x["readmitted"] != "NO").sum(),
                                include_groups=False),
        "n_no_emergency": g.apply(
            lambda x: (x["number_emergency"] == 0).sum(),
            include_groups=False),
    }).reset_index(drop=True)
    agg["readmission_rate"] = agg["n_readmitted"] / agg["encounter_count"]

    # Criteria values (higher = better for all).
    grand_total_time = agg["total_time_in_hospital"].sum()
    agg["C1"] = agg["mean_procedures_per_encounter"].round(4)
    agg["C2"] = (agg["total_time_in_hospital"] / grand_total_time).round(8)
    # 8 decimals, NOT 4: a volume share this small (max ~0.0002)
    # collapses to 0.0000 ties at 4 decimals; 8 decimals preserves
    # distinct values (spacing between distinct shares is ~2.5e-6)
    agg["C3"] = (agg["total_time_in_hospital"]
                 / agg["encounter_count"]).round(4)
    agg["C4"] = (1.0 - agg["readmission_rate"]).round(4)
    agg["C5"] = (agg["n_no_emergency"] / agg["encounter_count"]).round(4)
    agg["adtv"] = agg["total_time_in_hospital"]

    # Tiers: rank-based volume bands on total time in hospital,
    # encounter_count tiebreaker.
    agg = assign_tiers(agg, "total_time_in_hospital",
                       secondary_col="encounter_count")
    t1_thr = agg.attrs.get("t1_threshold")
    agg["entity_id"] = "P-" + agg["patient_nbr"].astype(str)

    cols = ["entity_id", "patient_nbr", "tier",
            "tier_label", "adtv", "encounter_count",
            "total_time_in_hospital", "C1", "C2", "C3", "C4", "C5"]
    # NOTE: age/gender/race display columns dropped — with C2 at usable
    # precision the CSV exceeded the 5 MB limit (7.1 MB with them).
    out = agg[cols].sort_values(["tier", "total_time_in_hospital"],
                                ascending=[True, False]) \
        .reset_index(drop=True)
    assert not out[["C1", "C2", "C3", "C4", "C5"]].isna().any().any(), \
        "NaNs in criteria columns"
    out.to_csv(OUT_CSV, index=False)

    sizes = {str(t): int(v) for t, v in tier_sizes(out).items()}
    report = {
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "citation": CITATION,
        "raw_rows": int(len(raw)),
        "entities": int(len(out)),
        "tier_sizes": sizes,
        "tier1_total_time_threshold": t1_thr,
        "criterion_mapping": {
            "C1": "mean (num_lab_procedures + num_procedures) per "
                  "encounter (care intensity)",
            "C2": "volume share (total time_in_hospital / grand total "
                  "time_in_hospital)",
            "C3": "average stay length (total time_in_hospital / "
                  "encounter count)",
            "C4": "1 - readmission rate (fraction of the patient's "
                  "encounters with readmitted != 'NO'; readmitted values "
                  "are '<30', '>30', 'NO')",
            "C5": "fraction of the patient's encounters with "
                  "number_emergency == 0 (share of encounters with no "
                  "preceding emergency visit)",
        },
        "notes": [
            "This is a de-identified teaching dataset; results are "
            "descriptive of this dataset.",
            "Some columns contain '?' (missing) values — e.g. race, "
            "gender, weight, payer_code, medical_specialty. The "
            "aggregation uses numeric/count columns only (time_in_hospital, "
            "num_lab_procedures, num_procedures, number_emergency, "
            "readmitted), so '?' values do not affect any criterion.",
            "Display columns age / gender / race were dropped from the "
            "extract to keep the CSV under 5 MB (it was 7.1 MB with "
            "them); the extract keeps only what the app needs plus "
            "patient_nbr.",
            "No type-based Tier 6: tiers 1-5 only.",
            "Criterion values are raw (not rank scores); the scoring "
            "engine converts them to dataset-wide normalized rank scores, "
            "exactly as in synthetic mode.",
            "C2 (volume share) is rounded to 8 decimals, NOT 4 — at 4 "
            "decimals the small shares (max ~0.0002) would collapse to "
            "0.0000 ties; 8 decimals preserves distinct values.",
            "All five criteria are available in this dataset; no criterion "
            "is missing. There is no criterion that this dataset cannot "
            "support among C1-C5.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_CSV} ({len(out):,} patients)")
    print(f"wrote {OUT_JSON}")
    print("tier sizes:", sizes)
    print("Tier 1 total-time threshold (98th percentile):", t1_thr)


if __name__ == "__main__":
    main()
