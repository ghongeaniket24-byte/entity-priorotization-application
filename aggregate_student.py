"""Aggregate the UCI Student Performance (Portuguese subject) dataset to
student level.

Reads data/student-por.csv (649 students, semicolon-separated, quoted
fields) and produces data/student_entities.csv, the compact student-level
extract, plus data/student_aggregation_report.json.

Mapping (entities = students; one row = one student):
- volume (ADTV analogue) = studytime (weekly study time, 1-4 scale)
- C1 = G3 (final grade, 0-20)
- C2 = studytime / total studytime (volume share)
- C3 = 1 - failures/4 (academic standing; failures 0-4, clipped at 0)
- C4 = 1 - absences/93 (attendance; absences range 0-93 in the dataset
  documentation, clipped at 0; observed max in student-por.csv is 32)
- C5 = G3 - G1 (grade improvement over the year; may be negative)
- Tiers: rank-based volume bands on studytime with G3 as tiebreaker,
  via mode_utils.assign_tiers (T1 top 2%, T2 next 20%, T3 next 15%,
  T4 next 35%, T5 remainder). NO type-based Tier 6, so tiers 1-5 only.
  Rank-based bands are essential here: studytime has only 4 distinct
  values, so quantile cutoffs would collapse.

Only student-por.csv is used. student-mat.csv (Mathematics subject) is
NOT used — it is a separate subject cohort, not present in this folder,
and mixing the two would double-count students who appear in both.

Run: .venv/bin/python aggregate_student.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mode_utils import assign_tiers, tier_sizes

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "student-por.csv"
OUT_CSV = HERE / "data" / "student_entities.csv"
OUT_JSON = HERE / "data" / "student_aggregation_report.json"

SOURCE = "Student Performance"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/320"
LICENSE = "CC BY 4.0 (UCI Machine Learning Repository)"
CITATION = "Cortez, P. & Silva, A. (2008)"


def main() -> None:
    raw = pd.read_csv(RAW, sep=";", quotechar='"')
    print(f"raw: {len(raw):,} students, {len(raw.columns)} columns")
    assert len(raw) == 649, f"expected 649 rows, got {len(raw)}"
    assert not raw.isna().any().any(), "unexpected NaNs in raw file"

    df = raw.copy()
    df["entity_id"] = ["S-%03d" % (i + 1) for i in range(len(df))]
    df["adtv"] = df["studytime"]

    # Criteria values (higher = better for all; C5 may be negative).
    total_studytime = df["studytime"].sum()
    df["C1"] = df["G3"].astype(float)
    df["C2"] = df["studytime"] / total_studytime  # full precision: a
    # volume share this small (max ~0.003) collapses to ties at 4 decimals
    df["C3"] = (1.0 - df["failures"] / 4.0).clip(lower=0).round(4)
    df["C4"] = (1.0 - df["absences"] / 93.0).clip(lower=0).round(4)
    df["C5"] = (df["G3"] - df["G1"]).astype(float)

    # Tiers: rank-based volume bands on studytime, G3 tiebreaker.
    df = assign_tiers(df, "studytime", secondary_col="G3")
    t1_thr = df.attrs.get("t1_threshold")

    cols = ["entity_id", "school", "sex", "age", "studytime", "failures",
            "absences", "G1", "G2", "G3", "tier", "tier_label", "adtv",
            "C1", "C2", "C3", "C4", "C5"]
    out = df[cols].sort_values(["tier", "studytime", "G3"],
                               ascending=[True, False, False]) \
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
        "tier1_studytime_threshold": t1_thr,
        "criterion_mapping": {
            "C1": "G3 (final grade, 0-20)",
            "C2": "volume share (studytime / total studytime)",
            "C3": "1 - failures/4 (academic standing; failures 0-4, "
                  "clipped at 0)",
            "C4": "1 - absences/93 (attendance; absences range 0-93 per "
                  "dataset documentation, clipped at 0)",
            "C5": "G3 - G1 (grade improvement over the year; may be "
                  "negative)",
        },
        "notes": [
            "Only student-por.csv (Portuguese subject, 649 students) is "
            "used. student-mat.csv (Mathematics subject) is NOT used — it "
            "is a separate subject cohort and mixing the two would "
            "double-count students who appear in both.",
            "studytime has only 4 distinct values (1-4), so tiers use "
            "rank-based volume bands with G3 as tiebreaker via "
            "mode_utils.assign_tiers; quantile cutoffs would collapse.",
            "No type-based Tier 6: tiers 1-5 only.",
            "Observed absences max in student-por.csv is 32 (dataset "
            "documentation range is 0-93); the C4 divisor 93 follows the "
            "documented range as specified.",
            "Observed failures max is 3 (documented range 0-4).",
            "Criterion values are raw (not rank scores); the scoring "
            "engine converts them to dataset-wide normalized rank scores, "
            "exactly as in synthetic mode.",
            "C2 (volume share) is kept at full float precision, NOT "
            "rounded to 4 decimals — at 4 decimals the small shares "
            "would collapse to ties.",
            "All five criteria are available in this dataset; no criterion "
            "is missing. There is no criterion that this dataset cannot "
            "support among C1-C5.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_CSV} ({len(out):,} students)")
    print(f"wrote {OUT_JSON}")
    print("tier sizes:", sizes)
    print("Tier 1 studytime threshold (98th percentile):", t1_thr)


if __name__ == "__main__":
    main()
