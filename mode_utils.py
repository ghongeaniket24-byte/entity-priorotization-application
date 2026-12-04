"""Shared helpers for the multi-industry real-data modes.

Every real-data mode produces the same entity-level extract shape the
scoring engine expects (entity_id, tier, tier_label, adtv, C1–C5 subset)
and a JSON aggregation report. This module holds the tiering rule so all
aggregation scripts apply it identically.

Tiering rule (mirrors the paper + the DataCo aggregation):
- Volume bands on the volume column using the paper's proportions
  (T1 top 2%, T2 next 20%, T3 next 15%, T4 next 35%, T5 remainder),
  applied by RANK, not by quantile cutoffs. Rank-based bands are used
  because real datasets have point masses (e.g. many entities with the
  same small volume) that collapse quantile cutoffs. Ties are broken by
  the secondary sort column, the way the paper's tiebreaker does
  (volume first).
- Optional type-based Tier 6: rows whose type column equals
  ``tier6_value`` go to Tier 6, UNLESS their volume is at or above the
  Tier 1 threshold (the paper's volume override). If no type column is
  given, tiers 1–5 only are produced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Cumulative proportions: T1 ends at 2%, T2 at 22%, T3 at 37%, T4 at 72%.
TIER_CUTS = {1: 0.02, 2: 0.22, 3: 0.37, 4: 0.72}


def assign_tiers(df: pd.DataFrame, volume_col: str,
                 secondary_col: str | None = None,
                 type_col: str | None = None,
                 tier6_value=None) -> pd.DataFrame:
    """Assign tiers 1–6 (or 1–5 when no type rule) by ranked volume.

    Returns a copy of df with integer ``tier`` and ``tier_label`` columns.
    Also returns the Tier 1 volume threshold in ``df.attrs`` as
    ``t1_threshold`` (the 98th percentile of the volume column).
    """
    out = df.copy()
    t1_thr = float(out[volume_col].quantile(0.98))
    is_t6 = pd.Series(False, index=out.index)
    if type_col is not None and tier6_value is not None:
        is_t6 = (out[type_col] == tier6_value) & \
            (out[volume_col] < t1_thr)
    out["tier"] = 6
    out.loc[~is_t6, "tier"] = -1  # placeholder for volume tiering
    vol = out[out["tier"] == -1].copy()
    sort_cols = [volume_col] + ([secondary_col] if secondary_col else [])
    vol = vol.sort_values(sort_cols, ascending=[False] * len(sort_cols))
    n_vol = len(vol)
    cuts = {t: int(round(p * n_vol)) for t, p in TIER_CUTS.items()}
    vol_tier = np.full(n_vol, 5, dtype=int)
    vol_tier[:cuts[1]] = 1
    vol_tier[cuts[1]:cuts[2]] = 2
    vol_tier[cuts[2]:cuts[3]] = 3
    vol_tier[cuts[3]:cuts[4]] = 4
    vol["tier"] = vol_tier
    out.loc[vol.index, "tier"] = vol["tier"].values
    out = out.sort_index()
    out["tier_label"] = "Tier " + out["tier"].astype(str)
    out.attrs["t1_threshold"] = t1_thr
    out.attrs["tier6_overridden_to_volume_tiers"] = int(
        (out[type_col] == tier6_value).sum() - int(is_t6.sum())) \
        if type_col is not None and tier6_value is not None else 0
    return out


def tier_sizes(df: pd.DataFrame) -> dict:
    """{tier: count} for the tiers present in df."""
    return {int(t): int((df["tier"] == t).sum())
            for t in sorted(df["tier"].unique())}
