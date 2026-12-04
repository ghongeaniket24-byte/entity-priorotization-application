"""Synthetic data generator for the P1 two-stage entity prioritization framework.

Replicates the paper's data-generating process (P1 §3.10, Table 1, Tables 7-8):
- 1,500 entity-location records, main seed 20260101 (replicates 101-120).
- Six tiers with the paper's tier sizes; ADTV log-uniform within volume-tier bands
  (Tier 6 type-based, lognormal, drawn independently — no volume override applied).
- Criteria C1, C2, C3, C5 from a Gaussian copula with the paper's latent
  correlations, plus modest tier shifts. C2/C3 are single composite indices.
  C4 (Operational Compliance) is NOT generated.

CALIBRATION CHOICES (not in the paper — see BUILD_LOG.md):
- ADTV band edges (paper states them qualitatively only).
- Tier-shift magnitudes (paper says "modest" without a number).
- Exact record-level reproduction is impossible from the paper alone; verification
  is on aggregate statistics, not individual records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

MAIN_SEED = 20260101
N_RECORDS = 1500

# Paper Table 9 rank bands -> tier sizes.
TIER_SIZES = {1: 30, 2: 300, 3: 225, 4: 525, 5: 225, 6: 195}

# Entity types per tier (paper Table 1).
TIER_TYPES = {
    1: "Enterprise; Large Brand",
    2: "Established Brand; Mid-Market",
    3: "Growth-Stage Brand",
    4: "Small Brand",
    5: "Small Volume; Any",
    6: "Aggregated; Intermediary",
}
TIER_LABELS = {1: "Tier 1", 2: "Tier 2", 3: "Tier 3", 4: "Tier 4", 5: "Tier 5", 6: "Tier 6"}

# CALIBRATION CHOICE: ADTV band edges (parcels/day). The paper's Table 1 gives these
# qualitatively only ("Highest volume", "High volume", ...). Edges chosen to be
# consistent with the exemplar ADTVs (E-A 12,978 T1; E-B 38,263 T1; E-C 10,438 T1;
# E-D 6,522 T2; E-E 3,977 T2; E-G 398 T4; E-F 7,260 T6) and with three Tier 6
# records exceeding the Tier 1 threshold.
ADTV_BANDS = {
    1: (10_000.0, 50_000.0),
    2: (3_000.0, 10_000.0),
    3: (1_000.0, 3_000.0),
    4: (300.0, 1_000.0),
    5: (50.0, 300.0),
}
# Tier 6: lognormal (median, sigma). Drawn independently; no volume override applied.
# Sigma 0.75 calibrated so ~3 of 195 Tier 6 records exceed the Tier 1 threshold
# (10,000) — the paper states three such records (sigma 1.0 gave 10).
TIER6_LOGN_MEDIAN = 2_000.0
TIER6_LOGN_SIGMA = 0.75

# Paper §3.10: Gaussian copula latent correlations, order (C1, C2, C3, C5).
CRITERIA = ["C1", "C2", "C3", "C5"]
LATENT_CORR = np.array([
    [1.00, 0.30, 0.70, 0.30],   # C1
    [0.30, 1.00, 0.25, 0.20],   # C2
    [0.70, 0.25, 1.00, 0.60],   # C3
    [0.30, 0.20, 0.60, 1.00],   # C5
])

# CALIBRATION CHOICE: "modest tier shifts" (paper gives no magnitude).
# Additive shifts in latent-Gaussian (Z) space, per tier.
TIER_SHIFTS = {1: 0.25, 2: 0.12, 3: 0.00, 4: -0.08, 5: -0.15, 6: -0.20}


def _loguniform(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    """Log-uniform draws on [lo, hi]."""
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))


def generate_dataset(seed: int = MAIN_SEED, shift_scale: float = 1.0) -> pd.DataFrame:
    """Generate the 1,500-record synthetic dataset for a given seed.

    shift_scale multiplies the tier shifts (1.0 = the documented calibration
    values). Exposed for verification tuning only; the app uses 1.0.

    Returns a DataFrame with columns: entity_id, tier, tier_label, entity_type,
    adtv, C1, C2, C3, C5 (criterion values in (0, 1); higher = better).
    """
    rng = np.random.default_rng(seed)
    tiers = np.concatenate([
        np.full(TIER_SIZES[t], t, dtype=int) for t in sorted(TIER_SIZES)
    ])
    n = len(tiers)
    assert n == N_RECORDS

    # --- ADTV ---
    adtv = np.empty(n)
    for t in sorted(TIER_SIZES):
        mask = tiers == t
        if t == 6:
            adtv[mask] = rng.lognormal(
                mean=np.log(TIER6_LOGN_MEDIAN), sigma=TIER6_LOGN_SIGMA,
                size=int(mask.sum()))
        else:
            lo, hi = ADTV_BANDS[t]
            adtv[mask] = _loguniform(rng, lo, hi, int(mask.sum()))

    # --- Criteria via Gaussian copula + tier shifts ---
    # Sample latent normals with the paper's correlation matrix.
    L = np.linalg.cholesky(LATENT_CORR)
    z = rng.standard_normal(size=(n, 4)) @ L.T
    # Modest tier shifts in Z-space (calibration choice), scaled.
    shifts = np.array([TIER_SHIFTS[int(t)] * shift_scale for t in tiers])
    z = z + shifts[:, None]
    # Copula uniforms -> criterion values in (0, 1). Higher = better for all four.
    u = norm.cdf(z)
    # Guard against exact 0/1 (cannot occur for finite Z, but be safe).
    u = np.clip(u, 1e-9, 1 - 1e-9)

    df = pd.DataFrame({
        "entity_id": [f"E-{i + 1:04d}" for i in range(n)],
        "tier": tiers,
        "tier_label": [TIER_LABELS[int(t)] for t in tiers],
        "entity_type": [TIER_TYPES[int(t)] for t in tiers],
        "adtv": np.round(adtv, 0),
    })
    for j, c in enumerate(CRITERIA):
        df[c] = u[:, j]
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.head(3).to_string())
    print(df.groupby("tier")["adtv"].agg(["count", "min", "max"]).to_string())
    print("Tier 6 records above Tier 1 threshold (10,000):",
          int(((df["tier"] == 6) & (df["adtv"] > 10_000)).sum()))
