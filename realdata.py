"""Real-data mode: the DataCo supply-chain dataset, aggregated to customers.

Loads data/dataco_customers.csv (built by aggregate_dataco.py from the raw
DataCoSupplyChainDataset.csv, which is NOT committed). Entities = customers.
See BUILD_LOG.md for the licence note (Mendeley CC BY 4.0 is authoritative;
the Kaggle mirror lists CC0) and the criterion mapping.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scoring import BASELINE_WEIGHTS_5, CRITERIA_5, SCENARIOS_5

HERE = Path(__file__).resolve().parent
CUSTOMERS_CSV = HERE / "data" / "dataco_customers.csv"
REPORT_JSON = HERE / "data" / "dataco_aggregation_report.json"

CRITERIA = CRITERIA_5
BASELINE_WEIGHTS = BASELINE_WEIGHTS_5
SCENARIOS = SCENARIOS_5

CRITERION_LABELS = {
    "C1": "C1 · Cost Effectiveness (mean profit ratio)",
    "C2": "C2 · Outbound Transportation Capacity — proxy (volume share)",
    "C3": "C3 · Facility Handling Capacity — proxy (avg order size)",
    "C4": "C4 · Operational Compliance (1 − cancellation rate)",
    "C5": "C5 · Delivery Performance (on-time rate)",
}

MODE_LABEL = "Real data — DataCo supply chain"
MODE_NOTE = (
    "Source: DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS "
    "(Constante, Silva & Pereira 2019), Mendeley Data "
    "DOI 10.17632/8gx2fvg2k6.5, 180,519 order lines, 65,752 orders, "
    "20,652 customers, 2015-01-01 to 2018-01-31. Licence: CC BY 4.0 "
    "(attribution required; the Kaggle mirror lists CC0 — see README). "
    "Caveat: the dataset's collection process is not fully documented; it is "
    "a widely used public teaching dataset. These are real-data results for "
    "this dataset — they are NOT the paper's results and are shown separately "
    "from the synthetic (paper) mode."
)


def load_customers() -> pd.DataFrame:
    """Load the aggregated customer-level extract.

    Returns a DataFrame with the same shape the scoring engine expects:
    entity_id, tier, tier_label, adtv (total quantity), C1–C5.
    """
    df = pd.read_csv(CUSTOMERS_CSV)
    # Keep only the columns the engine needs, plus useful display fields.
    keep = ["entity_id", "customer_id", "segment", "tier", "tier_label",
            "adtv", "total_quantity", "order_count", "line_count",
            "total_sales", "C1", "C2", "C3", "C4", "C5",
            "mean_profit_ratio", "cancel_rate", "ontime_rate",
            "first_order", "last_order"]
    return df[[c for c in keep if c in df.columns]].copy()


def load_report() -> dict:
    """Load the aggregation report (mapping, tier sizes, band edges)."""
    return json.loads(REPORT_JSON.read_text())
