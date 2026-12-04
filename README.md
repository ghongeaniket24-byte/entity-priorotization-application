# Entity Prioritization — Decision Support Dashboard

A Streamlit reference implementation of the two-stage multi-criteria
decision framework for entity prioritization in capacity-constrained
networks (Ghonge & Dwivedi, SSRN working paper 7559098).

**This is a research prototype, not a deployed production system and not
real-world validation of the framework.** It reproduces the paper's
synthetic-data results and lets you explore the framework interactively.

## What it does

- **Synthetic mode (default, paper-faithful).** Regenerates the paper's
  1,500-entity dataset from its stated spec (seed 20260101): six tiers,
  Gaussian-copula criteria C1/C2/C3/C5 with the paper's latent
  correlations, baseline weights 4/9, 2/9, 2/9, 1/9 (C4 unpopulated).
  Tier-first ranking, weight sliders, paper scenarios A/B/C, Monte Carlo
  stability analysis, Pareto frontier, capacity concentration, weight
  sensitivity, a parser-first conversational query interface, CSV upload,
  and a verification panel that shows the paper's numbers next to this
  build's computed values — including the known deviations, not hidden.
- **Real-data mode (DataCo supply chain).** The same engine run on a
  public teaching dataset: 20,652 customers aggregated from 180,519 order
  lines (2015–2018). Entities = customers; volume = total quantity;
  C1 = mean profit ratio; C2 = volume share; C3 = average order size;
  C4 = 1 − cancellation rate; C5 = on-time rate. Tiers are volume bands
  plus a type-based Tier 6 (Home Office segment). Results are shown
  separately and labelled — they are **not** the paper's results.

## Run it locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Or open the public demo (Streamlit Cloud): link to be added once deployed.

## Files

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit app (11 tabs) |
| `generator.py` | Paper-faithful synthetic data generator (seed 20260101) |
| `scoring.py` | Rank-based scoring, tier-first ranking, scenario weights |
| `montecarlo.py` | Monte Carlo stability analysis + 20-replicate check |
| `realdata.py` | Real-data mode: criterion labels, weights, licence note |
| `aggregate_dataco.py` | Builds `data/dataco_customers.csv` from the raw DataCo CSV |
| `verify.py` | Headless verification of all paper targets (synthetic + real) |
| `data/dataco_customers.csv` | Aggregated customer-level extract (20,652 rows, 4.4 MB) |
| `data/dataco_aggregation_report.json` | Aggregation provenance (counts, tier sizes, column mapping) |
| `BUILD_LOG.md` | Running build log: paper facts, calibration choices, verification results, known deviations |

## Real data — source and licence

DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS (DataCo Global).
Source: Mendeley Data, DOI [10.17632/8gx2fvg2k6.5](https://doi.org/10.17632/8gx2fvg2k6.5)
(Constante, Silva & Pereira, 2019); Kaggle mirror
`shashwatwork/dataco-smart-supply-chain-for-big-data-analysis`.

**Licence: CC BY 4.0** (the Mendeley deposit is authoritative; the Kaggle
mirror lists CC0). Use and redistribution are permitted with attribution.

The raw ~96 MB CSV is **not** committed. To rebuild the extract:

1. Download `DataCoSupplyChainDataset.csv` from Mendeley Data (or Kaggle)
   into `data/`.
2. Run `python3 aggregate_dataco.py`.

The dataset's collection process is not fully documented; it is a widely
used public teaching dataset.

## Verification (synthetic mode)

Run `python3 verify.py` (full: 1,000-iteration Monte Carlo + 20 replicates)
or `python3 verify.py --quick` (correlations, scenarios, dominance only).

Results (full run, Dec 3, 2026): cross-tier violations 0; anchor top-3
retention 96.9% (paper 99.4%); anchor worst rank 5 (paper 5); WTRD 10.0%
of tier size (paper 9.7%); within-tier ρ 0.86–0.92 (paper 0.88–0.89);
scenario Spearman A 0.995 / B 0.999 / C 0.997 (paper 0.996 / 0.999 /
0.997); replicate top-3 mean 0.884 (paper 0.90), rank-1 mean 0.681
(paper 0.60).

**Known deviation (shown in the app):** the main run's anchor rank-1
retention is 17.0% vs the paper's 78.1% (mean rank 2.03 vs 1.41).
The anchor is a single-entity statistic, highly sensitive to the specific
draw; the paper's own 20 replicates span rank-1 retention 0.09–1.00, so
17% is inside the paper's own reported variability. A tier-shift scan
(scales 0–2×) moved retention only 16.5–21.9%, so the generator cannot be
tuned to the paper's value without inventing generator details — the exact
draw is underdetermined by the paper (ADTV band edges and RNG order are
not stated). All aggregate statistics reproduce.

## Data availability

The synthetic generator, the aggregated DataCo extract, and the
aggregation script are published here. The paper's Data Availability
statement currently says the generator is available "on reasonable
request"; this repo upgrades that to a link.

## Authors

Aniket Ghonge (Amazon; Western Michigan University) and Anushka Dwivedi
(co-author of the underlying paper). The dashboard is a research
prototype built for the paper's supplementary material.
