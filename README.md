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
- **Real-data mode — seven industries.** The same engine run on real
  public datasets, one per industry (see "Real data — sources and
  licences" below): supply chain (DataCo, 20,652 customers), manufacturing
  (AI4I 2020, 10,000 machines), online retail (Online Retail II,
  customers), transportation (Bike Sharing, 731 days), finance (credit-card
  clients, 30,000 cardholders), education (student performance, 649
  students), healthcare (diabetes care, ~71,500 patients). Each dataset is
  aggregated to entity level with the framework's criteria mapped honestly
  per industry; criteria a dataset cannot support are labelled "not
  available", never invented. Results are shown separately and labelled —
  they are **not** the paper's results.
- **Outcomes tab ("What improves").** For every mode, the framework ranking
  is compared against a naive volume-only ranking on the same entities:
  mean C1 of the priority list, high-value entities rescued, priority-list
  overlap, Tier 1 concentration, and Monte Carlo stability — plus a
  cross-industry comparison table. Every number is computed from the data.
  Time or cost saved is **not** in the data, so no number is claimed for it.
  The tab also shows where the highest-value entities live by tier, so the
  cost of the hard tier-first constraint is visible, not hidden.

## Run it locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Or open the public demo (Streamlit Cloud):
https://fqs34shmhqkm96psfebgdm.streamlit.app/

## Files

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit app (12 tabs) |
| `generator.py` | Paper-faithful synthetic data generator (seed 20260101) |
| `scoring.py` | Rank-based scoring, tier-first ranking, scenario weights |
| `montecarlo.py` | Monte Carlo stability analysis + 20-replicate check |
| `industries.py` | Registry of the 7 real-data industry modes (labels, licences, loaders) |
| `mode_utils.py` | Shared tier-assignment helper for the aggregation scripts |
| `outcomes.py` | Before/after comparison: framework vs naive volume-only ranking |
| `compute_outcomes.py` | Precomputes `data/outcomes_summary.json` for all modes |
| `realdata.py` | DataCo mode: criterion labels, weights, licence note |
| `aggregate_dataco.py` | Builds `data/dataco_customers.csv` from the raw DataCo CSV |
| `aggregate_ai4i.py` | Builds `data/ai4i_entities.csv` from the raw AI4I CSV |
| `aggregate_retail.py` | Builds `data/retail_entities.csv` from the raw Online Retail II xlsx |
| `aggregate_bike.py` | Builds `data/bike_entities.csv` from the raw Bike Sharing day/hour CSVs |
| `aggregate_credit.py` | Builds `data/credit_entities.csv` from the raw credit-card xls |
| `aggregate_student.py` | Builds `data/student_entities.csv` from the raw student-por CSV |
| `aggregate_diabetes.py` | Builds `data/diabetes_entities.csv` from the raw diabetic_data CSV |
| `verify.py` | Headless verification of all paper targets (synthetic + real) |
| `data/dataco_customers.csv` | Aggregated customer-level extract (20,652 rows, 4.4 MB) |
| `data/ai4i_entities.csv` | Aggregated machine-level extract (10,000 rows) |
| `data/retail_entities.csv` | Aggregated customer-level extract |
| `data/bike_entities.csv` | Aggregated day-level extract (731 rows) |
| `data/credit_entities.csv` | Aggregated cardholder-level extract (30,000 rows) |
| `data/student_entities.csv` | Aggregated student-level extract (649 rows) |
| `data/diabetes_entities.csv` | Aggregated patient-level extract |
| `data/*_aggregation_report.json` | Aggregation provenance per dataset (counts, tier sizes, mapping) |
| `data/outcomes_summary.json` | Precomputed before/after outcomes + cross-industry table |
| `BUILD_LOG.md` | Running build log: paper facts, calibration choices, verification results, known deviations |

## Real data — sources and licences

Every real-data mode is a real public dataset, aggregated to entity level
by its `aggregate_<key>.py` script. The raw files (up to ~96 MB) are
**not** committed; only the small extracts (< 5 MB each) and the JSON
aggregation reports are. To rebuild an extract, download the raw file
into `data/` and run its aggregation script (each script's docstring and
its report JSON give the exact mapping).

| Industry | Dataset (entities) | Licence | Source |
| --- | --- | --- | --- |
| Supply chain | DataCo SMART SUPPLY CHAIN (20,652 customers) | CC BY 4.0 | Mendeley Data, DOI [10.17632/8gx2fvg2k6.5](https://doi.org/10.17632/8gx2fvg2k6.5) (Constante, Silva & Pereira, 2019). The Kaggle mirror lists CC0; the Mendeley deposit is authoritative. |
| Manufacturing | AI4I 2020 Predictive Maintenance (10,000 machines) | CC BY 4.0 | UCI Machine Learning Repository, dataset 601. https://archive.ics.uci.edu/dataset/601 |
| Online retail | Online Retail II (customers, 2009–2011) | CC BY 4.0 | UCI Machine Learning Repository, dataset 502 (Chen, 2015). https://archive.ics.uci.edu/dataset/502 |
| Transportation | Bike Sharing (731 days, 2011–2012) | CC BY 4.0 | UCI Machine Learning Repository, dataset 275 (Fanaee-T & Gama, 2013). https://archive.ics.uci.edu/dataset/275 |
| Finance | Default of Credit Card Clients (30,000 cardholders) | CC BY 4.0 | UCI Machine Learning Repository, dataset 350 (Yeh & Lien, 2009). https://archive.ics.uci.edu/dataset/350 |
| Education | Student Performance, Portuguese subject (649 students) | CC BY 4.0 | UCI Machine Learning Repository, dataset 320 (Cortez & Silva, 2008). https://archive.ics.uci.edu/dataset/320 |
| Healthcare | Diabetes 130-US hospitals 1999–2008 (patients) | CC BY 4.0 | UCI Machine Learning Repository, dataset 296 (Strack et al., 2014). https://archive.ics.uci.edu/dataset/296 |

All licences were verified on the authoritative source page (Mendeley
deposit for DataCo; the UCI dataset page for the other six, each stating
"Creative Commons Attribution 4.0 International"). Use and redistribution
are permitted with attribution; full citations are in the app's Data tab
and in each `*_aggregation_report.json`.

**How the criteria map (honest, per industry).** The framework's slots
C1–C5 are filled with domain-appropriate measures; where a dataset cannot
support a criterion it is labelled "not available", never invented:
- DataCo: C1 mean profit ratio; C2 volume share; C3 avg order size;
  C4 1 − cancellation rate; C5 on-time rate.
- AI4I: C1 rotational speed (throughput); C2 tool-wear share; C3 torque
  (load capacity); C4 1 − machine failure. C5 not available (no delivery
  concept).
- Retail II: C1 mean unit price; C2 volume share; C3 avg order size;
  C4 1 − cancellation rate. C5 not available (no delivery dates).
- Bike Sharing: C1 registered share; C2 rentals share; C3 demand spread
  (1 − peak-hour share, from the hourly file); C4 weather suitability.
  C5 not available (no delivery concept).
- Credit: C1 repayment ratio (paid / billed); C2 credit-limit share;
  C3 avg monthly bill; C4 1 − default; C5 on-time payment rate.
- Student: C1 final grade (G3); C2 study-time share; C3 academic standing
  (1 − failures/4); C4 attendance (1 − absences/93); C5 grade improvement
  (G3 − G1).
- Diabetes: C1 care intensity (mean procedures per encounter); C2
  hospital-days share; C3 avg stay length; C4 1 − readmission rate;
  C5 share of encounters with no preceding emergency visit.

**Baseline weights per mode.** The paper's 5-criterion baseline is
C1 0.40 / C2 0.20 / C3 0.20 / C4 0.10 / C5 0.10. When a mode lacks a
criterion, the remaining weights are renormalized to sum to 1.0 (see
`scoring.weights_for` / `scenarios_for`), preserving the ordinal scheme.

**Caveats.** These are public teaching datasets, not production data: the
DataCo collection process is not fully documented; the diabetes data are
de-identified; the student data cover one school cohort. Results are
descriptive of each dataset, not of the paper's synthetic validation.
One structural finding the Outcomes tab surfaces: in DataCo the
highest-profit-ratio customers sit in the low tiers, so the tier-first
rule keeps them out of the priority list — the cost of the hard tier
constraint, stated rather than hidden.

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

The synthetic generator, the aggregated extracts for all seven public
datasets, and the aggregation scripts are published here. The paper's
Data Availability statement currently says the generator is available
"on reasonable request"; this repo upgrades that to a link.

To regenerate the precomputed outcomes (after any extract changes):

```bash
python3 compute_outcomes.py
```

This writes `data/outcomes_summary.json` (per-mode before/after metrics
+ cross-industry table), which the Outcomes tab renders.

## Authors

Aniket Ghonge (Amazon; Western Michigan University) and Anushka Dwivedi
(co-author of the underlying paper). The dashboard is a research
prototype built for the paper's supplementary material.
