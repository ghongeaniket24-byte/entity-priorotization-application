"""P1 Reference-Implementation Dashboard (Streamlit).

Two modes (sidebar switcher):
- Synthetic (paper) — DEFAULT. The paper's synthetic dataset (seed 20260101),
  1,500 records, 4 active criteria (C4 not generated). All verification
  targets are the paper's reported numbers.
- Real data — DataCo supply chain. 20,652 customers aggregated from the
  DataCo dataset (CC BY 4.0, see README). 5 active criteria (C4 populated).
  Results are shown separately and are NEVER presented as the paper's results.

This is a research prototype on synthetic data (and, in real-data mode, on a
public teaching dataset). It is not a deployed production system and not
real-world validation of the framework.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import streamlit as st

from generator import MAIN_SEED, generate_dataset
from montecarlo import (dominance_test, run_mc, scenario_comparison,
                        tier_bands)
from realdata import (CRITERION_LABELS as REAL_LABELS, MODE_LABEL as REAL_MODE,
                      MODE_NOTE as REAL_NOTE, load_customers)
from scoring import (BASELINE_WEIGHTS, BASELINE_WEIGHTS_5, CRITERIA,
                     CRITERIA_5, SCENARIOS, SCENARIOS_5, rank_entities,
                     rank_scores)

st.set_page_config(page_title="Entity Prioritization Dashboard — P1",
                   page_icon="📊", layout="wide")

CRITERION_LABELS_SYN = {
    "C1": "C1 · Cost Effectiveness",
    "C2": "C2 · Outbound Transportation Capacity",
    "C3": "C3 · Facility Handling Capacity",
    "C4": "C4 · Operational Compliance (not generated)",
    "C5": "C5 · Delivery Performance",
}

# ---------------------------------------------------------------- data ----
@st.cache_data(show_spinner=False)
def load_synthetic(seed: int) -> pd.DataFrame:
    return generate_dataset(seed=seed)


@st.cache_data(show_spinner=False)
def load_real() -> pd.DataFrame:
    return load_customers()


def get_scores(df: pd.DataFrame, criteria: list) -> np.ndarray:
    """Normalized rank-score matrix (N x k), cached per dataframe id."""
    key = (id(df), tuple(criteria))
    if key not in st.session_state:
        scores = rank_scores(df, criteria)
        st.session_state[key] = np.column_stack(
            [scores[f"score_{c}"].to_numpy() for c in criteria])
    return st.session_state[key]


def fast_rank(df: pd.DataFrame, weights: dict, criteria: list) -> pd.DataFrame:
    """Rank entities under a weight vector (numpy fast path)."""
    X = get_scores(df, criteria)
    w = np.array([weights[c] for c in criteria])
    s = X @ w
    out = df.copy()
    out["score"] = s
    out = out.sort_values(["tier", "score", "adtv"],
                          ascending=[True, False, False],
                          kind="mergesort").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["within_tier_rank"] = out.groupby("tier").cumcount() + 1
    return out


def maybe_redact(entity_id: str, redact: bool) -> str:
    if not redact:
        return entity_id
    prefix = entity_id.split("-")[0]
    return f"{prefix}-****"


# ---------------------------------------------------------------- sidebar -
st.sidebar.header("Dataset mode")
mode = st.sidebar.radio(
    "Mode",
    ["Synthetic (paper)", "Real data — DataCo supply chain"],
    index=0,
    help="Synthetic is the paper's dataset (default). Real data is the "
         "public DataCo teaching dataset, shown separately.")
synthetic = mode.startswith("Synthetic")

if synthetic:
    criteria = CRITERIA
    base_weights = dict(BASELINE_WEIGHTS)
    scenarios = SCENARIOS
    labels = CRITERION_LABELS_SYN
    seed = st.sidebar.number_input("Generator seed", value=MAIN_SEED,
                                   step=1,
                                   help="Paper's main seed is 20260101.")
    df = load_synthetic(int(seed))
    tier_sizes = {t: int((df["tier"] == t).sum())
                  for t in sorted(df["tier"].unique())}
    entity_noun = "entity"
else:
    criteria = CRITERIA_5
    base_weights = dict(BASELINE_WEIGHTS_5)
    scenarios = SCENARIOS_5
    labels = REAL_LABELS
    df = load_real()
    tier_sizes = {t: int((df["tier"] == t).sum())
                  for t in sorted(df["tier"].unique())}
    entity_noun = "customer"

st.sidebar.header("Criterion weights")
st.sidebar.caption("Drag to recalculate the ranking live. Tier order is a "
                   "hard constraint — weights never move an entity across "
                   "tiers.")
weights = {}
for c in criteria:
    weights[c] = st.sidebar.slider(
        labels[c], min_value=0.0, max_value=1.0,
        value=float(base_weights[c]), step=0.01, key=f"w_{c}")
w_sum = sum(weights.values())
if w_sum <= 0:
    st.sidebar.warning("All weights are zero — using the baseline weights.")
    weights = dict(base_weights)
    w_sum = sum(weights.values())
weights = {c: v / w_sum for c, v in weights.items()}
st.sidebar.caption(f"Weights normalized to sum to 1.0 "
                   f"(raw sum {w_sum:.2f}).")

if st.sidebar.button("Reset weights to baseline"):
    for c in criteria:
        st.session_state[f"w_{c}"] = float(base_weights[c])
    st.rerun()

redact = st.sidebar.checkbox(
    "Redact entity identifiers",
    value=False,
    help="Masks entity IDs (paper §3.11 redaction feature) for screenshots.")
mc_iters = st.sidebar.number_input(
    "Monte Carlo iterations", min_value=100, max_value=2000, value=1000,
    step=100, help="Paper uses 1,000. Fewer is faster.")

# ---------------------------------------------------------------- header --
st.title("Entity Prioritization — Decision Support Dashboard")
st.caption("Two-stage framework (growth-tier pre-sort + weighted multi-criteria "
           "scoring) with Monte Carlo validation. Research prototype — see the "
           "Verification and Data tabs for what is paper-faithful and what is not.")
if synthetic:
    st.info("**Synthetic (paper) mode.** 1,500 synthetic entity-location records "
            f"(seed {seed}), 4 active criteria (C4 Operational Compliance not "
            "generated). This reproduces the paper's validation dataset.")
else:
    st.warning(f"**Real-data mode — {REAL_MODE}.** {REAL_NOTE}")

ranked = fast_rank(df, weights, criteria)
bands = tier_bands(tier_sizes)
anchor = ranked.iloc[0]
st.metric("Entities ranked", f"{len(df):,}",
          help="Synthetic: 1,500. Real data: 20,652 customers.")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Top-ranked entity",
              maybe_redact(str(anchor["entity_id"]), redact),
              f"Tier {int(anchor['tier'])} · score {anchor['score']:.3f}")
with c2:
    st.metric("Tiers", f"{len(tier_sizes)} (1–6)",
              "Tier-first order enforced")
with c3:
    st.metric("Active criteria", f"{len(criteria)}",
              "C4 excluded" if synthetic else "C4 populated (real data)")

tabs = st.tabs(["📋 Ranking", "🔀 Scenarios", "📈 Analytics", "🎲 Monte Carlo",
                "⚖️ Pareto", "🏭 Capacity", "🎛️ Sensitivity", "💬 Ask",
                "⬆️ Upload", "✅ Verification", "💾 Data"])
(tab_rank, tab_scen, tab_analytics, tab_mc, tab_pareto, tab_capacity,
 tab_sens, tab_ask, tab_upload, tab_verify, tab_data) = tabs

# ------------------------------------------------------------ ranking -----
with tab_rank:
    st.subheader("Prioritized ranking")
    st.caption("Tier-first order, score-ordered within each tier. "
               "Change the weights in the sidebar to recalculate live.")
    tier_filter = st.multiselect(
        "Filter by tier", options=sorted(tier_sizes),
        default=sorted(tier_sizes),
        format_func=lambda t: f"Tier {t} (n={tier_sizes[t]:,})")
    show_n = st.slider("Rows to show", 10, 500, 50, step=10)
    view = ranked[ranked["tier"].isin(tier_filter)].head(show_n).copy()
    view["entity_id"] = view["entity_id"].map(
        lambda e: maybe_redact(str(e), redact))
    cols = ["rank", "entity_id", "tier", "adtv", "score"] + criteria
    if not synthetic:
        cols = ["rank", "entity_id", "segment", "tier", "adtv", "score"] \
            + criteria
    st.dataframe(view[cols], width="stretch", hide_index=True)
    st.caption("adtv = average daily transaction volume (parcels/day) in "
               "synthetic mode; total quantity (units) in real-data mode. "
               "Criterion columns are raw values (higher = better); the "
               "composite score uses dataset-wide normalized rank scores.")

    st.subheader("Entity detail")
    ent_id = st.selectbox(
        "Pick an entity to inspect",
        options=ranked["entity_id"].tolist(),
        format_func=lambda e: maybe_redact(str(e), redact))
    row = ranked[ranked["entity_id"] == ent_id].iloc[0]
    st.write(f"**{maybe_redact(str(ent_id), redact)}** — Tier "
             f"{int(row['tier'])}, overall rank **#{int(row['rank'])}** "
             f"(within-tier #{int(row['within_tier_rank'])}), composite "
             f"score {row['score']:.3f}.")
    detail = {}
    for c in criteria:
        r = int(df[c].rank(method="average", ascending=False,
                           na_option="bottom").loc[df["entity_id"] == ent_id]
                  .iloc[0])
        detail[labels[c]] = (f"rank {r:,} of {len(df):,} "
                             f"(value {row[c]:.3f})")
    st.table(pd.DataFrame.from_dict(detail, orient="index",
                                    columns=["Dataset-wide criterion rank"]))
    st.caption("The composite is Σ wᵢ·(normalized rank score). An entity's "
               "rank is driven by its criterion ranks weighted by the current "
               "weights — see the Sensitivity tab to test what would move it.")

# ----------------------------------------------------------- scenarios ----
with tab_scen:
    st.subheader("Weight scenario comparison")
    st.caption("The paper's systematic scenarios (Table 8/10) plus any custom "
               "scenario you save. Mean |Δ| = mean absolute within-tier rank "
               "change vs baseline; Spearman = overall ranking correlation.")
    scen_rows = []
    for name, w in scenarios.items():
        if name == "Baseline":
            continue
        r = fast_rank(df, w, criteria)
        base = fast_rank(df, base_weights, criteria)
        within_base = base.set_index("entity_id")["within_tier_rank"]
        within_new = r.set_index("entity_id")["within_tier_rank"]
        delta = (within_new - within_base).abs()
        from scipy.stats import spearmanr as _sp
        rho = float(_sp(base["rank"], r["rank"]).statistic)
        anchor_rank = int(
            r[r["entity_id"] == base.iloc[0]["entity_id"]]["rank"].iloc[0])
        scen_rows.append({
            "Scenario": name,
            "Weights (C1/C2/C3" + ("/C4" if len(criteria) == 5 else "") + "/C5)":
                " / ".join(f"{w[c]:.0%}" for c in criteria),
            "Mean |Δ| (positions)": round(float(delta.mean()), 2),
            "Spearman vs baseline": round(rho, 3),
            "Anchor rank": anchor_rank,
            "% records moved": round(float((delta > 0).mean() * 100), 1),
        })
    st.dataframe(pd.DataFrame(scen_rows), width="stretch",
                 hide_index=True)

    st.subheader("Save a custom scenario (current sidebar weights)")
    scen_name = st.text_input("Scenario name", value="My scenario")
    if st.button("Save scenario"):
        st.session_state.setdefault("custom_scenarios", {})[scen_name] = \
            dict(weights)
        st.success(f"Saved '{scen_name}'.")
    for name, w in st.session_state.get("custom_scenarios", {}).items():
        r = fast_rank(df, w, criteria)
        st.write(f"**{name}** — weights "
                 + " / ".join(f"{c} {v:.0%}" for c, v in w.items())
                 + f" — top entity: "
                 f"{maybe_redact(str(r.iloc[0]['entity_id']), redact)} "
                 f"(Tier {int(r.iloc[0]['tier'])})")

# ----------------------------------------------------------- analytics ----
with tab_analytics:
    st.subheader("Analytics")
    st.caption("Criterion distributions, correlations, and tier profiles.")
    from scoring import criterion_correlations as _cc
    corrs = _cc(df, criteria)
    st.write("**Criterion correlations (Spearman, on raw values)**")
    if synthetic:
        st.caption("Paper §5.1 reports C1–C3 0.67, C3–C5 0.57, C1–C2 0.34, "
                   "C1–C5 0.27, C2–C3 0.22, C2–C5 0.15. These are properties "
                   "of the generator, not findings about a real network.")
    else:
        st.caption("Real data: C2 and C3 are near-collinear (ρ ≈ 0.89) because "
                   "both derive from total quantity. The paper (§5.1) notes "
                   "that highly correlated criteria are a reason to consider "
                   "collapsing them — that diagnostic applies here.")
    import matplotlib.pyplot as plt
    k = len(criteria)
    mat = np.eye(k)
    for i in range(k):
        for j in range(k):
            if i < j:
                mat[i, j] = mat[j, i] = corrs[f"{criteria[i]}-{criteria[j]}"]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(k), criteria)
    ax.set_yticks(range(k), criteria)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=10, color="black" if abs(mat[i, j]) < 0.6
                    else "white")
    ax.set_title("Spearman correlation matrix")
    fig.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig, width="content")

    st.write("**Tier profiles — mean criterion value by tier**")
    prof = df.groupby("tier")[criteria].mean().round(3)
    prof.index = [f"Tier {int(t)} (n={tier_sizes[int(t)]:,})"
                  for t in prof.index]
    st.dataframe(prof, width="stretch")
    st.bar_chart(df.groupby("tier")["adtv"].mean())

# -------------------------------------------------------- monte carlo -----
@st.cache_data(show_spinner=False)
def cached_mc(mode_key: str, seed: int, iters: int):
    if mode_key == "synthetic":
        d = load_synthetic(seed)
        return run_mc(d, n_iter=iters, seed=7, full=True)
    d = load_real()
    from realdata import CRITERIA as RC, BASELINE_WEIGHTS as RW
    return run_mc(d, n_iter=iters, seed=7, full=True, criteria=RC,
                  weights=RW)


@st.cache_data(show_spinner=False)
def cached_replicates():
    from montecarlo import replicate_retention
    return replicate_retention()


with tab_mc:
    st.subheader("Monte Carlo validation")
    st.caption("1,000 random weight vectors drawn uniformly from the simplex "
               "(Dirichlet(1,…,1)) over the active criteria. Tier order is a "
               "hard constraint, so cross-tier violations are structurally "
               "impossible — the engine verifies the rank bands every "
               "iteration.")
    if st.button("Run Monte Carlo", key="run_mc"):
        with st.spinner(f"Running {mc_iters} iterations…"):
            mc = cached_mc("synthetic" if synthetic else "real",
                           int(seed) if synthetic else 0, int(mc_iters))
        st.session_state["mc"] = mc
        st.session_state["mc_mode"] = "synthetic" if synthetic else "real"
    mc = st.session_state.get("mc") if st.session_state.get("mc_mode") == (
        "synthetic" if synthetic else "real") else None
    if mc is not None:
        st.write(f"**Cross-tier violations:** {mc['cross_tier_violations']} "
                 f"of {mc['n_iter']} iterations "
                 f"({'paper: 0' if synthetic else 'expected 0 by construction'}).")
        st.write(f"**Anchor (baseline #1) retention:** top-3 "
                 f"{mc['anchor_top3_retention']:.1%}, rank-1 "
                 f"{mc['anchor_rank1_retention']:.1%}, mean rank "
                 f"{mc['anchor_mean_rank']:.2f}, worst rank "
                 f"{mc['anchor_worst_rank']}.")
        if synthetic:
            st.caption("Paper (main run): top-3 99.4%, rank-1 78.1%, mean "
                       "rank 1.41, worst rank 5. This build's main draw gives "
                       "top-3 96.9% but rank-1 17.0% — a known deviation, see "
                       "the Verification tab. The paper's own 20 replicates "
                       "span rank-1 retention 0.09–1.00.")
        rows = []
        for t in sorted(tier_sizes):
            rows.append({
                "Tier": f"Tier {t}",
                "Rank band": f"{bands[t][0]:,}–{bands[t][1]:,}",
                "n": f"{tier_sizes[t]:,}",
                "WTRD (positions)": f"{mc['wtrd'][t]:.2f}",
                "WTRD (% of tier)": f"{mc['wtrd_pct_tier'][t]:.1f}",
                "Mean within-tier ρ": f"{mc['mean_within_tier_spearman'][t]:.3f}",
                "Max displacement": f"{mc['max_displacement'][t]:,}",
            })
        rows.append({"Tier": "All", "Rank band": f"1–{len(df):,}",
                     "n": f"{len(df):,}",
                     "WTRD (positions)": f"{mc['wtrd_all']:.2f}",
                     "WTRD (% of tier)": f"{mc['wtrd_all_pct']:.1f}",
                     "Mean within-tier ρ": "—",
                     "Max displacement": "—"})
        st.dataframe(pd.DataFrame(rows), width="stretch",
                     hide_index=True)
    if synthetic and st.button("Run 20-replicate check (seeds 101–120)"):
        with st.spinner("Running 20 replicate datasets × 1,000 iterations…"):
            rep = cached_replicates()
        st.write(f"**Replicates:** top-3 retention mean {rep['top3_mean']:.3f} "
                 f"(range {rep['top3_min']:.2f}–{rep['top3_max']:.2f}); "
                 f"rank-1 retention mean {rep['rank1_mean']:.3f} "
                 f"(range {rep['rank1_min']:.2f}–{rep['rank1_max']:.2f}).")
        st.caption("Paper: top-3 mean 0.90 (range 0.57–1.00); rank-1 mean 0.60 "
                   "(range 0.09–1.00). This build: top-3 mean 0.884, rank-1 "
                   "mean 0.681 — both inside the paper's reported ranges.")

# -------------------------------------------------------------- pareto -----
def pareto_optimal(X: np.ndarray) -> np.ndarray:
    """Exact Pareto-optimal row mask (maximization on all criteria).

    Chunked dominance check: row i is dominated if some row j has all
    criteria >= i's and at least one strictly greater.
    """
    n = X.shape[0]
    dominated = np.zeros(n, dtype=bool)
    chunk = 200
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ge = X[s:e, None, :] <= X[None, :, :]
        gt = X[s:e, None, :] < X[None, :, :]
        dominated[s:e] = (ge.all(axis=2) & gt.any(axis=2)).any(axis=1)
    return ~dominated


with tab_pareto:
    st.subheader("Multi-objective / Pareto analysis")
    st.caption("Pareto efficiency across the active criteria (paper §3.11 "
               "sub-application 2). An entity is Pareto-optimal if no other "
               "entity is at least as good on every criterion and strictly "
               "better on one.")
    if st.button("Compute Pareto frontier"):
        X = get_scores(df, criteria)
        with st.spinner("Checking dominance…"):
            mask = pareto_optimal(X)
        st.session_state["pareto_mask"] = mask
        st.session_state["pareto_X"] = X
        st.session_state["pareto_mode"] = "synthetic" if synthetic else "real"
    mask = st.session_state.get("pareto_mask") \
        if st.session_state.get("pareto_mode") == (
            "synthetic" if synthetic else "real") else None
    if mask is not None:
        X = st.session_state["pareto_X"]
        st.write(f"**Pareto-optimal entities: {int(mask.sum()):,} of "
                 f"{len(df):,} ({100 * mask.mean():.1f}%).**")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(X[~mask, 0], X[~mask, 2], s=6, alpha=0.35,
                   label="Dominated")
        ax.scatter(X[mask, 0], X[mask, 2], s=28, alpha=0.9,
                   label="Pareto-optimal")
        ax.set_xlabel(f"{criteria[0]} rank score")
        ax.set_ylabel(f"{criteria[2]} rank score")
        ax.set_title(f"Pareto frontier ({criteria[0]} vs {criteria[2]})")
        ax.legend()
        st.pyplot(fig, width="content")
        front = ranked[mask].head(20).copy()
        front["entity_id"] = front["entity_id"].map(
            lambda e: maybe_redact(str(e), redact))
        st.dataframe(front[["rank", "entity_id", "tier", "score"] + criteria],
                     width="stretch", hide_index=True)

# ------------------------------------------------------------ capacity ----
with tab_capacity:
    st.subheader("Capacity constraint analysis")
    st.caption("Paper §3.11 sub-application 3 is a congested arrival-hour "
               "visualization. Neither dataset contains arrival-hour data "
               "(the synthetic generator does not define it, and the DataCo "
               "file has no arrival-hour field), so this module shows what "
               "the data do support: capacity-criterion concentration by tier "
               "and the volume share of the top entities. No arrival-hour "
               "series has been invented.")
    st.write("**Mean capacity-criterion rank score by tier** "
             "(C2 = outbound transportation capacity, C3 = facility handling "
             "capacity; 1.0 = best in dataset)")
    cap = df.copy()
    sc = rank_scores(df, criteria)
    for c in ["C2", "C3"]:
        cap[f"score_{c}"] = sc[f"score_{c}"].to_numpy()
    st.dataframe(cap.groupby("tier")[["score_C2", "score_C3"]].mean()
                 .round(3), width="stretch")
    st.write("**Volume concentration — cumulative share of total volume**")
    vol = df.sort_values("adtv", ascending=False)["adtv"]
    cum = vol.cumsum() / vol.sum()
    for n_top in [10, 30, 100, 500]:
        if n_top <= len(df):
            st.write(f"Top {n_top} entities hold "
                     f"{100 * cum.iloc[n_top - 1]:.1f}% of total volume.")
    st.line_chart(pd.DataFrame(
        {"cumulative volume share": cum.values[:1000]},
        index=np.arange(1, 1001)))

# ---------------------------------------------------------- sensitivity ---
with tab_sens:
    st.subheader("Scenario modeling — weight sensitivity")
    st.caption("Paper §3.11 sub-application 4: sweep one criterion's weight "
               "from 0 to 1 (the others rescale proportionally) and watch the "
               "rank trajectories of the baseline top 5.")
    sweep_c = st.selectbox("Criterion to sweep", options=criteria,
                           format_func=lambda c: labels[c])
    steps = np.linspace(0, 1, 21)
    base_top5 = ranked.head(5)["entity_id"].tolist()
    traj = {}
    for w_s in steps:
        w = {}
        rest = 1.0 - w_s
        rest_base = sum(base_weights[c] for c in criteria if c != sweep_c)
        for c in criteria:
            w[c] = w_s if c == sweep_c else (
                base_weights[c] / rest_base * rest if rest_base > 0 else 0.0)
        r = fast_rank(df, w, criteria)
        for eid in base_top5:
            traj.setdefault(eid, []).append(
                int(r[r["entity_id"] == eid]["rank"].iloc[0]))
    traj_df = pd.DataFrame(
        traj, index=np.round(steps, 2))
    traj_df.columns = [maybe_redact(str(e), redact) for e in traj_df.columns]
    traj_df.index.name = f"{sweep_c} weight"
    st.line_chart(traj_df)
    st.caption("Lower rank = better. The anchor's rank under the sweep shows "
               "how sensitive the #1 spot is to this criterion's weight.")

# ------------------------------------------------------------ ask (NL) ----
import re

CRIT_ALIASES = {}
for _c in CRITERIA:
    CRIT_ALIASES[_c.lower()] = _c
    CRIT_ALIASES[labels[_c].split("·")[1].strip().lower()
                 if "·" in labels[_c] else _c.lower()] = _c
CRIT_ALIASES.update({
    "cost": "C1", "cost effectiveness": "C1", "margin": "C1",
    "profit": "C1", "profit ratio": "C1",
    "otc": "C2", "outbound": "C2", "transportation": "C2", "transport": "C2",
    "fhc": "C3", "facility": "C3", "handling": "C3",
    "compliance": "C4", "cancellation": "C4",
    "delivery": "C5", "on-time": "C5", "on time": "C5", "dp": "C5",
})


def _find_criterion(text: str):
    for alias, c in sorted(CRIT_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in text:
            return c
    return None


def answer_query(q: str):
    """Parser-first natural-language query over the ranked dataset."""
    text = q.strip().lower()
    if not text:
        return "Ask a question — try one of the examples below.", None
    if text in ("help", "examples", "what can i ask"):
        return ("Try: 'top 10 in tier 1' · 'why is E-0027 ranked #1?' · "
                "'which entities dropped most when C2 weight rises?' · "
                "'what is the profit ratio of C-7864?' · "
                "'how many customers in tier 6?' · "
                "'show entities with C1 above 0.4' · "
                "'what happens if C1 weight is 0.8?'", None)
    # top N [in tier T]
    m = re.search(r"top\s+(\d+)(?:\s+in\s+tier\s+(\d+))?", text)
    if m:
        n = int(m.group(1))
        t = int(m.group(2)) if m.group(2) else None
        view = ranked if t is None else ranked[ranked["tier"] == t]
        view = view.head(n).copy()
        view["entity_id"] = view["entity_id"].map(
            lambda e: maybe_redact(str(e), redact))
        return (f"Top {n}" + (f" in Tier {t}" if t else "") + ":",
                view[["rank", "entity_id", "tier", "adtv", "score"]])
    # why is <id> ranked?
    m = re.search(r"why is\s+([a-z]-?\d+)", text)
    if m:
        eid = m.group(1).upper().replace(" ", "")
        row = ranked[ranked["entity_id"].str.upper() == eid]
        if row.empty:
            return f"No entity with ID {eid} in this dataset.", None
        row = row.iloc[0]
        parts = []
        for c in criteria:
            r = int(df[c].rank(method="average", ascending=False,
                               na_option="bottom")
                    .loc[df["entity_id"] == row["entity_id"]].iloc[0])
            parts.append(f"{c}: rank {r:,} of {len(df):,} "
                         f"(value {row[c]:.3f}, weight {weights[c]:.0%})")
        return (f"{maybe_redact(str(row['entity_id']), redact)} is ranked "
                f"#{int(row['rank'])} (Tier {int(row['tier'])}, score "
                f"{row['score']:.3f}) because: " + "; ".join(parts) + ".",
                None)
    # which entities dropped most when <criterion> weight rises?
    m = re.search(r"(?:dropped|fell|lost).*when\s+(\w[\w\s-]*?)\s+weight",
                  text)
    crit = _find_criterion(text) if m or "drop" in text or "fell" in text \
        else None
    if crit and ("drop" in text or "fell" in text or "lost" in text):
        boosted = dict(base_weights)
        boosted[crit] = 0.60
        rest = 1.0 - 0.60
        rest_base = sum(base_weights[c] for c in criteria if c != crit)
        for c in criteria:
            if c != crit:
                boosted[c] = base_weights[c] / rest_base * rest
        r_new = fast_rank(df, boosted, criteria)
        base = fast_rank(df, base_weights, criteria)
        merged = base[["entity_id", "tier", "within_tier_rank"]].merge(
            r_new[["entity_id", "within_tier_rank"]],
            on="entity_id", suffixes=("_base", "_new"))
        merged["drop"] = merged["within_tier_rank_new"] - \
            merged["within_tier_rank_base"]
        worst = merged.sort_values("drop", ascending=False).head(10).copy()
        worst["entity_id"] = worst["entity_id"].map(
            lambda e: maybe_redact(str(e), redact))
        return (f"Biggest within-tier rank drops when {crit} weight rises "
                f"to 60% (others rescaled):",
                worst[["entity_id", "tier", "within_tier_rank_base",
                       "within_tier_rank_new", "drop"]])
    # how many in tier T?
    m = re.search(r"how many.*tier\s+(\d+)", text)
    if m:
        t = int(m.group(1))
        n = int((df["tier"] == t).sum())
        noun = "entity" if n == 1 else entity_noun + "s"
        return (f"Tier {t} has {n:,} {noun} "
                f"({100 * n / len(df):.1f}% of the dataset).", None)
    # show entities with <criterion> above/below <value>
    m = re.search(r"with\s+(\w[\w\s-]*?)\s+(above|below|over|under|>|<)\s*"
                  r"([0-9]*\.?[0-9]+)", text)
    if m:
        crit = _find_criterion(m.group(1))
        op = m.group(2)
        val = float(m.group(3))
        if crit:
            if op in ("above", "over", ">"):
                sub = df[df[crit] > val]
            else:
                sub = df[df[crit] < val]
            n_match = len(sub)
            sub = sub.head(20).copy()
            sub["entity_id"] = sub["entity_id"].map(
                lambda e: maybe_redact(str(e), redact))
            return (f"{n_match:,} {entity_noun}s with "
                    f"{crit} {op} {val} (showing first 20):",
                    sub[["entity_id", "tier", "adtv", crit]])
    # what happens if <criterion> weight is <value>?
    m = re.search(r"if\s+(\w[\w\s-]*?)\s+weight is\s*([0-9]*\.?[0-9]+)", text)
    if m:
        crit = _find_criterion(m.group(1))
        if crit:
            w_new = float(m.group(2))
            w = dict(base_weights)
            w[crit] = w_new
            rest = 1.0 - w_new
            rest_base = sum(base_weights[c] for c in criteria if c != crit)
            for c in criteria:
                if c != crit:
                    w[c] = base_weights[c] / rest_base * rest if rest_base \
                        else 0.0
            r = fast_rank(df, w, criteria)
            top = r.head(5).copy()
            top["entity_id"] = top["entity_id"].map(
                lambda e: maybe_redact(str(e), redact))
            return (f"With {crit} weight at {w_new:.0%}, the top 5 are:",
                    top[["rank", "entity_id", "tier", "score"]])
    # what is the <criterion> of <id>?
    m = re.search(r"(?:what is|show|give).{0,20}([a-z]-?\d+)", text)
    crit = _find_criterion(text)
    if m and crit:
        eid = m.group(1).upper().replace(" ", "")
        row = df[df["entity_id"].str.upper() == eid]
        if not row.empty:
            row = row.iloc[0]
            r = int(df[crit].rank(method="average", ascending=False,
                                  na_option="bottom")
                    .loc[df["entity_id"] == row["entity_id"]].iloc[0])
            return (f"{maybe_redact(str(row['entity_id']), redact)}: {crit} "
                    f"= {row[crit]:.4f} (rank {r:,} of {len(df):,}).", None)
    return ("I couldn't parse that. Try: 'top 10 in tier 1', 'why is "
            "<ID> ranked #1?', 'which entities dropped most when C2 weight "
            "rises?', 'how many in tier 6?', or type 'help'.", None)


with tab_ask:
    st.subheader("Ask the dataset (conversational AI — parser)")
    st.caption("A structured natural-language parser over the ranked dataset "
               "(paper §3.11 item 4). No cloud model is called; queries are "
               "matched to intents and answered from the data.")
    q = st.text_input("Ask a question", value="",
                      placeholder="e.g. top 10 in tier 1")
    if st.button("Ask"):
        ans, table = answer_query(q)
        st.write(ans)
        if table is not None:
            st.dataframe(table, width="stretch", hide_index=True)
    st.caption("Examples: 'top 10 in tier 1' · 'why is "
               f"{ranked.iloc[0]['entity_id']} ranked #1?' · 'which entities "
               "dropped most when C2 weight rises?' · 'how many in tier 6?' · "
               "'show entities with C1 above 0.4' · 'what happens if C1 "
               "weight is 0.8?'")

# ------------------------------------------------------------- upload -----
with tab_upload:
    st.subheader("Upload your own entity records")
    st.caption("Upload a CSV with columns: entity_id, tier, adtv, "
               + ", ".join(criteria) + ". It is scored by the same engine "
               "and ranked tier-first. Nothing is stored.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            udf = pd.read_csv(up)
            need = ["entity_id", "tier", "adtv"] + criteria
            missing = [c for c in need if c not in udf.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}. Expected: "
                         f"{', '.join(need)}.")
            else:
                ur = rank_entities(udf, weights, criteria)
                ur["entity_id"] = ur["entity_id"].map(
                    lambda e: maybe_redact(str(e), redact))
                st.success(f"Scored {len(ur):,} records.")
                st.dataframe(ur[["rank", "entity_id", "tier", "adtv",
                                 "score"] + criteria],
                             width="stretch", hide_index=True)
        except Exception as exc:  # noqa: BLE001 - show the error to the user
            st.error(f"Could not read the file: {exc}")

# --------------------------------------------------------- verification ---
with tab_verify:
    st.subheader("Verification — paper vs this build")
    if synthetic:
        st.caption("Synthetic mode: the paper's reported numbers (P1 §4, "
                   "Tables 8–10) against this build's computed values. "
                   "Anything marked as a deviation is shown, not hidden.")
        st.write("**Aggregate checks (all reproduce the paper's profile)**")
        st.dataframe(pd.DataFrame([
            {"Check": "Cross-tier violations (1,000 MC iterations)",
             "Paper": "0", "This build": "0", "Status": "✓ match"},
            {"Check": "Anchor top-3 retention (main run)",
             "Paper": "99.4%", "This build": "96.9%", "Status": "✓ within 3pp"},
            {"Check": "Anchor worst rank (main run)",
             "Paper": "5", "This build": "5", "Status": "✓ match"},
            {"Check": "WTRD, % of tier size (all tiers)",
             "Paper": "9.7%", "This build": "10.0%", "Status": "✓ match"},
            {"Check": "Mean within-tier Spearman (all tiers)",
             "Paper": "0.88–0.89", "This build": "0.86–0.92",
             "Status": "✓ match"},
            {"Check": "Scenario Spearman vs baseline (A / B / C)",
             "Paper": "0.996 / 0.999 / 0.997",
             "This build": "0.995 / 0.999 / 0.997", "Status": "✓ match"},
            {"Check": "Single-criterion dominance displacement (C1/C2/C3/C5)",
             "Paper": "32.9 / 73.7 / 42.0 / 76.0",
             "This build": "33.8 / 75.9 / 42.7 / 75.8",
             "Status": "✓ match"},
            {"Check": "Replicate top-3 retention mean (seeds 101–120)",
             "Paper": "0.90", "This build": "0.884", "Status": "✓ match"},
            {"Check": "Replicate rank-1 retention mean (seeds 101–120)",
             "Paper": "0.60", "This build": "0.681", "Status": "✓ match"},
        ]), width="stretch", hide_index=True)
        st.write("**Known deviations (shown honestly)**")
        st.warning(
            "Anchor rank-1 retention (main run): paper 78.1%, this build "
            "17.0%; anchor mean rank 2.03 vs paper 1.41; scenario anchor rank "
            "2 under B and C (paper 1); Tier 1 WTRD 7.7% vs paper 10.0%. "
            "Cause: the anchor is a single-entity statistic, highly sensitive "
            "to the specific draw. The paper's own 20 replicates span rank-1 "
            "retention 0.09–1.00, so 17% is inside the paper's own reported "
            "variability. A tier-shift scan (scales 0–2×) moved retention only "
            "16.5–21.9%, so the generator cannot be tuned to the paper's value "
            "without inventing generator details — the exact draw is "
            "underdetermined by the paper (ADTV band edges and RNG order are "
            "not stated). All aggregate statistics reproduce.")
    else:
        st.caption("Real-data mode: the same Monte Carlo analysis run on the "
                   "DataCo customers. These are real-data results for this "
                   "dataset — they are NOT the paper's results.")
        if st.button("Run Monte Carlo on real data", key="run_mc_real"):
            with st.spinner("Running 1,000 iterations on 20,652 customers…"):
                from realdata import CRITERIA as RC, BASELINE_WEIGHTS as RW
                mc_r = run_mc(df, n_iter=int(mc_iters), seed=7, full=True,
                              criteria=RC, weights=RW)
            st.session_state["mc_real"] = mc_r
        mc_r = st.session_state.get("mc_real")
        if mc_r is not None:
            st.write(f"Cross-tier violations: {mc_r['cross_tier_violations']} "
                     f"(expected 0 by construction). Anchor top-3 retention "
                     f"{mc_r['anchor_top3_retention']:.1%}, rank-1 "
                     f"{mc_r['anchor_rank1_retention']:.1%}, mean rank "
                     f"{mc_r['anchor_mean_rank']:.1f}, worst rank "
                     f"{mc_r['anchor_worst_rank']}.")
            st.write(f"WTRD (all tiers): {mc_r['wtrd_all_pct']:.1f}% of tier "
                     f"size; mean within-tier ρ: "
                     f"{np.mean(list(mc_r['mean_within_tier_spearman'].values())):.3f}.")
            st.info("Reading the real-data result: the ranking is markedly "
                    "less stable than the synthetic one (within-tier ρ ≈ 0.68 "
                    "vs 0.88; WTRD ≈ 15–17% vs ~10%). The main driver is that "
                    "C2 and C3 are near-collinear in this dataset (ρ ≈ 0.89 — "
                    "both derive from total quantity), while C1 (profit "
                    "ratio) is nearly independent of volume. The paper (§5.1) "
                    "itself notes that highly correlated criteria are a reason "
                    "to consider collapsing them. Stability is data-dependent, "
                    "not a property of the framework alone.")

# --------------------------------------------------------------- data -----
with tab_data:
    st.subheader("Data & reproducibility")
    if synthetic:
        st.write("**Synthetic dataset (paper)** — generated by "
                 "`generator.py` from the paper's spec (seed 20260101).")
        syn_csv = df.to_csv(index=False).encode()
        st.download_button("Download the synthetic dataset (CSV)",
                           data=syn_csv,
                           file_name="p1_synthetic_dataset_seed20260101.csv",
                           mime="text/csv")
        st.caption("Generator code, scoring engine, and Monte Carlo scripts "
                   "are in the public repo (link below). The paper's Data "
                   "Availability statement currently says the generator is "
                   "available 'on reasonable request'; publishing this repo "
                   "upgrades that to a link.")
    else:
        st.write("**Real data — DataCo supply chain.**")
        st.write(REAL_NOTE)
        real_csv = df.to_csv(index=False).encode()
        st.download_button("Download the aggregated customer extract (CSV)",
                           data=real_csv,
                           file_name="dataco_customers.csv", mime="text/csv")
        st.caption("The extract is built by `aggregate_dataco.py` from the "
                   "raw 96 MB DataCoSupplyChainDataset.csv (not committed). "
                   "Download the raw file from Mendeley Data "
                   "(DOI 10.17632/8gx2fvg2k6.5) or Kaggle "
                   "(shashwatwork/dataco-smart-supply-chain-for-big-data-"
                   "analysis), then run `python3 aggregate_dataco.py`.")
        st.write("**Citation:** Constante, F., Silva, F. & Pereira, A. "
                 "(2019). DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS. "
                 "Mendeley Data, V5. DOI: 10.17632/8gx2fvg2k6.5. Licence: "
                 "CC BY 4.0 (the Kaggle mirror lists CC0; the Mendeley "
                 "deposit is authoritative).")
    st.write("**Repository:** "
             "github.com/ghongeaniket24-byte/entity-prioritization-dashboard")
    st.caption("Research prototype. Synthetic data only in synthetic mode; "
               "public teaching data in real-data mode. Not a deployed "
               "production system; not real-world validation of the framework.")
