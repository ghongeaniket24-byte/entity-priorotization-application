"""Headless regression tests for the Ask-tab stale-answer bug.

Bug (Dec 9, 2026): after switching dataset modes, the Ask tab kept showing
the previous mode's answer (e.g. Synthetic entity IDs while the dashboard
was in DataCo mode), because `ask_last_q` survived in session state and the
tab re-answered it on every rerun. Fix: the mode-change callbacks clear the
stored Ask answer, so the Ask tab never shows an answer from a different
mode than the one currently selected.

Run from the app directory with the test venv:
    /home/hatch/.venvs/entity-test/bin/python -m pytest tests/ -q
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

# AppTest resolves relative paths against this file, so use the absolute path.
APP = str(Path(__file__).resolve().parent.parent / "app.py")
DATACO_LABEL = "Real data — DataCo supply chain"
AI4I_LABEL = "Real data — Manufacturing (AI4I machines)"
QUESTION = "top 10 in tier 1"
ANSWER_HEADING = "Top 10 in Tier 1:"


def _answer_visible(at: AppTest) -> bool:
    return any(ANSWER_HEADING in (md.value or "") for md in at.markdown)


def _ask(at: AppTest) -> AppTest:
    at.text_input(key="ask_q").set_value(QUESTION).run(timeout=120)
    assert not at.exception, list(at.exception)
    assert at.session_state["ask_last_q"] == QUESTION
    assert _answer_visible(at), "expected the Ask answer to be shown"
    return at


def test_ask_answer_clears_when_mode_changes_via_sidebar_radio():
    at = AppTest.from_file(APP)
    at.run(timeout=180)
    assert not at.exception, list(at.exception)
    _ask(at)

    # Switch mode via the sidebar radio (the wide-screen switcher).
    at.sidebar.radio(key="mode_radio").set_value(DATACO_LABEL).run(timeout=180)
    assert not at.exception, list(at.exception)
    assert at.session_state["mode_key"] == "dataco"
    assert at.session_state["ask_last_q"] is None
    assert not _answer_visible(at), "stale Ask answer still visible after mode change"


def test_ask_answer_clears_when_mode_changes_via_selectbox():
    at = AppTest.from_file(APP)
    at.run(timeout=180)
    assert not at.exception, list(at.exception)
    _ask(at)

    # Switch mode via the selectbox (the mobile switcher).
    at.selectbox(key="mode_select").set_value(AI4I_LABEL).run(timeout=180)
    assert not at.exception, list(at.exception)
    assert at.session_state["mode_key"] == "ai4i"
    assert at.session_state["ask_last_q"] is None
    assert not _answer_visible(at), "stale Ask answer still visible after mode change"


def test_ask_answer_survives_a_rerun_without_a_mode_change():
    # The "last answer stays visible" behaviour is intentional for reruns
    # that are NOT mode changes (e.g. weight tweaks) — only the mode
    # change clears it.
    at = AppTest.from_file(APP)
    at.run(timeout=180)
    assert not at.exception, list(at.exception)
    _ask(at)

    at.run(timeout=120)
    assert not at.exception, list(at.exception)
    assert at.session_state["ask_last_q"] == QUESTION
    assert _answer_visible(at), "Ask answer should stay visible across a plain rerun"
