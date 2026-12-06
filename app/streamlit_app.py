"""SupportDesk Crew - Streamlit demo.

Three ways to use it:
1. Click a sample ticket and press Submit: shows the SAVED memo from the evaluation run (no API key needed).
2. Paste your own Gemini API key in the sidebar: the crew runs live on any ticket you type.
3. Evaluation tab: measured results and the failure analysis.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import (compute_metrics, domain_route, expected_set, is_done,  # noqa: E402
                            load_results, parse_memo)

EVAL_DIR = ROOT / "eval"
RESULTS_FILE = EVAL_DIR / "results.csv"
TICKETS_FILE = EVAL_DIR / "tickets_eval.csv"

# One sample per routing example of the blueprint
SAMPLES = [
    ("Angry duplicate charge", "T-001"),
    ("App crash on Android 14", "T-007"),
    ("Damaged item, wants refund", "T-016"),
    ("Damaged item + double charge", "T-017"),
    ("Praise only", "T-021"),
    ("Praise + double charge", "T-024"),
]
PRIORITY_COLOR = {"high": "#d64545", "medium": "#d98e04", "low": "#2e8b57"}

st.set_page_config(page_title="SupportDesk Crew", page_icon="🎧", layout="wide")


@st.cache_data
def load_tickets() -> pd.DataFrame:
    return pd.read_csv(TICKETS_FILE, dtype=str, keep_default_na=False)


def saved_results() -> dict:
    return load_results(str(RESULTS_FILE))


def chip(text: str, color: str = "#3b5bdb") -> str:
    return (f"<span style='background:{color};color:white;padding:3px 10px;border-radius:12px;"
            f"font-size:0.85em;margin-right:6px;display:inline-block'>{text}</span>")


def show_memo(memo: str, source: str) -> None:
    f = parse_memo(memo)
    agents = [a.strip() for a in f["assigned_to"].split(",") if a.strip()]
    pcolor = PRIORITY_COLOR.get(f["priority"].lower(), "#666")
    html = chip(f"Priority: {f['priority'] or '?'}", pcolor) + "".join(chip(a) for a in agents)
    if f["needs_human_review"].lower() == "yes":
        html += chip("Needs human review", "#7048e8")
    st.markdown(html, unsafe_allow_html=True)
    st.caption(source)
    with st.expander("Findings and action", expanded=True):
        st.markdown(f"**Findings:** {f['findings']}")
        st.markdown(f"**Action:** {f['action']}")
    st.subheader("Draft customer reply")
    st.info(f["customer_reply"] or "(no reply found in the memo)")
    st.caption("This is a draft. The system never sends anything; a human agent reviews and sends it.")
    with st.expander("Full memo"):
        st.code(memo, language="text")


def run_live(message: str, order_id: str, api_key: str) -> dict:
    # Imported here so the app opens fast and the Evaluation tab works without any LLM setup
    from src.llm import make_llm_chain
    from src.run_ticket import run_ticket
    chain = make_llm_chain(api_key)
    return run_ticket(f"LIVE-{int(time.time())}", message, order_id, chain, max_tries=2, base_wait=20)


def set_sample(ticket_id: str) -> None:
    row = load_tickets().set_index("ticket_id").loc[ticket_id]
    st.session_state["ticket_text"] = row["message"]
    st.session_state["order_id"] = row["order_id"]


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Sample tickets")
    for label, tid in SAMPLES:
        st.button(label, key=f"s_{tid}", on_click=set_sample, args=(tid,), width="stretch")
    st.divider()
    st.header("Live mode (optional)")
    api_key = st.text_input("Your Gemini API key", type="password",
                            help="Used only for this session and never stored. Without a key, "
                                 "sample tickets show their saved result.")
    st.caption("Free-tier keys have daily and per-minute limits, and one ticket makes several LLM calls.")

st.title("🎧 SupportDesk Crew")
st.write("A **manager agent** reads a support ticket, decides which specialists are needed "
         "(possibly none), reviews their findings and returns a resolution memo with a draft reply.")

tab_demo, tab_eval = st.tabs(["Try a ticket", "Evaluation"])

# ---------------------------------------------------------------- demo tab
with tab_demo:
    st.text_area("Customer ticket", key="ticket_text", height=110,
                 placeholder="Pick a sample from the sidebar or type a ticket here.")
    st.text_input("Order id (optional)", key="order_id")
    if st.button("Submit", type="primary"):
        message = st.session_state.get("ticket_text", "").strip()
        order_id = st.session_state.get("order_id", "").strip()
        if not message:
            st.warning("Write a ticket first.")
        elif api_key.strip():
            with st.spinner("The crew is working (this can take up to a minute)..."):
                rec = run_live(message, order_id, api_key.strip())
            if rec["error"]:
                st.error(f"The run failed after retries: {rec['error']}")
            else:
                show_memo(rec["memo"], f"Live run | {rec['seconds']} s")
        else:
            tix = load_tickets()
            hit = tix[(tix.message == message) & (tix.order_id == order_id)]
            res = saved_results()
            if not hit.empty and is_done(res.get(hit.iloc[0].ticket_id)):
                r = res[hit.iloc[0].ticket_id]
                show_memo(r["memo"], f"Saved result of the evaluation run for {r['ticket_id']} (no live call)")
            else:
                st.info("Live runs need your own Gemini API key (sidebar). "
                        "Without a key, only the sample tickets can be shown.")

# ---------------------------------------------------------------- evaluation tab
with tab_eval:
    res = saved_results()
    done = pd.DataFrame([r for r in res.values() if is_done(r)])
    if done.empty:
        st.info("No results file yet. Run `python eval/run_eval.py` and copy the results to eval/results.csv.")
    else:
        tix = load_tickets()
        m = compute_metrics(tix, done)
        n = m["tickets"]
        st.caption(f"Measured on {n} of {len(tix)} synthetic tickets. Small sample, LLM output varies between runs.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Routing accuracy", f"{m['routing_ok']} of {n}")
        c2.metric("No-specialist cases", f"{m['no_specialist_ok']} of {m['no_specialist_total']}")
        c3.metric("Failed after retries", f"{m['failed']} of {n}")
        c4.metric("Median latency", f"{m['latency_median']:.1f} s")
        st.write(f"Priority exact match: **{m['priority_exact']} of {n}**, within one level: "
                 f"**{m['priority_within_one']} of {n}**. Needs human review: **{m['needs_review']} of {n}**.")
        st.write("Routing accuracy by category: " + ", ".join(
            f"{c} {ok}/{tot}" for c, (ok, tot) in sorted(m["by_category"].items())))
        table = tix.merge(done[["ticket_id", "assigned_to", "priority", "needs_review", "seconds"]],
                          on="ticket_id")
        table["got_route"] = table["assigned_to"].apply(lambda s: "|".join(domain_route(s)) or "None")
        # Compare as sets, so "Refund|Billing" and "Billing|Refund" count as the same route
        table["route_ok"] = [set(domain_route(a)) == expected_set(e)
                             for a, e in zip(table["assigned_to"], table["expected_route"])]
        st.dataframe(table[["ticket_id", "category", "expected_route", "got_route", "route_ok",
                            "expected_priority", "priority", "needs_review", "seconds"]],
                     width="stretch", hide_index=True)
    fa = ROOT / "docs" / "failure_analysis.md"
    if fa.exists():
        st.subheader("Failure analysis")
        st.markdown(fa.read_text(encoding="utf-8"))
