"""SupportDesk Crew - Streamlit demo.

Three ways to use it:
1. Click a sample ticket and press Submit: shows the SAVED memo from the evaluation run (no API key needed).
2. Paste your own Gemini API key in the sidebar: the crew runs live on any ticket you type.
3. Evaluation tab: measured results and the failure analysis.
"""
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
    ("😡 Angry duplicate charge", "T-001"),
    ("📱 App crash on Android 14", "T-007"),
    ("📦 Damaged item, wants refund", "T-016"),
    ("📦💳 Damaged item + double charge", "T-017"),
    ("🙂 Praise only", "T-021"),
    ("🙂💳 Praise + double charge", "T-024"),
]
PRIORITY_COLOR = {"high": "#e03131", "medium": "#f08c00", "low": "#2f9e44"}
AGENT_COLOR = {"Triage Analyst": "#7048e8", "Billing Specialist": "#1c7ed6", "Technical Specialist": "#0c8599",
               "Refund Specialist": "#d6336c", "Reply Writer": "#5c940d"}

st.set_page_config(page_title="SupportDesk Crew", page_icon="🎧", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 16px;
       background: linear-gradient(135deg, rgba(76,110,245,0.18), rgba(18,184,134,0.12));
       border: 1px solid rgba(128,128,128,0.25); margin-bottom: 1.2rem;}
.hero h1 {margin: 0 0 .3rem 0; font-size: 2.1rem;}
.hero p {margin: 0; opacity: .85; font-size: 1.02rem;}
.flow {display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin: .4rem 0 .2rem 0;}
.arrow {opacity:.6; font-weight:700;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_tickets() -> pd.DataFrame:
    return pd.read_csv(TICKETS_FILE, dtype=str, keep_default_na=False)


def saved_results() -> dict:
    return load_results(str(RESULTS_FILE))


def chip(text: str, color: str = "#4c6ef5") -> str:
    return (f"<span style='background:{color};color:white;padding:4px 12px;border-radius:14px;"
            f"font-size:0.85em;display:inline-block;font-weight:600'>{text}</span>")


def show_memo(memo: str, source: str) -> None:
    f = parse_memo(memo)
    agents = [a.strip() for a in f["assigned_to"].split(",") if a.strip()]
    pcolor = PRIORITY_COLOR.get(f["priority"].lower(), "#666")

    st.markdown("#### Route taken")
    flow = chip("Support Manager", "#364fc7")
    for a in agents:
        flow += "<span class='arrow'>➜</span>" + chip(a, AGENT_COLOR.get(a, "#4c6ef5"))
    flow += "<span class='arrow'>➜</span>" + chip("Memo", "#495057")
    st.markdown(f"<div class='flow'>{flow}</div>", unsafe_allow_html=True)

    tags = chip(f"Priority: {f['priority'] or '?'}", pcolor)
    if f["needs_human_review"].lower() == "yes":
        tags += " " + chip("Needs human review", "#7048e8")
    st.markdown(tags, unsafe_allow_html=True)
    st.caption(source)

    col_a, col_b = st.columns(2)
    with col_a.container(border=True):
        st.markdown("**Findings**")
        st.write(f["findings"])
    with col_b.container(border=True):
        st.markdown("**Action**")
        st.write(f["action"])

    st.markdown("#### Draft customer reply")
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
    st.header("How it works")
    st.markdown("1. A **manager agent** reads the ticket.\n"
                "2. It calls only the **specialists** the ticket needs (sometimes none).\n"
                "3. Specialists use **tools** (plain Python) for facts.\n"
                "4. The manager returns a **memo** and a **draft reply**.\n"
                "5. A human reviews and sends it.")
    st.divider()
    st.header("Live mode (optional)")
    api_key = st.text_input("Your Gemini API key", type="password",
                            help="Used only for this session and never stored. Without a key, "
                                 "sample tickets show their saved result.")
    st.caption("Free-tier keys have daily and per-minute limits, and one ticket makes several LLM calls.")
    st.divider()
    st.markdown("[GitHub repo](https://github.com/ghuzi/supportdesk-crew)")

st.markdown("""
<div class="hero">
  <h1>🎧 SupportDesk Crew</h1>
  <p>A multi-agent support desk (CrewAI, hierarchical process). The manager decides at run time which
  specialists a ticket needs, checks their findings and drafts the reply. Billing and refund decisions
  come from code, not from the model.</p>
</div>
""", unsafe_allow_html=True)

tab_demo, tab_eval = st.tabs(["🎫 Try a ticket", "📊 Evaluation"])

# ---------------------------------------------------------------- demo tab
with tab_demo:
    st.markdown("**Pick a sample ticket** (works without an API key), or write your own (needs a key):")
    cols = st.columns(3)
    for i, (label, tid) in enumerate(SAMPLES):
        cols[i % 3].button(label, key=f"s_{tid}", on_click=set_sample, args=(tid,), width="stretch")

    left, right = st.columns([3, 1])
    left.text_area("Customer ticket", key="ticket_text", height=100,
                   placeholder="Pick a sample above or type a ticket here.")
    right.text_input("Order id (optional)", key="order_id")
    submit = st.button("Submit ticket", type="primary")

    if submit:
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
                st.info("Live runs on your own text need a Gemini API key (sidebar). "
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
        st.caption(f"Measured on {n} of {len(tix)} synthetic tickets. Small sample, and LLM output varies "
                   f"between runs, so counts are shown next to percentages.")

        cards = [("Routing accuracy", f"{m['routing_ok']} of {n}", f"{100 * m['routing_ok'] / n:.0f}%"),
                 ("No-specialist cases", f"{m['no_specialist_ok']} of {m['no_specialist_total']}", "praise, gibberish"),
                 ("Failed after retries", f"{m['failed']} of {n}", "after all retries"),
                 ("Median latency", f"{m['latency_median']:.1f} s", f"worst {m['latency_worst']:.1f} s")]
        for col, (label, value, delta) in zip(st.columns(4), cards):
            with col.container(border=True):
                st.metric(label, value)
                if delta:
                    st.caption(delta)
        st.write(f"Priority exact match **{m['priority_exact']} of {n}**, within one level "
                 f"**{m['priority_within_one']} of {n}**. Needs human review **{m['needs_review']} of {n}**.")

        st.markdown("#### Routing by category")
        cat = pd.DataFrame([{"category": c, "correct": ok, "missed": tot - ok}
                            for c, (ok, tot) in sorted(m["by_category"].items())]).set_index("category")
        st.bar_chart(cat, color=["#2f9e44", "#e03131"], horizontal=True)

        st.markdown("#### All tickets")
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
        st.markdown("#### Failure analysis")
        st.markdown(fa.read_text(encoding="utf-8"))
