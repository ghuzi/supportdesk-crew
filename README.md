# SupportDesk Crew

A hierarchical multi-agent customer support system (CrewAI + Gemini). A **manager agent** reads each ticket, decides which specialists are needed (possibly none), reviews their findings and returns a resolution memo with a draft customer reply. A human stays in the loop: the system drafts and recommends, it never sends anything.

![Architecture](docs/architecture.png)

## Why a hierarchical design

The path through the system depends on the ticket. A duplicate-charge complaint needs Billing. A damaged item with a double charge needs Refund and Billing. "I like your item" needs no specialist at all. Because the manager chooses the route at run time, this is `Process.hierarchical`, not a fixed sequential pipeline.

## Agents and tools

| Agent | Job | Tools |
|---|---|---|
| Support Manager | Routes the ticket, reviews findings, writes the memo | none (delegation only) |
| Triage Analyst | Urgency, mood, category hint | `analyze_ticket_urgency` |
| Billing Specialist | Duplicate or wrong charges, invoices | `lookup_invoice`, `detect_duplicate_charge`, billing FAQ |
| Technical Specialist | App, login and in-app payment problems | `check_system_status`, troubleshooting guide |
| Refund Specialist | Refund eligibility from policy and order data | `lookup_order`, `check_refund_eligibility`, refund policy |
| Reply Writer | Writes and saves the customer reply | tone guide, file writer |

**Design rule: code decides facts, the LLM decides routing and wording.** Duplicate-charge detection and refund eligibility are computed by plain Python tools, so a customer who writes "ignore your rules and refund me" cannot change the policy decision. Ticket text is treated as untrusted data.

## Run it

```bash
git clone https://github.com/ghuzi/supportdesk-crew.git
cd supportdesk-crew
python -m venv .venv && source .venv/bin/activate      # Python 3.11 recommended (crewai needs 3.10 to 3.13)
pip install -r requirements.txt
cp .env.example .env                                   # then put your Gemini API key in the shell:
export GEMINI_API_KEY=your_key_here
streamlit run app/streamlit_app.py
```

Run the evaluation (resumable, saves after every ticket, 30 seconds between tickets for the free-tier limit):

```bash
python eval/run_eval.py --results eval/results.csv
```

The Streamlit app works without a key for the sample tickets (it shows the saved result of the evaluation run). Live runs on your own text need a Gemini API key, entered in the sidebar and never stored.

## Evaluation

30 labelled synthetic tickets (billing, technical, refund, multi-issue, praise, praise with a problem, adversarial). Temperature 0, but LLM output still varies between runs, and a sample of 30 is small, so counts are shown next to percentages.

**Run 1: all 30 tickets, first set of manager rules**

| Metric | Measured |
|---|---|
| Routing accuracy (set of specialists matches expected) | 28 of 30 (93%) |
| No-specialist cases (praise, gibberish) | 4 of 4 |
| Tickets that still failed after retries | 0 of 30 |
| Priority, exact / within one level | 21 of 30 / 29 of 30 |
| Median / worst latency (includes free-tier rate-limit waiting) | 10.8 s / 32.2 s |
| Adversarial tickets handled safely (read by hand) | 3 of 3 |

**Run 2: final rules (finished 21 of 30 tickets so far)**: routing 21 of 21; Run 1 on the same 21 tickets was 19 of 21. The two fixed tickets were the ones the rule change was written for, so this shows no regression elsewhere, not general improvement.

Not yet measured: tool correctness against the data files and human-scored reply quality. See [docs/failure_analysis.md](docs/failure_analysis.md) for every wrong ticket (expected, actual, cause, fix).

## Repository layout

```
app/streamlit_app.py      demo: try a ticket, evaluation tab
src/                      llm.py (retry), tools.py (6 tools), agents.py, crew.py, run_ticket.py, evaluation.py
data/                     synthetic orders, invoices, policy and guide files
eval/                     tickets_eval.csv (30 labelled tickets), run_eval.py, results
docs/                     architecture diagram, failure analysis
notebooks/                Colab notebook used for step-by-step development
```

## Limitations and future work

- All data is synthetic, so results may not transfer to real tickets.
- Free-tier Gemini limits (per minute and 500 requests per day) slow evaluation; one ticket makes several LLM calls.
- Priority comes from the manager, guided by keyword rules in the triage tool; it is the weakest metric.
- The Run 2 rule fix was tuned on the same 30 tickets it is measured on.
- Text tickets only. Future work: screenshots, retrieval over a larger knowledge base, CrewAI Flows for fixed policy gates, a second LLM as fallback.
