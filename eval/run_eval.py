"""Resumable evaluation runner. Saves the results file after every ticket.

Examples (run from the repo root, with GEMINI_API_KEY set):
    python eval/run_eval.py --results eval/results_v2.csv
    python eval/run_eval.py --results eval/results_v2.csv --ids T-022 T-023 --force
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import EVAL_DIR
from src.evaluation import (RESULT_COLS, compute_metrics, domain_route, expected_set, is_done,
                            load_results, save_results)
from src.llm import make_llm_chain
from src.run_ticket import run_ticket


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(EVAL_DIR, "results.csv"))
    p.add_argument("--ids", nargs="*", help="only these ticket ids")
    p.add_argument("--pause", type=int, default=30, help="seconds between tickets (free-tier rate limit)")
    p.add_argument("--force", action="store_true", help="re-run tickets that already finished")
    args = p.parse_args()

    tix = pd.read_csv(os.path.join(EVAL_DIR, "tickets_eval.csv"), dtype=str, keep_default_na=False)
    if args.ids:
        tix = tix[tix.ticket_id.isin(args.ids)]
    results = load_results(args.results)
    todo = [r for _, r in tix.iterrows() if args.force or not is_done(results.get(r.ticket_id))]
    print(f"Selected: {len(tix)} | to run: {len(todo)}\n")

    chain = make_llm_chain()
    for i, row in enumerate(todo):
        rec = run_ticket(row.ticket_id, row.message, row.order_id, chain)
        rec["category"] = row.category
        results[row.ticket_id] = {c: str(rec.get(c, "")) for c in RESULT_COLS}
        save_results(args.results, results)
        got = set(domain_route(rec["assigned_to"]))
        ok = "OK " if got == expected_set(row.expected_route) else "DIFF"
        status = f"ERROR {rec['error'][:80]}" if rec["error"] else "done"
        print(f"{row.ticket_id} | expected {row.expected_route:<16} | got {'|'.join(sorted(got)) or 'None':<16} "
              f"| {ok} | {rec['seconds']:>6}s | {status}")
        if i < len(todo) - 1:
            time.sleep(args.pause)

    done = pd.DataFrame([r for r in results.values() if is_done(r)])
    if not done.empty:
        m = compute_metrics(tix, done)
        print(f"\nRouting accuracy: {m['routing_ok']} of {m['tickets']} | failed: {m['failed']}")


if __name__ == "__main__":
    main()
