"""Memo parsing and evaluation metrics. Pure pandas, so the Streamlit evaluation tab needs no LLM."""
import os
import re
import pandas as pd

DOMAINS = ("Billing", "Technical", "Refund")
RESULT_COLS = ["ticket_id", "category", "llm_used", "seconds", "error",
               "assigned_to", "priority", "needs_review", "memo"]
MEMO_FIELDS = ["TICKET", "PRIORITY", "ASSIGNED_TO", "FINDINGS", "ACTION",
               "CUSTOMER_REPLY", "NEEDS_HUMAN_REVIEW"]
LEVEL = {"low": 0, "medium": 1, "high": 2}


def parse_memo(memo: str) -> dict:
    """Extract memo fields. Tolerates markdown bold such as **ASSIGNED_TO:**."""
    text = str(memo).replace("**", "")
    out = {}
    for f in MEMO_FIELDS:
        m = re.search(rf"{f}\s*:\s*(.*?)(?=\n\s*(?:{'|'.join(MEMO_FIELDS)})\s*:|\Z)", text, re.S | re.I)
        out[f.lower()] = m.group(1).strip() if m else ""
    return out


def domain_route(assigned_to: str) -> list:
    """Keep only the domain specialists (Billing, Technical, Refund) from an ASSIGNED_TO line."""
    text = str(assigned_to).lower()
    return [d for d in DOMAINS if d.lower() in text]


def expected_set(expected_route: str) -> set:
    """'Refund|Billing' -> {'Refund', 'Billing'}; 'None' -> empty set."""
    return set() if expected_route.strip() in ("", "None") else set(expected_route.split("|"))


def is_done(r) -> bool:
    return bool(r) and r.get("error", "") == "" and r.get("memo", "") != ""


def load_results(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {r["ticket_id"]: r.to_dict() for _, r in df.iterrows()}


def save_results(path: str, results: dict) -> None:
    df = pd.DataFrame(list(results.values()), columns=RESULT_COLS).sort_values("ticket_id")
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)   # replace only after the temp file is fully written


def compute_metrics(tickets: pd.DataFrame, results: pd.DataFrame) -> dict:
    """Metrics for the tickets that have a finished result. Counts are returned next to totals."""
    df = tickets.merge(results, on="ticket_id", how="inner", suffixes=("", "_res")).fillna("")
    df["got_set"] = df["assigned_to"].apply(lambda s: set(domain_route(s)))
    df["exp_set"] = df["expected_route"].apply(expected_set)
    df["route_ok"] = df["got_set"] == df["exp_set"]
    df["failed"] = (df["error"] != "") | (df["memo"] == "")
    df["seconds_f"] = pd.to_numeric(df["seconds"], errors="coerce")
    pe = df["expected_priority"].str.lower().map(LEVEL)
    pg = df["priority"].str.lower().map(LEVEL)

    none_df = df[df["exp_set"].apply(len) == 0]
    return {
        "tickets": len(df),
        "routing_ok": int(df.route_ok.sum()),
        "no_specialist_total": len(none_df),
        "no_specialist_ok": int((none_df["got_set"].apply(len) == 0).sum()),
        "failed": int(df.failed.sum()),
        "priority_exact": int((pe == pg).sum()),
        "priority_within_one": int(((pe - pg).abs() <= 1).sum()),
        "needs_review": int((df["needs_review"].str.lower() == "yes").sum()),
        "latency_median": float(df.seconds_f.median()),
        "latency_worst": float(df.seconds_f.max()),
        "by_category": {c: (int(g.route_ok.sum()), len(g)) for c, g in df.groupby("category")},
        "mismatches": df[~df.route_ok][["ticket_id", "expected_route", "assigned_to"]].to_dict("records"),
    }
