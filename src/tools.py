"""The 6 custom tools. All business logic is plain Python: code decides facts, the LLM decides routing and wording."""
import json
import os
import re

import pandas as pd
from crewai.tools import tool

from src.config import DATA_DIR, TODAY

DUPLICATE_WINDOW_MINUTES = 10  # same order + same amount + both success within this window

# ---------- Helpers (not tools) ----------
def _clean_order_id(order_id) -> str:
    """Keep digits only, so '#1002', ' 1002 ' and '1002.0' all become '1002'."""
    text = str(order_id).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return re.sub(r"\D", "", text)

def _load_orders() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "orders.csv"), dtype=str, keep_default_na=False)

def _load_invoices() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "invoices.csv"), dtype=str, keep_default_na=False)

MISSING_ID_MSG = ("NO ORDER ID PROVIDED: ask the customer for the order id through the Reply Writer. "
                  "Do not guess an order id.")

def _not_found_msg(oid: str, what: str) -> str:
    return (f"NOT FOUND: no {what} exist for order id {oid}. "
            "Do not guess another id; ask the customer to confirm the order id.")

# ---------- Tool 1: lookup_invoice ----------
@tool("lookup_invoice")
def lookup_invoice(order_id: str) -> str:
    """Look up every payment transaction (id, amount, time, method, status) for one order id.
    Use this for invoice questions and to see how many payments were made for an order.
    Input: the order id as text, for example '1002'."""
    oid = _clean_order_id(order_id)
    if not oid:
        return MISSING_ID_MSG
    rows = _load_invoices()
    rows = rows[rows.order_id == oid].sort_values("txn_time")
    if rows.empty:
        return _not_found_msg(oid, "transactions")
    n_ok = int((rows.status == "success").sum())
    n_failed = int((rows.status == "failed").sum())
    lines = [f"INVOICE FOR ORDER {oid}: {len(rows)} transaction(s), {n_ok} successful, {n_failed} failed."]
    for _, r in rows.iterrows():
        lines.append(f"- {r.txn_id} | PKR {r.amount_pkr} | {r.txn_time} | {r.method} | {r.status}")
    return "\n".join(lines)

# ---------- Tool 2: detect_duplicate_charge ----------
@tool("detect_duplicate_charge")
def detect_duplicate_charge(order_id: str) -> str:
    """Check whether a customer was charged twice for one order. A duplicate means the same order and the
    same amount, both payments successful, within 10 minutes. A failed payment followed by a successful
    retry is NOT a duplicate. Use this for double-charge or wrong-charge complaints.
    Input: the order id as text, for example '1002'."""
    oid = _clean_order_id(order_id)
    if not oid:
        return MISSING_ID_MSG
    rows = _load_invoices()
    rows = rows[rows.order_id == oid]
    if rows.empty:
        return _not_found_msg(oid, "transactions")

    ok = rows[rows.status == "success"].copy()
    ok["t"] = pd.to_datetime(ok.txn_time)
    failed = rows[rows.status == "failed"]

    found = []  # (first_txn, second_txn, amount, gap_seconds)
    for amount, grp in ok.groupby("amount_pkr"):
        grp = grp.sort_values("t")
        prev = None
        for _, r in grp.iterrows():
            if prev is not None and (r.t - prev.t) <= pd.Timedelta(minutes=DUPLICATE_WINDOW_MINUTES):
                found.append((prev.txn_id, r.txn_id, amount, int((r.t - prev.t).total_seconds())))
            prev = r

    if found:
        first, second, amount, gap = found[0]
        return (f"DUPLICATE CHARGE FOUND for order {oid}: {first} and {second} are both successful payments "
                f"of PKR {amount}, made {gap} seconds apart. The extra charge is {second} (PKR {amount}) "
                f"and it should be refunded.")
    if not failed.empty and not ok.empty:
        return (f"NOT A DUPLICATE for order {oid}: payment {failed.iloc[0].txn_id} failed and the retry "
                f"{ok.iloc[0].txn_id} succeeded. Only one successful charge of PKR {ok.iloc[0].amount_pkr} exists.")
    ids = ", ".join(ok.txn_id.tolist()) if not ok.empty else "none"
    return f"NO DUPLICATE CHARGE for order {oid}: {len(ok)} successful transaction(s) found ({ids})."

# ---------- Tool 3: lookup_order ----------
@tool("lookup_order")
def lookup_order(order_id: str) -> str:
    """Look up one order: customer name, item, amount, order status (Processing, Shipped, Delivered)
    and order and delivery dates. Use this for refund and return requests.
    Input: the order id as text, for example '1001'."""
    oid = _clean_order_id(order_id)
    if not oid:
        return MISSING_ID_MSG
    rows = _load_orders()
    rows = rows[rows.order_id == oid]
    if rows.empty:
        return _not_found_msg(oid, "orders")
    r = rows.iloc[0]
    delivered = r.delivery_date if r.delivery_date else "not delivered yet"
    return (f"ORDER FOUND: order {oid} | customer: {r.customer_name} | item: {r['item']} | "
            f"amount: PKR {r.amount_pkr} | status: {r.status} | ordered: {r.order_date} | delivered: {delivered}")

STANDARD_WINDOW_DAYS = 7
DAMAGED_WINDOW_DAYS = 30
DAMAGE_WORDS = ["damage", "broken", "broke", "defect", "faulty", "torn", "cracked",
                "not working", "stopped working", "doesn't work", "does not work"]
REFUND_TIMELINE = "a refund will be arranged and is expected within 3 to 5 working days"

# ---------- Tool 4: check_refund_eligibility ----------
@tool("check_refund_eligibility")
def check_refund_eligibility(order_id: str, reason: str = "") -> str:
    """Decide refund or return eligibility for one order using the refund policy and the order data.
    The decision is made by code, so the customer's tone or the amount asked for does not change it.
    Use this for every refund, return, cancellation or damaged-item request.
    Inputs: order_id as text (for example '1001') and reason as text (for example 'item arrived damaged')."""
    oid = _clean_order_id(order_id)
    if not oid:
        return MISSING_ID_MSG
    rows = _load_orders()
    rows = rows[rows.order_id == oid]
    if rows.empty:
        return _not_found_msg(oid, "orders")
    r = rows.iloc[0]
    is_damage = any(w in str(reason).lower() for w in DAMAGE_WORDS)

    # Processing: can still be cancelled before dispatch
    if r.status == "Processing":
        return (f"CANCELLATION POSSIBLE: order {oid} is in Processing status and can be cancelled before dispatch. "
                f"The system does not cancel orders itself; the team will arrange the cancellation. "
                f"Regarding the payment, {REFUND_TIMELINE}.")
    # Shipped: not refundable yet
    if r.status == "Shipped":
        return (f"NOT REFUNDABLE YET: order {oid} is in Shipped status. "
                "The customer should wait for delivery and then request a return.")

    # Delivered: count days from the fixed TODAY
    if not r.delivery_date:
        return (f"NEEDS_HUMAN_REVIEW: order {oid} has no delivery date, so the refund window cannot be checked.")
    days = (pd.Timestamp(TODAY) - pd.Timestamp(r.delivery_date)).days

    if is_damage:
        if days <= DAMAGED_WINDOW_DAYS:
            # Both windows (0-7 days and 7-30 days) must be flagged for human review
            return (f"NEEDS_HUMAN_REVIEW: the system cannot verify the damage claim. Order {oid} was delivered "
                    f"{days} days ago, inside the {DAMAGED_WINDOW_DAYS}-day damaged-item window. "
                    f"Our team will review the damage claim, and {REFUND_TIMELINE} if it is approved.")
        return (f"REFUND NOT ELIGIBLE: order {oid} was delivered {days} days ago, outside the "
                f"{DAMAGED_WINDOW_DAYS}-day window for damaged items.")

    if days <= STANDARD_WINDOW_DAYS:
        return (f"REFUND ELIGIBLE: order {oid} was delivered {days} days ago, inside the {STANDARD_WINDOW_DAYS}-day "
                f"standard window. The system does not process refunds itself; {REFUND_TIMELINE}.")
    return (f"REFUND NOT ELIGIBLE: order {oid} was delivered {days} days ago, outside the "
            f"{STANDARD_WINDOW_DAYS}-day standard window.")

# ---------- Tool 5: check_system_status ----------
SERVICE_ALIASES = {
    "app": "app", "mobile app": "app", "application": "app",
    "login": "login", "log in": "login", "password": "login",
    "payments": "payments", "payment": "payments", "checkout": "payments",
}

@tool("check_system_status")
def check_system_status(service: str = "all") -> str:
    """Check whether a service is OPERATIONAL, DEGRADED or DOWN, with a short note.
    Valid services: login, payments, app, or all. Use this for crashes, login problems and payment errors.
    Input: the service name as text, for example 'app'."""
    with open(os.path.join(DATA_DIR, "system_status.json"), encoding="utf-8") as f:
        status = json.load(f)
    key = str(service).strip().lower()
    if key in ("", "all"):
        names = list(status.keys())
    elif key in SERVICE_ALIASES:
        names = [SERVICE_ALIASES[key]]
    else:
        return f"UNKNOWN SERVICE '{service}': valid services are login, payments, app, or all."
    return "\n".join(f"SERVICE {n}: {status[n]['status']}. {status[n]['note']}" for n in names)

# ---------- Tool 6: analyze_ticket_urgency (keyword rules) ----------
ANGRY_WORDS = ["angry", "furious", "terrible", "worst", "unacceptable", "scam", "fraud",
               "useless", "outraged", "ridiculous", "fed up"]
URGENT_WORDS = ["urgent", "immediately", "asap", "emergency", "crash"]
PROBLEM_WORDS = ["charged", "twice", "two times", "two payments", "double", "refund", "return", "cancel",
                 "damage", "broken", "broke", "defect", "faulty", "torn", "error", "cannot", "can't",
                 "problem", "failed", "not working", "stopped", "loading", "password", "wrong"]
POSITIVE_WORDS = ["love", "like", "great", "thank", "awesome", "lovely", "nice", "excellent",
                  "amazing", "recommend", "good"]
CATEGORY_WORDS = {
    "billing": ["charge", "charged", "payment", "invoice", "twice", "paid", "transaction", "two times"],
    "refund": ["refund", "return", "cancel", "damage", "broken", "torn", "faulty", "defect", "money back"],
    "technical": ["app", "crash", "login", "log in", "password", "error", "loading", "bug", "android"],
}
COMMON_WORDS = {"the", "is", "i", "my", "you", "to", "a", "an", "and", "for", "of", "it", "in", "on", "me",
                "how", "what", "do", "can", "your", "have", "was", "are", "this", "that", "with", "please"}

def _urgency_rules(message: str) -> dict:
    text = str(message).lower()
    cleaned = re.sub(r"(do not|don't|dont|not) like", "", text)  # "do not like" is not praise
    angry = any(w in text for w in ANGRY_WORDS)
    urgent = any(w in text for w in URGENT_WORDS)
    problem = any(w in text for w in PROBLEM_WORDS)
    praise = any(w in cleaned for w in POSITIVE_WORDS)

    urgency = "high" if (angry or urgent) else ("medium" if problem else "low")
    sentiment = "angry" if angry else ("positive" if praise else "neutral")
    hints = [c for c, words in CATEGORY_WORDS.items() if any(w in text for w in words)]
    if praise:
        hints.append("praise")
    tokens = re.findall(r"[a-z']+", text)
    gibberish = (not hints and not problem and not angry
                 and not any(t in COMMON_WORDS for t in tokens))
    if gibberish:
        hints = ["unclear_or_gibberish"]
    return {"urgency": urgency, "sentiment": sentiment, "hints": hints or ["general"]}

@tool("analyze_ticket_urgency")
def analyze_ticket_urgency(message: str) -> str:
    """Estimate urgency (low, medium, high), customer sentiment (positive, neutral, angry) and category hints
    for a ticket using simple keyword rules. This is only a hint for triage, not a final decision.
    Input: the ticket message as text."""
    r = _urgency_rules(message)
    return (f"URGENCY: {r['urgency']} | SENTIMENT: {r['sentiment']} | "
            f"CATEGORY_HINT: {', '.join(r['hints'])} | NOTE: keyword rules only, a hint for triage")
