"""Run one ticket with retry. Never raises: failures are returned in the 'error' field."""
import time

from src.agents import build_agents
from src.crew import run_one_attempt
from src.evaluation import parse_memo
from src.llm import run_with_fallback


def run_ticket(ticket_id: str, message: str, order_id: str, llm_chain: list,
               max_tries: int = 4, base_wait: int = 30) -> dict:
    start = time.time()
    record = {"ticket_id": ticket_id, "llm_used": "", "seconds": 0.0, "error": "",
              "assigned_to": "", "priority": "", "needs_review": "", "memo": ""}

    def task_fn(llm):
        # Fresh agents on every attempt, so a retry starts clean
        return run_one_attempt(build_agents(llm), ticket_id, message, order_id)

    try:
        memo, used = run_with_fallback(task_fn, llm_chain, max_tries=max_tries, base_wait=base_wait)
        parsed = parse_memo(memo)
        record.update(llm_used=used, memo=memo, assigned_to=parsed["assigned_to"],
                      priority=parsed["priority"], needs_review=parsed["needs_human_review"])
    except Exception as e:
        cause = e.__cause__ or e
        record["error"] = f"{type(cause).__name__}: {str(cause)[:200]}"
    record["seconds"] = round(time.time() - start, 1)
    return record
