"""LLM setup, retry and fallback."""
import os
import time
from crewai import LLM

GEMINI_MODEL = "gemini/gemini-3.5-flash-lite"   # confirm the current model name in the provider dashboard

# Only these errors are temporary, so only these are worth retrying
TRANSIENT_MARKERS = ["503", "429", "UNAVAILABLE", "overloaded", "RESOURCE_EXHAUSTED", "rate limit"]


def make_llm_chain(api_key: str = None) -> list:
    """Return [(name, llm)] in priority order. The key comes from the argument or GEMINI_API_KEY.
    The key is passed to the LLM object, not written into os.environ, so sessions do not share it."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("No Gemini API key. Set GEMINI_API_KEY or pass api_key.")
    return [("gemini", LLM(model=GEMINI_MODEL, temperature=0, api_key=key))]


def is_transient(error) -> bool:
    """Return True if the error looks temporary (overload or rate limit)."""
    return any(m.lower() in str(error).lower() for m in TRANSIENT_MARKERS)


def is_daily_quota(error) -> bool:
    """A per-day quota error will not clear with a short wait, so retrying is pointless."""
    text = str(error).lower()
    return "per day" in text or "perday" in text


def run_with_fallback(task_fn, llms, max_tries=4, base_wait=30):
    """Run task_fn(llm) with the first LLM that works.
    llms: list of (name, llm) in priority order. Returns (result, name_of_llm_used).
    Temporary errors wait 30s, 60s, 120s before retrying the same LLM."""
    last_error = None
    for name, llm in llms:
        for attempt in range(1, max_tries + 1):
            try:
                return task_fn(llm), name
            except Exception as e:
                last_error = e
                if is_transient(e) and not is_daily_quota(e) and attempt < max_tries:
                    wait = base_wait * (2 ** (attempt - 1))
                    print(f"[{name}] temporary error (try {attempt}/{max_tries}). Waiting {wait}s...")
                    time.sleep(wait)
                    continue
                print(f"[{name}] giving up: {type(e).__name__}: {str(e)[:120]}")
                break
    raise RuntimeError("All LLMs failed") from last_error
