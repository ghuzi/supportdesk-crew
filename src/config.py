"""Paths and constants shared by all modules."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
REPLIES_DIR = os.path.join(ROOT, "replies")   # reply_<ticket_id>.txt files (git-ignored)
EVAL_DIR = os.path.join(ROOT, "eval")
os.makedirs(REPLIES_DIR, exist_ok=True)

# Fixed "today" so refund day counts are reproducible with the synthetic data
TODAY = "2026-12-05"
