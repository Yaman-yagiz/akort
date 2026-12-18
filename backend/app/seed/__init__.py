"""Seed data (Section 16).

Run with `python -m app.cli seed`. Idempotent: it does not recreate existing
records.
"""

from app.seed.core import seed_all

__all__ = ["seed_all"]
