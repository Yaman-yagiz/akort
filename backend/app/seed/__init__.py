"""Seed verisi (Bolum 16).

`python -m app.cli seed` ile calistirilir. Idempotenttir: var olan kayitlari
yeniden olusturmaz.
"""

from app.seed.core import seed_all

__all__ = ["seed_all"]
