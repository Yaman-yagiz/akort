"""Konteynerin bildirdigi checkpoint yolu kendi kosusunun onekinde olmali.

Yol olaydan gelir ve sunucu onu sonra root kimligiyle kullanir (saklama
politikasi siler, devam ettirme okur). Dogrulanmazsa ele gecirilmis bir
konteyner baska bir projenin onekini kendi checkpoint'i gibi kaydettirebilirdi.
"""

from __future__ import annotations

import uuid

import pytest

RUN = uuid.UUID("11111111-1111-1111-1111-111111111111")
OTHER = uuid.UUID("22222222-2222-2222-2222-222222222222")


def test_own_prefix_is_accepted() -> None:
    from app.services.events import own_checkpoint_prefix

    assert own_checkpoint_prefix(RUN, f"runs/{RUN}/checkpoints/step-5", 5) == (
        f"runs/{RUN}/checkpoints/step-5"
    )
    # Sondaki egik cizgi zararsizdir.
    assert own_checkpoint_prefix(RUN, f"runs/{RUN}/checkpoints/step-5/", 5) == (
        f"runs/{RUN}/checkpoints/step-5"
    )
    # Yol bildirilmezse varsayilan yine kendi onekidir.
    assert own_checkpoint_prefix(RUN, None, 7) == f"runs/{RUN}/checkpoints/step-7"


@pytest.mark.parametrize(
    "reported",
    [
        f"runs/{OTHER}/checkpoints/step-5",
        f"runs/{RUN}/../{OTHER}/checkpoints/step-5",
        f"runs/{RUN}//checkpoints/step-5",
        f"runs/{RUN}/./checkpoints",
        f"/runs/{RUN}/checkpoints/step-5",
        f"exports/{RUN}/x",
        "datasets/projects/x",
        f"runs/{RUN}",
        f"runs/{RUN}\\\\..\\\\x",
    ],
)
def test_foreign_or_crafted_paths_are_rejected(reported: str) -> None:
    from app.services.events import own_checkpoint_prefix

    assert own_checkpoint_prefix(RUN, reported, 5) is None
