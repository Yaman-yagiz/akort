"""The checkpoint path a container reports must be under its own run's prefix.

The path comes from the event and the server later uses it with root identity
(the retention policy deletes it, resume reads it). Without validation a
compromised container could register another project's prefix as its own
checkpoint.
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
    # A trailing slash is harmless.
    assert own_checkpoint_prefix(RUN, f"runs/{RUN}/checkpoints/step-5/", 5) == (
        f"runs/{RUN}/checkpoints/step-5"
    )
    # If no path is reported, the default is still its own prefix.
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
