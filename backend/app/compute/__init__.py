"""ComputeProvider selection."""

from __future__ import annotations

from app.compute.base import ComputeProvider
from app.core.config import settings

_instances: dict[str, ComputeProvider] = {}


def get_provider(kind: str | None = None) -> ComputeProvider:
    selected = kind or settings.compute_provider
    if selected not in _instances:
        if selected == "local-docker":
            from app.compute.local_docker import LocalDockerProvider

            _instances[selected] = LocalDockerProvider()
        elif selected == "local-process":
            from app.compute.local_process import LocalProcessProvider

            _instances[selected] = LocalProcessProvider()
        elif selected == "mock":
            from app.compute.mock import MockProvider

            _instances[selected] = MockProvider()
        else:
            raise ValueError(f"Bilinmeyen compute provider: {selected}")
    return _instances[selected]


__all__ = ["ComputeProvider", "get_provider"]
