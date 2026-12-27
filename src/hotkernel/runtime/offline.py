"""Network-dependent integrations are optional for local profiling."""

import os


def is_offline() -> bool:
    """Check the explicit hotkernel policy, including when loaded as an MCP module."""
    return os.environ.get("HOTKERNEL_OFFLINE", "").lower() in {"1", "true", "yes", "on"}
