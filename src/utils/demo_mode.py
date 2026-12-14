import os
from typing import Any, Dict, Optional


_TRUE_VALUES = {"1", "true", "yes", "on", "y"}


def is_demo_mode(context: Optional[Dict[str, Any]] = None) -> bool:
    """Return whether the app is running in demo mode."""
    if isinstance(context, dict) and bool(context.get("demo_mode")):
        return True
    return str(os.getenv("DEMO_MODE", "")).strip().lower() in _TRUE_VALUES


def set_demo_mode(enabled: bool) -> None:
    """Toggle demo mode for the current process."""
    os.environ["DEMO_MODE"] = "1" if enabled else "0"
