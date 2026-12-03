"""LangGraph Studio entrypoint; API credentials are loaded from the encrypted UI settings."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from job_assistant.runtime_credentials import RuntimeChatModel, runtime_search_config
from job_assistant.workflow import build_workflow


def _runtime_config(section: str) -> dict[str, Any]:
    if section == "search":
        return runtime_search_config()
    raise ValueError(f"Unsupported runtime settings section: {section}")


# LangGraph loads this graph once. Model and search settings are resolved from the
# encrypted local store at each node invocation, so saving in the UI needs no restart.
graph = build_workflow(
    RuntimeChatModel(),
    {},
    runtime_config_resolver=_runtime_config,
    use_in_memory_checkpointer=False,
)
