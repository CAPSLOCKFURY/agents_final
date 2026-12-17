"""Structured multi-agent trajectory logger with per-step agent_name attribution."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TrajectoryLogger:
    """Logs multi-agent execution steps into structured JSON."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.start_time = time.monotonic()
        self.current_run_id: str = "default"
        self.current_query: str = ""

    def start_run(self, run_id: str, query: str) -> None:
        """Start a new logging run for a query."""
        self.current_run_id = run_id
        self.current_query = query
        self.start_time = time.monotonic()

    def log_step(
        self,
        step_num: int,
        agent_name: str,
        node: str,
        input_data: str,
        output_data: str,
        tool_calls: list[Any] | None = None,
        duration_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a single graph execution step tagged with agent_name."""
        now_elapsed = int((time.monotonic() - self.start_time) * 1000)
        entry: dict[str, Any] = {
            "run_id": self.current_run_id,
            "step_number": step_num,
            "agent_name": agent_name,
            "node_name": node,
            "input": str(input_data)[:600],
            "output": str(output_data)[:600],
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "duration_ms": duration_ms if duration_ms is not None else now_elapsed,
            "elapsed_ms": now_elapsed,
        }
        if metadata:
            entry["metadata"] = metadata
        self.steps.append(entry)
        return entry

    def get_run_steps(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Return steps filtered by run_id (or all steps if run_id is None)."""
        if run_id is None:
            return list(self.steps)
        return [s for s in self.steps if s["run_id"] == run_id]

    def save(self, filepath: str | Path = "trajectory.json") -> Path:
        """Persist full multi-agent trajectory to a JSON file."""
        target = Path(filepath)
        total_time_ms = int((time.monotonic() - self.start_time) * 1000)
        agents_involved = sorted({s["agent_name"] for s in self.steps})
        payload = {
            "total_steps": len(self.steps),
            "agents_involved": agents_involved,
            "total_time_ms": total_time_ms,
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "trajectory": self.steps,
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return target
