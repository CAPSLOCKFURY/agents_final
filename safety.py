"""Execution safety controls: max_steps, timeout, and repeated tool-call loop detection."""

from __future__ import annotations

import hashlib
import json
import time


DEFAULT_MAX_STEPS = 10
DEFAULT_TIMEOUT_SECONDS = 90.0
DEFAULT_MAX_REPEATS = 3


class LoopDetector:
    """Detects agent loops caused by consecutive identical tool calls."""

    def __init__(self, max_repeats: int = DEFAULT_MAX_REPEATS) -> None:
        self.recent_calls: list[str] = []
        self.max_repeats = max_repeats

    def reset(self) -> None:
        """Clear call history before a new run."""
        self.recent_calls.clear()

    def check(self, tool_name: str, args: dict) -> bool:
        """Return True if the same tool+args call repeats max_repeats times in a row."""
        normalized_args = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        call_signature = f"{tool_name}:{normalized_args}"
        call_hash = hashlib.md5(call_signature.encode("utf-8")).hexdigest()
        self.recent_calls.append(call_hash)

        if len(self.recent_calls) >= self.max_repeats:
            last_n = self.recent_calls[-self.max_repeats :]
            if len(set(last_n)) == 1:
                return True
        return False


class ExecutionGuard:
    """Enforces step count and wall-clock timeout limits during graph execution."""

    def __init__(
        self,
        max_steps: int = DEFAULT_MAX_STEPS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        self.start_time = time.monotonic()

    def reset(self) -> None:
        """Reset monotonic timer before a new run."""
        self.start_time = time.monotonic()

    def elapsed_seconds(self) -> float:
        """Elapsed time since reset in seconds."""
        return time.monotonic() - self.start_time

    def is_timeout(self) -> bool:
        """Return True if execution exceeded timeout_seconds."""
        return self.elapsed_seconds() >= self.timeout_seconds

    def is_max_steps_reached(self, current_step: int) -> bool:
        """Return True if step count reached max_steps."""
        return current_step >= self.max_steps
