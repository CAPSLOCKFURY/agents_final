"""Observability, LangSmith configuration, local span tracing, and trace dashboard rendering."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from config import TRACES_DIR, AppConfig, load_config


def _utc_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def configure_observability() -> AppConfig:
    """Configure LangSmith tracing environment variables from .env and ensure traces dir exists."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    return load_config()


@dataclass
class TokenMetrics:
    """Tracks token consumption across LLM calls."""

    model: str
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class TraceSpan:
    """Hierarchical trace span compatible with LangSmith RunTree semantics."""

    span_id: str
    parent_span_id: str | None
    name: str
    run_type: str  # "chain" | "llm" | "tool" | "guardrail" | "hitl"
    start_time: str
    end_time: str | None = None
    duration_ms: float = 0.0
    status: str = "ok"
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "run_type": self.run_type,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "metadata": self.metadata,
            "error": self.error,
        }


class LocalTraceCollector:
    """Collects hierarchical spans locally and exports JSON traces."""

    def __init__(
        self,
        project_name: str,
        model: str,
        langsmith_cloud_enabled: bool = False,
    ) -> None:
        self.trace_id = str(uuid.uuid4())
        self.project_name = project_name
        self.model = model
        self.langsmith_cloud_enabled = langsmith_cloud_enabled
        self.created_at = _utc_iso()
        self.spans: list[TraceSpan] = []
        self._stack: list[str] = []
        self._started_perf = time.perf_counter()

    @property
    def current_parent_id(self) -> str | None:
        return self._stack[-1] if self._stack else None

    @contextmanager
    def span(
        self,
        name: str,
        run_type: str = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[TraceSpan]:
        span_obj = TraceSpan(
            span_id=str(uuid.uuid4()),
            parent_span_id=self.current_parent_id,
            name=name,
            run_type=run_type,
            start_time=_utc_iso(),
            inputs=inputs or {},
            metadata=metadata or {},
        )
        self.spans.append(span_obj)
        self._stack.append(span_obj.span_id)
        t0 = time.perf_counter()
        try:
            yield span_obj
        except Exception as exc:
            span_obj.status = "error"
            span_obj.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span_obj.duration_ms = (time.perf_counter() - t0) * 1000.0
            span_obj.end_time = _utc_iso()
            self._stack.pop()

    def record_event(
        self,
        name: str,
        run_type: str,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
        status: str = "ok",
    ) -> TraceSpan:
        now = _utc_iso()
        span_obj = TraceSpan(
            span_id=str(uuid.uuid4()),
            parent_span_id=self.current_parent_id,
            name=name,
            run_type=run_type,
            start_time=now,
            end_time=now,
            duration_ms=duration_ms,
            status=status,
            inputs=inputs or {},
            outputs=outputs or {},
            metadata=metadata or {},
        )
        self.spans.append(span_obj)
        return span_obj

    def save(self, filename: str, metrics: TokenMetrics | None = None) -> Path:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACES_DIR / filename
        payload = {
            "trace_id": self.trace_id,
            "project": self.project_name,
            "model": self.model,
            "langsmith_cloud_enabled": self.langsmith_cloud_enabled,
            "created_at": self.created_at,
            "total_duration_ms": round((time.perf_counter() - self._started_perf) * 1000.0, 2),
            "span_count": len(self.spans),
            "metrics": metrics.to_dict() if metrics else {},
            "spans": [s.to_dict() for s in self.spans],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path


class LangChainTraceCallback(BaseCallbackHandler):
    """LangChain callback handler recording LLM calls and token usage into LocalTraceCollector."""

    def __init__(self, collector: LocalTraceCollector, metrics: TokenMetrics) -> None:
        self.collector = collector
        self.metrics = metrics
        self._starts: dict[str, float] = {}

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id, **kwargs) -> None:
        self._starts[str(run_id)] = time.perf_counter()

    def on_chat_model_start(self, serialized: dict[str, Any], messages, *, run_id, **kwargs) -> None:
        self._starts[str(run_id)] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id, **kwargs) -> None:
        duration_ms = (time.perf_counter() - self._starts.pop(str(run_id), time.perf_counter())) * 1000.0
        self.metrics.llm_calls += 1

        in_tok = 0
        out_tok = 0
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage_meta = getattr(msg, "usage_metadata", None) if msg else None
                if isinstance(usage_meta, dict):
                    in_tok += int(usage_meta.get("input_tokens", 0) or 0)
                    out_tok += int(usage_meta.get("output_tokens", 0) or 0)

        self.metrics.input_tokens += in_tok
        self.metrics.output_tokens += out_tok

        self.collector.record_event(
            name=f"llm:{self.metrics.model}",
            run_type="llm",
            outputs={"input_tokens": in_tok, "output_tokens": out_tok},
            duration_ms=duration_ms,
        )


def render_trace_dashboard(
    trace_path: Path | str,
    output_image: Path | str | None = None,
) -> Path:
    """Render a compact visual observability dashboard PNG from a saved JSON trace."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trace_file = Path(trace_path)
    with open(trace_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    spans = data.get("spans", [])
    metrics = data.get("metrics", {})
    target_img = Path(output_image) if output_image else TRACES_DIR / "dashboard.png"
    target_img.parent.mkdir(parents=True, exist_ok=True)

    # Filter interesting spans (exclude zero-ms noise if many spans exist)
    shown = spans[-18:] if len(spans) > 18 else spans
    labels = [f"{s['run_type']}: {s['name'][:32]}" for s in shown]
    durations = [max(float(s.get("duration_ms", 0.0)), 1.0) for s in shown]

    color_map = {
        "chain": "#4C78A8",
        "llm": "#F58518",
        "tool": "#54A24B",
        "guardrail": "#E45756",
        "hitl": "#B279A2",
    }
    colors = [color_map.get(s.get("run_type", "chain"), "#72B7B2") for s in shown]

    # Count by run_type
    type_counts: dict[str, int] = {}
    for s in spans:
        rt = s.get("run_type", "other")
        type_counts[rt] = type_counts.get(rt, 0) + 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    fig.suptitle(
        f"MAS Observability Dashboard | model={data.get('model')} | "
        f"spans={len(spans)} | tokens={metrics.get('total_tokens', 0)}",
        fontsize=11,
        fontweight="bold",
    )

    y_pos = list(range(len(labels)))
    ax1.barh(y_pos, durations, color=colors)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Duration (ms)")
    ax1.set_title("Recent Span Latencies")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    rt_names = list(type_counts.keys())
    rt_vals = [type_counts[k] for k in rt_names]
    rt_colors = [color_map.get(k, "#72B7B2") for k in rt_names]
    ax2.bar(rt_names, rt_vals, color=rt_colors)
    ax2.set_ylabel("Count")
    ax2.set_title("Spans by Type")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(target_img, dpi=140)
    plt.close(fig)
    return target_img
