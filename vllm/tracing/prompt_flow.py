# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Semantic prompt-flow tracing for focused source-code walkthroughs.

This tracer is intentionally narrow. It supports one request in an offline,
single-process V1 engine using Model Runner V2. It records small, structured
state summaries without copying accelerator tensors to the host.
"""

import atexit
import enum
import json
import os
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_OUTPUT_DIR = "prompt_flow_trace"
_MAX_TOKEN_PREVIEW = 16
_MAX_DETAIL_CHARS = 240


def summarize_token_ids(token_ids: list[int] | None) -> dict[str, Any]:
    """Return a bounded token-id summary."""
    if token_ids is None:
        return {"count": None, "head": [], "tail": []}
    head = token_ids[:_MAX_TOKEN_PREVIEW]
    tail = token_ids[-_MAX_TOKEN_PREVIEW:] if len(token_ids) > len(head) else []
    return {"count": len(token_ids), "head": head, "tail": tail}


def summarize_tensor(name: str, tensor: torch.Tensor) -> dict[str, Any]:
    """Summarize tensor metadata without reading its values."""
    return {
        "name": name,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "device": str(tensor.device),
        "stride": list(tensor.stride()),
        "numel": tensor.numel(),
        "bytes": tensor.numel() * tensor.element_size(),
        "requires_grad": tensor.requires_grad,
    }


def summarize_tensors(value: Any, prefix: str = "") -> list[dict[str, Any]]:
    """Recursively collect tensor metadata from common containers."""
    tensors: list[dict[str, Any]] = []

    def visit(item: Any, name: str, depth: int) -> None:
        if depth > 4:
            return
        if isinstance(item, torch.Tensor):
            tensors.append(summarize_tensor(name or "tensor", item))
        elif isinstance(item, dict):
            for key, child in item.items():
                child_name = f"{name}.{key}" if name else str(key)
                visit(child, child_name, depth + 1)
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item[:32]):
                child_name = f"{name}[{index}]" if name else f"[{index}]"
                visit(child, child_name, depth + 1)

    visit(value, prefix, 0)
    return tensors


def summarize_request(request: Any) -> dict[str, Any]:
    """Summarize the scheduler-visible state of one request."""
    prompt_token_ids = getattr(request, "prompt_token_ids", None)
    output_token_ids = getattr(request, "output_token_ids", None)
    status = getattr(request, "status", None)
    return {
        "request_id": getattr(request, "request_id", None),
        "status": getattr(status, "name", str(status) if status is not None else None),
        "prompt_tokens": (
            len(prompt_token_ids) if prompt_token_ids is not None else None
        ),
        "output_tokens": (
            len(output_token_ids) if output_token_ids is not None else None
        ),
        "num_tokens": getattr(request, "num_tokens", None),
        "num_computed_tokens": getattr(request, "num_computed_tokens", None),
        "num_in_flight_tokens": getattr(request, "num_in_flight_tokens", None),
        "max_tokens": getattr(request, "max_tokens", None),
        "is_prefill_chunk": getattr(request, "is_prefill_chunk", None),
    }


def summarize_engine_input(engine_input: Any) -> dict[str, Any]:
    """Summarize rendered engine input without retaining prompt text."""
    token_ids: list[int] | None = None
    prompt_type: str | None = None

    def find_prompt(item: Any, depth: int = 0) -> None:
        nonlocal token_ids, prompt_type
        if depth > 5 or token_ids is not None:
            return
        if isinstance(item, dict):
            if prompt_type is None and isinstance(item.get("type"), str):
                prompt_type = item["type"]
            candidate = item.get("prompt_token_ids")
            if isinstance(candidate, list):
                token_ids = candidate
                return
            for child in item.values():
                find_prompt(child, depth + 1)
        elif isinstance(item, (list, tuple)):
            for child in item:
                find_prompt(child, depth + 1)

    find_prompt(engine_input)
    return {
        "type": prompt_type,
        "prompt_token_ids": summarize_token_ids(token_ids),
        "tensors": summarize_tensors(engine_input, "engine_input"),
    }


def _json_safe(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "<max-depth>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return summarize_tensor("tensor", value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value), depth + 1)
    if isinstance(value, dict):
        return {str(key): _json_safe(child, depth + 1) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(child, depth + 1) for child in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (RuntimeError, TypeError, ValueError):
            pass
    return repr(value)


def _markdown(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    value = value.replace("\n", " ").replace("|", "\\|")
    if len(value) > _MAX_DETAIL_CHARS:
        value = value[: _MAX_DETAIL_CHARS - 1] + "…"
    return value


class PromptFlowTracer:
    """Collect prompt-flow events and derive human-readable reports."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "prompt_flow.jsonl"
        self._events_file = self.events_path.open("w", encoding="utf-8")
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._seq = 0
        self._request_id: str | None = None
        self._current_iteration: int | None = None
        self._current_phase: str | None = None
        self._finalized = False
        atexit.register(self.finalize)
        logger.info("Prompt Flow Trace enabled: %s", self.output_dir)

    def require_single_request_count(self, count: int) -> None:
        if count != 1:
            raise RuntimeError(
                "Prompt Flow Trace currently supports exactly one request; "
                f"received {count}."
            )

    def register_request(self, request_id: str) -> None:
        if self._request_id is None:
            self._request_id = request_id
        elif self._request_id != request_id:
            raise RuntimeError(
                "Prompt Flow Trace currently supports one request per run; "
                f"already tracing {self._request_id!r}, got {request_id!r}."
            )

    def require_model_runner_v2(self, enabled: bool) -> None:
        if not enabled:
            raise RuntimeError("Prompt Flow Trace currently requires Model Runner V2.")

    def require_single_process(self, world_size: int) -> None:
        if world_size != 1:
            raise RuntimeError(
                "Prompt Flow Trace currently requires TP=PP=DP=1; "
                f"received world size {world_size}."
            )

    def emit(
        self,
        component: str,
        event: str,
        *,
        request_id: str | None = None,
        iteration: int | None = None,
        phase: str | None = None,
        **payload: Any,
    ) -> None:
        with self._lock:
            if self._finalized:
                return
            if request_id is not None:
                self.register_request(request_id)
            if iteration is not None:
                self._current_iteration = iteration
            else:
                iteration = self._current_iteration
            if phase is not None:
                self._current_phase = phase
            else:
                phase = self._current_phase
            self._seq += 1
            record = {
                "seq": self._seq,
                "timestamp_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
                "pid": os.getpid(),
                "component": component,
                "event": event,
                "request_id": request_id or self._request_id,
                "iteration": iteration,
                "phase": phase,
                "payload": _json_safe(payload),
            }
            self._events.append(record)
            self._events_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._events_file.flush()
            logger.info(
                "[prompt-flow] #%d %s.%s iteration=%s phase=%s",
                self._seq,
                component,
                event,
                iteration,
                phase,
            )

    def finalize(self) -> None:
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
            self._events_file.flush()
            self._events_file.close()
            events = list(self._events)

        self._write_prompt_flow(events)
        self._write_scheduler_steps(events)
        self._write_tensor_shapes(events)
        self._write_mermaid(events)
        logger.info("Prompt Flow Trace reports written to %s", self.output_dir)

    def _write_prompt_flow(self, events: list[dict[str, Any]]) -> None:
        lines = [
            "# Prompt Flow Trace",
            "",
            "| Seq | Iteration | Component | Event | Phase | Request | Details |",
            "|---:|---:|---|---|---|---|---|",
        ]
        for event in events:
            lines.append(
                "| {seq} | {iteration} | {component} | {name} | {phase} | "
                "{request_id} | {details} |".format(
                    seq=event["seq"],
                    iteration=event["iteration"]
                    if event["iteration"] is not None
                    else "",
                    component=event["component"],
                    name=event["event"],
                    phase=event["phase"] or "",
                    request_id=event["request_id"] or "",
                    details=_markdown(event["payload"]),
                )
            )
        (self.output_dir / "prompt_flow.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def _write_scheduler_steps(self, events: list[dict[str, Any]]) -> None:
        schedules = {
            event["iteration"]: event
            for event in events
            if event["event"] == "schedule.end"
        }
        outputs = {
            event["iteration"]: event
            for event in events
            if event["event"] == "output.received"
        }
        lines = [
            "# Scheduler Steps",
            "",
            "| Iteration | Phase | Waiting | Running | Computed | Scheduled | "
            "Blocks | Free blocks | Sampled | Finished |",
            "|---:|---|---|---|---|---|---|---|---|---|",
        ]
        for iteration, event in sorted(schedules.items()):
            payload = event["payload"]
            output_payload = outputs.get(iteration, {}).get("payload", {})
            before = payload.get("request_before", {})
            after = payload.get("request_after", {})
            waiting = (
                f"{payload.get('waiting_before', '')}"
                f"→{payload.get('waiting_after', '')}"
            )
            running = (
                f"{payload.get('running_before', '')}"
                f"→{payload.get('running_after', '')}"
            )
            computed = (
                f"{before.get('num_computed_tokens', '')}"
                f"→{after.get('num_computed_tokens', '')}"
            )
            free_blocks = (
                f"{payload.get('free_blocks_before', '')}"
                f"→{payload.get('free_blocks_after', '')}"
            )
            lines.append(
                "| {iteration} | {phase} | {waiting} | {running} | {computed} | "
                "{scheduled} | {blocks} | {free_blocks} | {sampled} | "
                "{finished} |".format(
                    iteration=iteration,
                    phase=event["phase"] or "",
                    waiting=waiting,
                    running=running,
                    computed=computed,
                    scheduled=_markdown(payload.get("num_scheduled_tokens")),
                    blocks=_markdown(payload.get("block_ids")),
                    free_blocks=free_blocks,
                    sampled=_markdown(output_payload.get("sampled_token_ids")),
                    finished=_markdown(output_payload.get("finished_req_ids")),
                )
            )
        (self.output_dir / "scheduler_steps.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def _write_tensor_shapes(self, events: list[dict[str, Any]]) -> None:
        lines = [
            "# Tensor Shapes",
            "",
            "| Iteration | Component | Event | Tensor | Shape | Dtype | Device | "
            "Stride | Numel | Bytes |",
            "|---:|---|---|---|---|---|---|---|---:|---:|",
        ]
        for event in events:
            tensors = event["payload"].get("tensors", [])
            for tensor in tensors:
                lines.append(
                    "| {iteration} | {component} | {event_name} | {name} | "
                    "{shape} | {dtype} | {device} | {stride} | {numel} | "
                    "{bytes} |".format(
                        iteration=event["iteration"]
                        if event["iteration"] is not None
                        else "",
                        component=event["component"],
                        event_name=event["event"],
                        name=_markdown(tensor.get("name")),
                        shape=_markdown(tensor.get("shape")),
                        dtype=_markdown(tensor.get("dtype")),
                        device=_markdown(tensor.get("device")),
                        stride=_markdown(tensor.get("stride")),
                        numel=tensor.get("numel", ""),
                        bytes=tensor.get("bytes", ""),
                    )
                )
        (self.output_dir / "tensor_shapes.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def _write_mermaid(self, events: list[dict[str, Any]]) -> None:
        aliases = {
            "renderer": "Renderer",
            "input_processor": "InputProcessor",
            "llm_engine": "LLMEngine",
            "engine_core": "EngineCore",
            "scheduler": "Scheduler",
            "kv_cache": "KVCache",
            "model_runner": "ModelRunnerV2",
            "output_processor": "OutputProcessor",
        }
        present = [
            component
            for component in aliases
            if any(event["component"] == component for event in events)
        ]
        lines = ["sequenceDiagram", "    participant User"]
        lines.extend(f"    participant {aliases[component]}" for component in present)
        previous = "User"
        for event in events:
            target = aliases.get(event["component"])
            if target is None:
                continue
            message = event["event"]
            if event["phase"]:
                message += f" ({event['phase']})"
            if event["iteration"] is not None:
                message += f" [step {event['iteration']}]"
            message = message.replace("\n", " ").replace(":", "-")
            if target == previous:
                lines.append(f"    Note over {target}: {message}")
            else:
                lines.append(f"    {previous}->>{target}: {message}")
            previous = target
        if previous != "User":
            lines.append(f"    {previous}-->>User: request complete")
        (self.output_dir / "sequence.mmd").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


_tracer: PromptFlowTracer | None = None
_tracer_lock = threading.Lock()


def get_prompt_flow_tracer() -> PromptFlowTracer | None:
    """Return the process-local tracer when explicitly enabled."""
    global _tracer
    setting = envs.VLLM_PROMPT_FLOW_TRACE
    if not setting:
        return None
    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise RuntimeError(
            "Prompt Flow Trace currently supports single-process execution only. "
            "Set VLLM_ENABLE_V1_MULTIPROCESSING=0 before importing vllm."
        )
    if _tracer is None:
        with _tracer_lock:
            if _tracer is None:
                output_dir = Path(_DEFAULT_OUTPUT_DIR if setting == "1" else setting)
                _tracer = PromptFlowTracer(output_dir)
    return _tracer


def prompt_flow_emit(
    component: str,
    event: str,
    *,
    request_id: str | None = None,
    iteration: int | None = None,
    phase: str | None = None,
    **payload: Any,
) -> None:
    tracer = get_prompt_flow_tracer()
    if tracer is not None:
        tracer.emit(
            component,
            event,
            request_id=request_id,
            iteration=iteration,
            phase=phase,
            **payload,
        )


def prompt_flow_finalize() -> None:
    tracer = get_prompt_flow_tracer()
    if tracer is not None:
        tracer.finalize()


def reset_prompt_flow_tracer_for_tests() -> None:
    """Reset global state. Intended only for isolated unit tests."""
    global _tracer
    if _tracer is not None:
        _tracer.finalize()
    _tracer = None
