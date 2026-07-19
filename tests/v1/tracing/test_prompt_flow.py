# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
import torch

from vllm.tracing.prompt_flow import PromptFlowTracer, summarize_tensor


def test_summarize_tensor_metadata() -> None:
    tensor = torch.empty((2, 3), dtype=torch.float16)

    summary = summarize_tensor("hidden_states", tensor)

    assert summary == {
        "name": "hidden_states",
        "shape": [2, 3],
        "dtype": "float16",
        "device": "cpu",
        "stride": [3, 1],
        "numel": 6,
        "bytes": 12,
        "requires_grad": False,
    }


def test_trace_generates_all_reports(tmp_path: Path) -> None:
    tracer = PromptFlowTracer(tmp_path)
    request_id = "request-0"
    before = {
        "num_computed_tokens": 0,
        "prompt_tokens": 3,
        "output_tokens": 0,
    }
    after = {**before, "num_computed_tokens": 3}

    tracer.emit("renderer", "render.start")
    tracer.emit(
        "scheduler",
        "schedule.end",
        request_id=request_id,
        iteration=1,
        phase="prefill",
        waiting_before=1,
        waiting_after=0,
        running_before=0,
        running_after=1,
        free_blocks_before=100,
        free_blocks_after=99,
        request_before=before,
        request_after=after,
        num_scheduled_tokens={request_id: 3},
        block_ids={request_id: [[7]]},
    )
    tracer.emit(
        "model_runner",
        "inputs.prepared",
        tensors=[summarize_tensor("input_ids", torch.empty(3, dtype=torch.int64))],
    )
    tracer.emit(
        "scheduler",
        "output.received",
        sampled_token_ids=[[42]],
        finished_req_ids=[],
    )
    tracer.emit("output_processor", "request.finished")
    tracer.finalize()

    expected_files = {
        "prompt_flow.jsonl",
        "prompt_flow.md",
        "scheduler_steps.md",
        "tensor_shapes.md",
        "sequence.mmd",
    }
    assert expected_files == {path.name for path in tmp_path.iterdir()}

    records = [
        json.loads(line)
        for line in (tmp_path / "prompt_flow.jsonl").read_text().splitlines()
    ]
    assert [record["seq"] for record in records] == list(range(1, len(records) + 1))
    assert records[2]["iteration"] == 1
    assert "prefill" in (tmp_path / "scheduler_steps.md").read_text()
    assert "input_ids" in (tmp_path / "tensor_shapes.md").read_text()
    assert "sequenceDiagram" in (tmp_path / "sequence.mmd").read_text()


def test_trace_rejects_a_second_request(tmp_path: Path) -> None:
    tracer = PromptFlowTracer(tmp_path)
    tracer.emit("scheduler", "request.queued", request_id="request-0")

    with pytest.raises(RuntimeError, match="one request per run"):
        tracer.emit("scheduler", "request.queued", request_id="request-1")

    tracer.finalize()


def test_trace_rejects_unsupported_execution_modes(tmp_path: Path) -> None:
    tracer = PromptFlowTracer(tmp_path)

    with pytest.raises(RuntimeError, match="Model Runner V2"):
        tracer.require_model_runner_v2(False)
    with pytest.raises(RuntimeError, match="TP=PP=DP=1"):
        tracer.require_single_process(2)

    tracer.finalize()
