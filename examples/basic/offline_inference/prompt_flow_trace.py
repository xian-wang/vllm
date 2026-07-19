# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run one request and generate a semantic Prompt Flow Trace.

The environment variables must be set before importing vllm so the engine is
constructed in the deliberately narrow mode supported by this learning aid.
"""

import argparse
import os
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="Explain paged attention briefly.")
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("prompt_flow_trace"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["VLLM_PROMPT_FLOW_TRACE"] = str(args.output_dir)

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        enforce_eager=True,
        tensor_parallel_size=1,
    )
    outputs = llm.generate(
        [args.prompt],
        SamplingParams(temperature=0, max_tokens=args.max_tokens),
    )

    print(outputs[0].outputs[0].text)
    print(f"Prompt Flow Trace written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
