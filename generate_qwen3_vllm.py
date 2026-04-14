#!/usr/bin/env python
"""Use vLLM + Qwen3 to generate responses for a JSONL dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate responses for a JSONL file with vLLM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_jsonl",
        type=Path,
        required=True,
        help="Input JSONL file. Each line must contain the query key.",
    )
    parser.add_argument(
        "--output_jsonl",
        type=Path,
        required=True,
        help="Output JSONL file. Original fields are preserved and a response field is added.",
    )
    parser.add_argument(
        "--prompt_file",
        type=Path,
        required=True,
        help="TXT file containing the custom system prompt.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-32B",
        help="Hugging Face model name or local model path.",
    )
    parser.add_argument(
        "--query_key",
        type=str,
        default="query",
        help="Field name that contains the input question.",
    )
    parser.add_argument(
        "--response_key",
        type=str,
        default="response",
        help="Field name to store the generated response.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Number of requests sent to vLLM per batch.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="Maximum new tokens to generate for each sample.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus sampling top_p value.",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="Repetition penalty for generation.",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=1,
        help="Tensor parallel size passed to vLLM.",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory reserved by vLLM.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Model dtype used by vLLM, such as auto, float16, or bfloat16.",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=32768,
        help="Maximum model context length for vLLM.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for generation.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Pass trust_remote_code=True to tokenizer and vLLM.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    system_prompt = args.prompt_file.read_text(encoding="utf-8").strip()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        seed=args.seed,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
    )

    processed = 0
    batch_items = []
    batch_prompts = []

    with args.output_jsonl.open("w", encoding="utf-8", newline="\n") as writer:
        with args.input_jsonl.open("r", encoding="utf-8") as reader:
            for raw_line in reader:
                item = json.loads(raw_line.strip())
                query = item[args.query_key].strip()
                prompt = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )

                batch_items.append(item)
                batch_prompts.append(prompt)

                if len(batch_items) < args.batch_size:
                    continue

                outputs = llm.generate(batch_prompts, sampling_params, use_tqdm=False)

                for batch_item, output in zip(batch_items, outputs):
                    result = dict(batch_item)
                    result[args.response_key] = output.outputs[0].text.strip()
                    writer.write(json.dumps(result, ensure_ascii=False) + "\n")

                processed += len(batch_items)
                print(f"Processed {processed} samples...", flush=True)
                batch_items = []
                batch_prompts = []

        if batch_items:
            outputs = llm.generate(batch_prompts, sampling_params, use_tqdm=False)

            for batch_item, output in zip(batch_items, outputs):
                result = dict(batch_item)
                result[args.response_key] = output.outputs[0].text.strip()
                writer.write(json.dumps(result, ensure_ascii=False) + "\n")

            processed += len(batch_items)
            print(f"Processed {processed} samples...", flush=True)

    print(f"Done. Results saved to: {args.output_jsonl}", flush=True)


if __name__ == "__main__":
    main()
