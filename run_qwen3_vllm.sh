#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-32B}"
INPUT_JSONL="${INPUT_JSONL:-$SCRIPT_DIR/input.jsonl}"
PROMPT_FILE="${PROMPT_FILE:-$SCRIPT_DIR/prompt.txt}"
OUTPUT_JSONL="${OUTPUT_JSONL:-$SCRIPT_DIR/output.jsonl}"

QUERY_KEY="${QUERY_KEY:-query}"
RESPONSE_KEY="${RESPONSE_KEY:-response}"

TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
DTYPE="${DTYPE:-bfloat16}"

BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
SEED="${SEED:-42}"

EXTRA_ARGS=()
if [[ "${TRUST_REMOTE_CODE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--trust_remote_code)
fi

"$PYTHON_BIN" "$SCRIPT_DIR/generate_qwen3_vllm.py" \
  --model "$MODEL_NAME" \
  --input_jsonl "$INPUT_JSONL" \
  --prompt_file "$PROMPT_FILE" \
  --output_jsonl "$OUTPUT_JSONL" \
  --query_key "$QUERY_KEY" \
  --response_key "$RESPONSE_KEY" \
  --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
  --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
  --max_model_len "$MAX_MODEL_LEN" \
  --dtype "$DTYPE" \
  --batch_size "$BATCH_SIZE" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --temperature "$TEMPERATURE" \
  --top_p "$TOP_P" \
  --repetition_penalty "$REPETITION_PENALTY" \
  --seed "$SEED" \
  "${EXTRA_ARGS[@]}" \
  "$@"
