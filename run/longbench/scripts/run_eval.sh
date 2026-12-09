#!/bin/bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
folders=("$REPO_ROOT/results/qwen2-7b-instruct_dynamickv_v11_512_8_7_maxpool")

for folder in "${folders[@]}"; do
    python3 "$REPO_ROOT/run/longbench/eval.py" --results_dir "$folder" &
done