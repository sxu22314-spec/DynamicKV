#!/bin/bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
folders=("$REPO_ROOT/results/qwen2-7b-instruct_dynamikv_v11_64_8_7_maxpool"
         "$REPO_ROOT/results/qwen2-7b-instruct_dynamikv_v11_2a_64_8_7_maxpool"
        )

for folder in "${folders[@]}"; do
    python3 "$REPO_ROOT/run/longbench/eval.py" --results_dir "$folder" &
done