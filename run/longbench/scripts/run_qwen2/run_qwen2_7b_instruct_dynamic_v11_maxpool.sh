
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
SAVE_DIR="$REPO_ROOT/results"
MODEL_PATH="$REPO_ROOT/models/qwen2-7b-instruct"
METHOD="DynamicKV_v11"
# MAX_CAPACITY_PROMPTS=1024
WINDOW_SIZE=8
KERNEL_SIZES=7
POOLING="maxpool"
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
# mcps=(64 96 128 256 512 1024 2048)
mcps=(64 512 1024)

for mcp in "${mcps[@]}"; do
    CUDA_VISIBLE_DEVICES=0 python3 "$REPO_ROOT/run/longbench/pred.py" \
        --dataset_file "$REPO_ROOT/data/LongBench" \
        --save_dir "$SAVE_DIR" \
        --model_path "$MODEL_PATH" \
        --method "$METHOD" \
        --max_capacity_prompts "$mcp" \
        --window_size "$WINDOW_SIZE" \
        --kernel_sizes "$KERNEL_SIZES" \
        --pooling "$POOLING" \
        --max_num_examples 50 \
        --datasets "qasper" "hotpotqa" "multi_news" "passage_retrieval_en" \
        --method "fullkv"  \
        --profile_perf --perf_repeats 3 --perf_diagnostics \
        --perf_warmups 0 \
        > "$LOG_DIR/${METHOD}_${mcp}_${WINDOW_SIZE}_${KERNEL_SIZES}_${POOLING}_${MODEL_PATH##*/}" 2>&1
done