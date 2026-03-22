#!/bin/bash
#SBATCH --job-name=smtlib-generate
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --requeue
#SBATCH --time=2-00:00:00

###############################################################################
# Generate SMT-LIB programs using a served LLM endpoint.
#
# Parameterized via environment variables:
#   BENCHMARK     (required)  Benchmark name or "all"
#   MODEL         (required)  Model name (for API identification)
#   SERVER_URL    (required)  Base URL of the served model, e.g. http://host:39877/v1
#   MAX_TOKENS    (default 4096)
#   TEMPERATURE   (default 0.7)
#   CONCURRENCY   (default 128)
#   OUTPUT_DIR    (default outputs/)
#   HF_DATASET    (optional) HuggingFace dataset repo to push results to
#
# Example:
#   sbatch --export=BENCHMARK=folio,MODEL=Qwen/Qwen3-32B,SERVER_URL=http://a0101:39877/v1 \
#       generate_smtlib.slurm
###############################################################################

set -x -e

source ~/.bashrc
# Activate your venv/conda environment here:
# source /path/to/your/venv/bin/activate

BENCHMARK="${BENCHMARK:?BENCHMARK must be set}"
MODEL="${MODEL:?MODEL must be set}"
SERVER_URL="${SERVER_URL:?SERVER_URL must be set}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-0.7}"
CONCURRENCY="${CONCURRENCY:-128}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

mkdir -p "$OUTPUT_DIR" logs

# Construct output filename
MODEL_SHORT=$(echo "$MODEL" | tr '/' '_')
OUTFILE="${OUTPUT_DIR}/${BENCHMARK}_${MODEL_SHORT}_gen.jsonl"

echo "Generating SMT-LIB for benchmark=$BENCHMARK model=$MODEL"
echo "  Server: $SERVER_URL"
echo "  Output: $OUTFILE"

EXTRA_ARGS=""
if [ -n "$HF_DATASET" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --output-dataset-name $HF_DATASET"
fi

python scripts/generate_smtlib.py \
    --benchmark "$BENCHMARK" \
    --model "$MODEL" \
    --base-url "$SERVER_URL" \
    --max-tokens "$MAX_TOKENS" \
    --temperature "$TEMPERATURE" \
    --concurrency "$CONCURRENCY" \
    --outfile-json-filename "$OUTFILE" \
    --extract-smtlib \
    --enable-thinking \
    $EXTRA_ARGS

echo "Generation complete: $OUTFILE"
