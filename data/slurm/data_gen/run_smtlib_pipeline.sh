#!/bin/bash
###############################################################################
# SMT-LIB Pipeline Orchestration Script
#
# Chains three SLURM jobs with dependencies:
#   1. serve_model.slurm   — Launch model server
#   2. generate_smtlib.slurm — Generate SMT-LIB programs (depends on 1)
#   3. verify_smtlib.slurm   — Verify with Z3 (depends on 2)
#
# Usage:
#   bash run_smtlib_pipeline.sh \
#       --model Qwen/Qwen3-32B \
#       --benchmark folio \
#       --tp 4 \
#       --nodes 1 \
#       --partition nextgen
#
#   # Run all benchmarks:
#   bash run_smtlib_pipeline.sh \
#       --model Qwen/Qwen3-32B \
#       --benchmark all \
#       --tp 4
#
#   # Large model across multiple nodes:
#   bash run_smtlib_pipeline.sh \
#       --model deepseek-ai/DeepSeek-R1 \
#       --benchmark folio \
#       --tp 4 \
#       --nodes 4 \
#       --partition longgpu
###############################################################################

set -euo pipefail

# ── Defaults ────────────────────────────────────────────────────────
MODEL=""
BENCHMARK="folio"
TP_SIZE=1
NUM_NODES=1
PARTITION="nextgen"
SERVER_PORT=39877
MAX_TOKENS=4096
TEMPERATURE=0.7
CONCURRENCY=128
OUTPUT_DIR="outputs"
HF_DATASET=""
CONTEXT_LENGTH=32768

# ── Parse arguments ─────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)        MODEL="$2"; shift 2 ;;
        --benchmark)    BENCHMARK="$2"; shift 2 ;;
        --tp)           TP_SIZE="$2"; shift 2 ;;
        --nodes)        NUM_NODES="$2"; shift 2 ;;
        --partition)    PARTITION="$2"; shift 2 ;;
        --port)         SERVER_PORT="$2"; shift 2 ;;
        --max-tokens)   MAX_TOKENS="$2"; shift 2 ;;
        --temperature)  TEMPERATURE="$2"; shift 2 ;;
        --concurrency)  CONCURRENCY="$2"; shift 2 ;;
        --output-dir)   OUTPUT_DIR="$2"; shift 2 ;;
        --hf-dataset)   HF_DATASET="$2"; shift 2 ;;
        --context-length) CONTEXT_LENGTH="$2"; shift 2 ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: bash run_smtlib_pipeline.sh --model MODEL --benchmark BENCHMARK [options]"
            exit 1 ;;
    esac
done

if [ -z "$MODEL" ]; then
    echo "Error: --model is required"
    exit 1
fi

# ── Derived values ──────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_SHORT=$(echo "$MODEL" | tr '/' '_')
OUTFILE="${OUTPUT_DIR}/${BENCHMARK}_${MODEL_SHORT}_gen.jsonl"
VERIFIED_FILE="${OUTPUT_DIR}/${BENCHMARK}_${MODEL_SHORT}_verified.jsonl"

mkdir -p "$OUTPUT_DIR" logs

echo "============================================"
echo "SMT-LIB Pipeline"
echo "  Model:     $MODEL"
echo "  Benchmark: $BENCHMARK"
echo "  TP:        $TP_SIZE"
echo "  Nodes:     $NUM_NODES"
echo "  Partition: $PARTITION"
echo "  Output:    $OUTFILE"
echo "============================================"

# ── Step 1: Launch model server ─────────────────────────────────────
echo ""
echo "Step 1: Submitting model server job..."

# Compute GPUs needed per node
GPUS_PER_NODE=$TP_SIZE
if [ "$GPUS_PER_NODE" -gt 4 ]; then
    GPUS_PER_NODE=4
fi

SERVE_JOB=$(sbatch --parsable \
    --partition="$PARTITION" \
    --nodes="$NUM_NODES" \
    --gres=gpu:$GPUS_PER_NODE \
    --export=ALL,MODEL_PATH="$MODEL",TP_SIZE="$TP_SIZE",NUM_NODES="$NUM_NODES",SERVER_PORT="$SERVER_PORT",CONTEXT_LENGTH="$CONTEXT_LENGTH" \
    "$SCRIPT_DIR/serve_model.slurm")

echo "  Serve job submitted: $SERVE_JOB"

# ── Step 2: Generate SMT-LIB programs (depends on serve) ───────────
echo ""
echo "Step 2: Submitting generation job (depends on serve)..."

# We need to know the server URL. Since we don't know the hostname yet,
# we write a wrapper that discovers it from the serve job's log file.
GEN_WRAPPER=$(mktemp /tmp/smtlib_gen_XXXXX.sh)
cat > "$GEN_WRAPPER" << 'WRAPPER_EOF'
#!/bin/bash
set -e

# Parse arguments passed as env vars
SERVE_JOB_ID="$1"
BENCHMARK="$2"
MODEL="$3"
MAX_TOKENS="$4"
TEMPERATURE="$5"
CONCURRENCY="$6"
OUTPUT_DIR="$7"
HF_DATASET="$8"
SERVER_PORT="$9"

# Find the serve job's log to extract server URL
SERVE_LOG=$(ls -t logs/sglang-serve-${SERVE_JOB_ID}.out 2>/dev/null | head -1)
if [ -z "$SERVE_LOG" ]; then
    echo "Warning: Could not find serve job log, using scontrol to find node..."
fi

# Get the first node of the serve job
SERVE_NODE=$(scontrol show job "$SERVE_JOB_ID" 2>/dev/null | grep -oP 'NodeList=\K\S+' | head -1)
if [ -z "$SERVE_NODE" ]; then
    echo "Error: Could not determine serve job node"
    exit 1
fi

# Resolve node IP
SERVE_IP=$(srun --nodes=1 --ntasks=1 -w "$SERVE_NODE" hostname -I 2>/dev/null | awk '{print $1}')
if [ -z "$SERVE_IP" ]; then
    SERVE_IP="$SERVE_NODE"
fi

SERVER_URL="http://${SERVE_IP}:${SERVER_PORT}/v1"
echo "Discovered server URL: $SERVER_URL"

# Wait for server to be healthy
echo "Checking server health..."
for i in $(seq 1 30); do
    if curl -s -o /dev/null "http://${SERVE_IP}:${SERVER_PORT}/health" 2>/dev/null; then
        echo "Server is healthy"
        break
    fi
    if [ "$i" -eq 30 ]; then
        echo "Error: Server not healthy after 30 attempts"
        exit 1
    fi
    sleep 10
done

export BENCHMARK MODEL SERVER_URL MAX_TOKENS TEMPERATURE CONCURRENCY OUTPUT_DIR HF_DATASET
exec bash -c "$(cat <<'INNER_EOF'
source ~/.bashrc
MODEL_SHORT=$(echo "$MODEL" | tr '/' '_')
OUTFILE="${OUTPUT_DIR}/${BENCHMARK}_${MODEL_SHORT}_gen.jsonl"
mkdir -p "$OUTPUT_DIR"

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
INNER_EOF
)"
WRAPPER_EOF
chmod +x "$GEN_WRAPPER"

GEN_JOB=$(sbatch --parsable \
    --partition="$PARTITION" \
    --dependency=afterok:$SERVE_JOB \
    --nodes=1 \
    --gres=gpu:0 \
    --cpus-per-task=8 \
    --mem=32G \
    --time=2-00:00:00 \
    --output=logs/smtlib-generate-%j.out \
    --error=logs/smtlib-generate-%j.err \
    --wrap="bash $GEN_WRAPPER $SERVE_JOB $BENCHMARK $MODEL $MAX_TOKENS $TEMPERATURE $CONCURRENCY $OUTPUT_DIR '$HF_DATASET' $SERVER_PORT")

echo "  Generate job submitted: $GEN_JOB (depends on $SERVE_JOB)"

# ── Step 3: Verify with Z3 (depends on generate) ───────────────────
echo ""
echo "Step 3: Submitting verification job (depends on generate)..."

VERIFY_JOB=$(sbatch --parsable \
    --partition="$PARTITION" \
    --dependency=afterok:$GEN_JOB \
    --export=ALL,INPUT_FILE="$OUTFILE",OUTPUT_FILE="$VERIFIED_FILE" \
    "$SCRIPT_DIR/verify_smtlib.slurm")

echo "  Verify job submitted: $VERIFY_JOB (depends on $GEN_JOB)"

# ── Summary ─────────────────────────────────────────────────────────
echo ""
echo "============================================"
echo "Pipeline submitted successfully!"
echo "  1. Serve:    $SERVE_JOB"
echo "  2. Generate: $GEN_JOB (depends on $SERVE_JOB)"
echo "  3. Verify:   $VERIFY_JOB (depends on $GEN_JOB)"
echo ""
echo "Monitor: squeue -u \$USER"
echo "Output:  $VERIFIED_FILE"
echo "============================================"

# Cancel the serve job when generation completes (it's no longer needed)
echo ""
echo "Note: You may want to cancel the serve job ($SERVE_JOB) after"
echo "generation completes to free GPU resources:"
echo "  scancel $SERVE_JOB"
