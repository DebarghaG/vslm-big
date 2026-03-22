#!/bin/bash
#SBATCH --job-name=sglang-serve
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=7-00:00:00

###############################################################################
# Model-agnostic SGLang serving script for OSC.
#
# Parameterized via environment variables (pass with sbatch --export=...):
#   MODEL_PATH    (required)  HuggingFace model ID or local path
#   TP_SIZE       (default 1) Tensor parallelism degree
#   NUM_NODES     (default 1) Number of nodes (pipeline parallelism = NUM_NODES)
#   SERVER_PORT   (default 39877) Port for the SGLang server
#   CONTEXT_LENGTH(default 32768) Maximum context length
#   ROUTER_ADDRESS(default "") If set, register with this SGLang router
#
# Examples:
#   # Single-node, single GPU (small model like Qwen3-4B):
#   sbatch --export=MODEL_PATH=Qwen/Qwen3-4B serve_model.slurm
#
#   # Single-node, 4-way tensor parallel (medium model like Qwen3-32B):
#   sbatch --gres=gpu:4 --export=MODEL_PATH=Qwen/Qwen3-32B,TP_SIZE=4 serve_model.slurm
#
#   # Multi-node (large model like DeepSeek-R1):
#   sbatch --nodes=4 --export=MODEL_PATH=deepseek-ai/DeepSeek-R1,TP_SIZE=4,NUM_NODES=4 serve_model.slurm
###############################################################################

set -exo pipefail

# ── Parameters ──────────────────────────────────────────────────────
MODEL_PATH="${MODEL_PATH:?MODEL_PATH must be set}"
TP_SIZE="${TP_SIZE:-1}"
NUM_NODES="${NUM_NODES:-${SLURM_NNODES:-1}}"
SERVER_PORT="${SERVER_PORT:-39877}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
ROUTER_ADDRESS="${ROUTER_ADDRESS:-}"
DIST_PORT="${DIST_PORT:-45000}"

# ── Environment ─────────────────────────────────────────────────────
source ~/.bashrc
# Activate your venv/conda environment here:
# source /path/to/your/venv/bin/activate

mkdir -p logs

echo "============================================"
echo "SGLang Model Server"
echo "  Model:          $MODEL_PATH"
echo "  TP size:        $TP_SIZE"
echo "  Nodes:          $NUM_NODES"
echo "  Port:           $SERVER_PORT"
echo "  Context length: $CONTEXT_LENGTH"
echo "  SLURM Job ID:   $SLURM_JOB_ID"
echo "============================================"

# ── Resolve first node IP ───────────────────────────────────────────
FIRST_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
FIRST_NODE_IP=$(srun --nodes=1 --ntasks=1 -w "$FIRST_NODE" hostname -I | awk '{print $1}')
echo "First node: $FIRST_NODE ($FIRST_NODE_IP)"

# ── Build server command ────────────────────────────────────────────
SERVER_CMD="python -m sglang.launch_server \
    --model-path '$MODEL_PATH' \
    --tp $TP_SIZE \
    --port $SERVER_PORT \
    --host 0.0.0.0 \
    --trust-remote-code \
    --context-length $CONTEXT_LENGTH"

if [ "$NUM_NODES" -gt 1 ]; then
    # Multi-node: add pipeline parallelism
    SERVER_CMD="$SERVER_CMD \
        --pp-size $NUM_NODES \
        --nnodes $NUM_NODES \
        --dist-init-addr $FIRST_NODE_IP:$DIST_PORT \
        --node-rank \$SLURM_PROCID"

    echo "Launching multi-node server ($NUM_NODES nodes, TP=$TP_SIZE, PP=$NUM_NODES)..."
    srun --nodes=$NUM_NODES --ntasks=$NUM_NODES --ntasks-per-node=1 \
        bash -c "$SERVER_CMD" &
else
    echo "Launching single-node server (TP=$TP_SIZE)..."
    eval "$SERVER_CMD" &
fi

# ── Wait for server to be ready ─────────────────────────────────────
TIMEOUT=3600  # 1 hour
START_TIME=$(date +%s)
echo "Waiting for SGLang server at http://$FIRST_NODE_IP:$SERVER_PORT ..."

while true; do
    if curl -s -o /dev/null -w "%{http_code}" "http://$FIRST_NODE_IP:$SERVER_PORT/health" 2>/dev/null | grep -q "200"; then
        echo "Server is ready at http://$FIRST_NODE_IP:$SERVER_PORT"
        break
    fi

    CURRENT_TIME=$(date +%s)
    ELAPSED=$((CURRENT_TIME - START_TIME))
    if [ $ELAPSED -gt $TIMEOUT ]; then
        echo "Error: Server failed to start within $TIMEOUT seconds"
        exit 1
    fi

    echo "  Still waiting... (${ELAPSED}s elapsed)"
    sleep 30
done

# ── Register with router (optional) ─────────────────────────────────
if [ -n "$ROUTER_ADDRESS" ]; then
    echo "Registering with router at $ROUTER_ADDRESS..."
    curl -X POST "http://$ROUTER_ADDRESS/add_worker?url=http://$FIRST_NODE_IP:$SERVER_PORT" || true
    sleep 5
fi

# ── Sanity check ────────────────────────────────────────────────────
echo "Available models:"
curl -s "http://$FIRST_NODE_IP:$SERVER_PORT/v1/models" | python3 -m json.tool 2>/dev/null || true

echo ""
echo "Server ready. Endpoint: http://$FIRST_NODE_IP:$SERVER_PORT/v1"
echo "To use: --base-url http://$FIRST_NODE_IP:$SERVER_PORT/v1"

# ── Keep alive with health checks ───────────────────────────────────
while true; do
    if ! curl -s -o /dev/null "http://$FIRST_NODE_IP:$SERVER_PORT/health"; then
        echo "Error: Server health check failed at $(date)"
        exit 1
    fi
    sleep 300
done
