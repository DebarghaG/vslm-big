#!/bin/bash
#SBATCH --job-name=smtlib-verify
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=1-00:00:00

###############################################################################
# Verify generated SMT-LIB programs using Z3.
#
# Parameterized via environment variables:
#   INPUT_FILE    (required) Path to generated JSONL
#   OUTPUT_FILE   (required) Path for verified JSONL output
#   TIMEOUT_MS    (default 30000) Z3 solver timeout in milliseconds
#   NUM_WORKERS   (default 16) Number of parallel verification workers
#
# Example:
#   sbatch --export=INPUT_FILE=outputs/folio_gen.jsonl,OUTPUT_FILE=outputs/folio_verified.jsonl \
#       verify_smtlib.slurm
###############################################################################

set -x -e

source ~/.bashrc
# Activate your venv/conda environment here:
# source /path/to/your/venv/bin/activate

INPUT_FILE="${INPUT_FILE:?INPUT_FILE must be set}"
OUTPUT_FILE="${OUTPUT_FILE:?OUTPUT_FILE must be set}"
TIMEOUT_MS="${TIMEOUT_MS:-30000}"
NUM_WORKERS="${NUM_WORKERS:-16}"

mkdir -p "$(dirname "$OUTPUT_FILE")" logs

echo "Verifying SMT-LIB programs with Z3"
echo "  Input:   $INPUT_FILE"
echo "  Output:  $OUTPUT_FILE"
echo "  Timeout: ${TIMEOUT_MS}ms"
echo "  Workers: $NUM_WORKERS"

python scripts/verify_smtlib.py \
    --input-file "$INPUT_FILE" \
    --output-file "$OUTPUT_FILE" \
    --timeout-ms "$TIMEOUT_MS" \
    --num-workers "$NUM_WORKERS"

echo "Verification complete: $OUTPUT_FILE"
