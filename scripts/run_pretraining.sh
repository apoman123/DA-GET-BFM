#!/usr/bin/env bash
# Launch repaired PoC pretraining, optionally resuming a complete checkpoint.
set -euo pipefail
RESUME="${PRETRAIN_RESUME:-auto}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "--resume requires auto, off, or a checkpoint directory" >&2
                exit 2
            fi
            RESUME="$2"
            shift 2
            ;;
        --no-resume)
            RESUME="off"
            shift
            ;;
        -h|--help)
            echo "Usage: bash scripts/run_pretraining.sh [--resume auto|off|CHECKPOINT | --no-resume]"
            echo "Default: auto (or PRETRAIN_RESUME). Skips incomplete checkpoints."
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
# Match the Slurm launcher: parallel batches instead of competing BLAS pools.
export OMP_NUM_THREADS="${PRETRAIN_CPU_THREADS:-1}"
export MKL_NUM_THREADS="${PRETRAIN_CPU_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${PRETRAIN_CPU_THREADS:-1}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

TRAIN_CONFIG="${PRETRAIN_CONFIG:-configs/pretraining/local_poc_large_fd_balanced_v4_scratch.json}"
if [[ ! -f "$TRAIN_CONFIG" ]]; then
    echo "Missing training config: $TRAIN_CONFIG; select one with PRETRAIN_CONFIG." >&2
    exit 1
fi

exec uv run python scripts/train_physics_da_get.py "$TRAIN_CONFIG" --resume "$RESUME"
