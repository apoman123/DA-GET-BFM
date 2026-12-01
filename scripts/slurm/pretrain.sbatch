#!/usr/bin/env bash
# Pretrain the large physics encoder from its existing JSON config.
#SBATCH --job-name=bfm-pretrain
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=pretrain/logs/%x-%j.out
#SBATCH --error=pretrain/logs/%x-%j.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit this job with sbatch from the repository root}"
cd "$PROJECT_ROOT"
test -f pyproject.toml || { echo 'Submit from the repository root.' >&2; exit 1; }
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
test -x "$PYTHON_BIN" || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
PRETRAIN_CONFIG="${PRETRAIN_CONFIG:-$PROJECT_ROOT/configs/pretraining/selected_large.json}"
export HF_HOME="${HF_HOME:-$DATA_ROOT/.hf-cache}"
export HF_HUB_DISABLE_TELEMETRY=1
# DataLoader workers supply batch parallelism; avoid competing BLAS thread pools.
export OMP_NUM_THREADS="${PRETRAIN_CPU_THREADS:-1}"
export MKL_NUM_THREADS="${PRETRAIN_CPU_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${PRETRAIN_CPU_THREADS:-1}"

test -f "$PRETRAIN_CONFIG" || {
    echo "Missing pretraining config: $PRETRAIN_CONFIG" >&2
    exit 1
}
mkdir -p "$HF_HOME"
# One torchrun launcher per node, one DDP worker per allocated GPU.
# Override only if intentionally using a subset of the allocated devices.
PRETRAIN_PROCESSES_PER_NODE="${PRETRAIN_PROCESSES_PER_NODE:-$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())')}"
if [[ ! "$PRETRAIN_PROCESSES_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo 'No allocated CUDA devices; check the Slurm GPU allocation.' >&2
    exit 1
fi
pretrain_hosts="$(scontrol show hostnames "${SLURM_JOB_NODELIST:?Missing Slurm node list}")"
export MASTER_ADDR="${MASTER_ADDR:-${pretrain_hosts%%$'\n'*}}"
export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 40000))}"
export PYTHON_BIN PRETRAIN_CONFIG PRETRAIN_PROCESSES_PER_NODE
srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
    bash -c 'exec "$PYTHON_BIN" -m torch.distributed.run \
        --nnodes="$SLURM_NNODES" --nproc-per-node="$PRETRAIN_PROCESSES_PER_NODE" \
        --node-rank="$SLURM_NODEID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        scripts/train_physics_da_get.py "$PRETRAIN_CONFIG"'
