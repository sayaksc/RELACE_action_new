#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PROJECT_DIR=${PROJECT_DIR:-$(cd "$here/../.." && pwd)}
export ALFWORLD_DATA=${ALFWORLD_DATA:-$HOME/.cache/alfworld}
if [[ $ALFWORLD_DATA != /* ]]; then export ALFWORLD_DATA="$PWD/$ALFWORLD_DATA"; fi

# The default shell on the shared host uses Conda base. WebShop runs in dense_rl.
if [[ -z ${PYTHON_BIN:-} ]]; then
  if [[ -x "$PROJECT_DIR/.venv/alfworld/bin/python" ]]; then
    PYTHON_BIN="$PROJECT_DIR/.venv/alfworld/bin/python"
  elif [[ -x "$HOME/miniconda3/envs/dense_rl/bin/python" ]] &&
       ! python3 -c 'from importlib.util import find_spec; exit(find_spec("vllm") is None)'; then
    PYTHON_BIN="$HOME/miniconda3/envs/dense_rl/bin/python"
  fi
fi
export PYTHON_BIN=${PYTHON_BIN:-python3}

# Respect scheduler assignments. On the shared host, use two idle GPUs by default.
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
  IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${NUM_GPUS:-${#devices[@]}}
fi
export NUM_GPUS=${NUM_GPUS:-2}
if [[ ${DRY_RUN:-0} != 1 ]]; then
  "$PYTHON_BIN" "$PROJECT_DIR/scripts/setup_alfworld.py"
  if [[ ${1:-} == --setup-only ]]; then exit 0; fi

  if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    mapfile -t devices < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
      awk -F, '$2 ~ /^[ 0-9]+$/ && $2 < 512 {print $1}')
  fi
  if [[ ! $NUM_GPUS =~ ^[1-9][0-9]*$ ]] || (( NUM_GPUS > ${#devices[@]} )); then
    echo "Need $NUM_GPUS GPUs, found ${#devices[@]}. Set CUDA_VISIBLE_DEVICES and NUM_GPUS for your allocation." >&2
    exit 1
  fi
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${devices[*]:0:NUM_GPUS}")
  export CUDA_VISIBLE_DEVICES
  echo "Starting ALFWorld on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  export RAY_ADDRESS=${RAY_ADDRESS:-local}
  export RAY_TMPDIR=${RAY_TMPDIR:-$(mktemp -d /tmp/relace-alf-XXXXXXXX)}
  export RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=${RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES:-8589934592}
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
  export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
fi

if [[ ${1:-} == vllm ]]; then shift; fi
exec bash "$here/run.sh" alfworld "ray_init.num_cpus=${RAY_NUM_CPUS:-80}" "$@"
