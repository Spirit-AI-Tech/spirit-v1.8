#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${NPROC_PER_NODE:-1}" -gt 1 ]]; then
    exec python -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" -m training.train "$@"
fi
exec python -m training.train "$@"
