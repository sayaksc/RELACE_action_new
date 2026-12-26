#!/usr/bin/env bash
set -euo pipefail
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-200}
exec bash "$(dirname "${BASH_SOURCE[0]}")/run.sh" webshop "$@"
