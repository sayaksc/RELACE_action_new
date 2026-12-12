#!/usr/bin/env bash
set -euo pipefail
export RELACE_GAMMA=0.6
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_webshop.sh" "$@"
