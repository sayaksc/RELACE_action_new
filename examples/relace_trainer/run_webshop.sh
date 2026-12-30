#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project=${PROJECT_DIR:-$(cd "$here/../.." && pwd)}
if [[ -z ${PYTHON_BIN:-} && -x "$project/.venv/webshop/bin/python" ]]; then
  export PYTHON_BIN="$project/.venv/webshop/bin/python"
fi
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-200}
exec bash "$here/run.sh" webshop "$@"
