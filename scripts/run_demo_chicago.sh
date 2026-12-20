#!/usr/bin/env bash
# Run the merged portal table + join-column selection on Demo-Chicago.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

exec "$PYTHON_BIN" scripts/run_portal_table_join.py \
  --join-table "Demo-Chicago" \
  --join-column "Community Area" \
  --target-column "No High School Diploma" \
  --task-type regression \
  --search-q "public health" \
  --domain data.cityofchicago.org \
  --max-tables 10 \
  --user-intent "Predict the ratio of people without high school diploma using Public Health data in Chicago" \
  --provider "${PROVIDER:-local}" \
  "$@"
