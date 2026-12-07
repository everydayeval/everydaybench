#!/bin/sh
set -eu

# A task published to the Harbor registry keeps its rubric, schema and checks
# encoded, as the repository does. Decode them here, inside the judging
# container, then run the task's own judging script.
tests="$(dirname "$0")"
"${PYTHON_BIN:-python}" -I "$tests/task_encoding.py" decode-folder "$tests"
exec sh "$tests/judging.sh"
