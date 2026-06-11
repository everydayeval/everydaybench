#!/usr/bin/env bash
set -euo pipefail

python -m evolvebench_harness.result_adapter \
  --agent-logs /logs/agent \
  --output /logs/agent/agent_result.json

mkdir -p /logs/verifier /logs/artifacts
cp /logs/agent/agent_result.json /logs/verifier/agent_result.json
cp /logs/agent/agent_result.json /logs/artifacts/agent_result.json

python -m evolvebench_harness.run_judge \
  --tests-dir /tests \
  --agent-result /logs/agent/agent_result.json \
  --output-dir /logs/verifier \
  --n-runs "${JUDGE_RUNS:-1}"
