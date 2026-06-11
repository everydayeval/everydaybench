# EvolveBench

EvolveBench is a Harbor-based benchmark for open-ended agent tasks.

## Setup

```bash
uv tool install harbor
uv sync

export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...
export JUDGE_MODEL=gpt-4.1-mini
export JUDGE_MODE=agentic_llm
export JUDGE_RUNS=1

uv run --no-editable python -m evolvebench.cli images build-local
```

Use this CLI form:

```bash
uv run --no-editable python -m evolvebench.cli ...
```

## Task Format

```text
tasks/<task-id>/
  instruction.md
  task.toml
  environment/
    Dockerfile
    data/
  tests/
    test.sh
    test_task.py
```

- `instruction.md`: agent instruction
- `task.toml`: metadata, timeouts, resources, verifier env
- `tests/test_task.py`: evaluator rubric

Tasks are open-ended. They do not require oracle solutions.

Use the shared harness image in `environment/Dockerfile`:

```dockerfile
FROM evolvebench2-harness:local
COPY data/ /app/data/
WORKDIR /app
```

## Curator

Curators create tasks, run checks, and submit a real agent run with saved traces.

Step 1. Initialize a task:

```bash
uv run --no-editable python -m evolvebench.cli tasks init tasks/<task-id>
```

Step 2. Fill in the task files:

```text
instruction.md
task.toml
tests/test_task.py
environment/data/ if needed
```

Step 3. Check the task:

```bash
uv run --no-editable python -m evolvebench.cli tasks check tasks/<task-id>
```

Step 4. Run the task:

```bash
uv run --no-editable python -m evolvebench.cli run curator \
  tasks/<task-id> \
  --env docker \
  --agent qwen-coder \
  --model gpt-4.1-mini \
  --force-build
```

Step 5. Inspect results and traces:

```bash
uv run --no-editable python -m evolvebench.cli results summary runs/curator/<task-id>/<run-id>
uv run --no-editable python -m evolvebench.cli visualize runs/curator/<task-id>/<run-id>
```

## Reviewer

Reviewers check task quality, run the task independently, and inspect the agent and judge traces.

Step 1. Run reviewer checks:

```bash
uv run --no-editable python -m evolvebench.cli tasks review tasks/<task-id>
```

Step 2. Run the task independently:

```bash
uv run --no-editable python -m evolvebench.cli run reviewer \
  tasks/<task-id> \
  --env docker \
  --agent qwen-coder \
  --model gpt-4.1-mini \
  --force-build
```

Step 3. Inspect results and traces:

```bash
uv run --no-editable python -m evolvebench.cli results summary runs/reviewer/<task-id>/<run-id>
uv run --no-editable python -m evolvebench.cli visualize runs/reviewer/<task-id>/<run-id>
```

## Experimenter

Run selected tasks:

```bash
uv run --no-editable python -m evolvebench.cli run experiment \
  tasks \
  --env docker \
  --agent qwen-coder \
  --model gpt-4.1-mini \
  --task-name task-01-im-looking-for-backpack-under \
  --task-name task-04-help-me-book-a-hotel \
  --concurrency 1 \
  --force-build
```

Run all tasks:

```bash
uv run --no-editable python -m evolvebench.cli run experiment \
  tasks \
  --env docker \
  --agent qwen-coder \
  --model gpt-4.1-mini \
  --concurrency 4 \
  --force-build
```

Inspect:

```bash
uv run --no-editable python -m evolvebench.cli results summary runs/experiment/all-tasks/<run-id>
uv run --no-editable python -m evolvebench.cli visualize runs/experiment/all-tasks/<run-id>
```

## Outputs

Each trial saves:

```text
agent/<agent-log>.txt
agent/agent_result.json
artifacts/agent_result.json
verifier/reward.json
verifier/judge_summary.json
verifier/judge_runs.json
verifier/judge_trajectory.json
verifier/feedback.txt
```

The visualizer writes:

```text
trace_viewer.html
trace_viewer_files/<trial>.html
```
