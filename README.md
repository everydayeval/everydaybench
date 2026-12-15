<h1 align="center">EverydayBench</h1>

<p align="center">
  <b>Evaluating Satisfactory Completion of Live User-Facing Digital Work</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.25146"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.25146-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://arxiv.org/pdf/2611.25146"><img alt="Paper PDF" src="https://img.shields.io/badge/Paper-PDF-d93025?logo=readme&logoColor=white"></a>
  <a href="https://everydaybench.stanford.edu"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-1f6feb?logo=googlechrome&logoColor=white"></a>
</p>

<p align="center">
  Fangrui Huang*, Bingyang Wang*, Chuhan Li, Yijiang Li, Arpandeep Khatua,
  Austin Shen, Riki R Z Choi, Cuiyuanxiu Chen, Jin Huang, Zachary Robertson,
  Kate Lin, Akshay Paruchuri, Sheng Wang, Sijun Tan, Xin Liu, Zhengmin Ni,
  Sanmi Koyejo, Ehsan Adeli
  <br>
  <sub>* Equal contribution</sub>
</p>

<p align="center">
  <img src="docs/assets/overview.png" width="100%"
       alt="Overview of the EverydayBench framework: a user request with explicit and implicit success criteria, different agent-submitted outcomes, and evidence-backed evaluation by direct tests, claim grounding and a rubric judge.">
</p>

<p align="center">
  <em>Overview of the EverydayBench framework. A user request is paired with
  fixed success criteria; agents may submit different outcomes, which are
  evaluated through deterministic direct tests, source-grounded checks, and
  rubric-based component scoring.</em>
</p>

Everyday digital tasks, from selecting products and planning trips to
conducting research and creating artifacts, require AI agents to deliver useful
outcomes rather than merely retrieve web information. EverydayBench is a
benchmark of **77 human-authored tasks spanning eight domains of everyday life
and work**. Each task specifies success criteria before execution without
prescribing an answer or workflow, so agents select their own sources,
workflows, and outcomes. Submissions are evaluated under those fixed criteria
by combining:

1. deterministic checks of explicit constraints;
2. verification of claims against the agent-cited webpages, retrieved at
   evaluation time; and
3. rubric-based assessment of final deliverable quality.

## Benchmark

Tasks are framed as complete user-facing goals across eight application
domains:

| Domain | Tasks |
|---|---:|
| Consumer products and shopping | 12 |
| Travel and local services | 10 |
| Food, culture and entertainment | 9 |
| Research | 9 |
| Education and careers | 9 |
| Business | 9 |
| Health and public affairs | 10 |
| Software and data work | 9 |

Each task is also classified by its primary goal: lookup and extraction (16),
comparison and selection (25), planning (12), analysis and audit (11), and
deliverables and tools (13).

Each task is curated by at least three curators, who reach consensus at every
step. They derive success criteria from the user's explicit requirements and
from the implicit requirements the user would reasonably expect, assign each
criterion to a verification route, group the criteria into outcome components,
and write the 1/3/5 rubric anchors and weights for each component.

The 77 requests carry 869 success criteria, 11.3 per request on average and
from 5 to 22. Of these, 275 are checked by deterministic direct tests, 302
against the web pages the agent cites, and 292 are assessed by the rubric
judge. The criteria are grouped into 329 outcome components, 4.3 per request
on average and from 2 to 6.

## Evaluation

Every success criterion is evaluated through one of three routes:

| Route | What it judges |
|---|---|
| Deterministic direct tests | Properties of the submission itself, such as arithmetic, cross-field consistency, and artifact structure. |
| Source-grounded checks | Whether submitted factual claims are supported by the exact web pages the agent cites. An inaccessible page yields an unverified finding rather than a factual rejection. |
| Rubric-based component scoring | Qualitative judgment and combined evidence, scored per outcome component. |

Each outcome component is scored from 1 to 5 against rubric anchors written for
scores of 1, 3, and 5. The component-scoring judge applies the rubric to the
submitted outcome and deliverable together with the direct-test and
source-grounding findings. An output that violates the required output format
scores 0 on every component. Component scores are combined by a weighted
average and scaled to `[0, 1]` to give the task reward.

**A task passes when its overall score is at least 85% and no rubric component
scores below 3.** Direct-test and grounding findings inform the rubric judge
rather than act as separate vetoes.

The judging backbone is GPT-5.4 at temperature zero, with one evaluator pass
per run.

## Install

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), and a running
Docker daemon. From the repository root:

```bash
uv sync
```

This installs Harbor 0.24.0, the version the paper uses, together with the
packages the repository's tests need. To check the install:

```bash
uv run harbor --version   # prints 0.24.0
uv run pytest
```

Harbor builds each task environment from its own `environment/Dockerfile` and
runs it with public network access.

## Task files are encoded

To keep task requests, rubrics and tests out of search indexes and training
crawls, every task file outside `environment/` is stored encoded, in the same
format as [CocoaBench](https://github.com/cocoabench/cocoa-agent): the bytes
are XORed with a repeated SHA-256 digest of a per-task canary and
Base64-encoded into `.enc` files.

```text
tasks/<task>/
  canary.txt
  task.toml.enc
  environment/Dockerfile
  steps/research/instruction.md.enc
  steps/deliver/instruction.md.enc
  tests/task_spec.json.enc
  tests/...
```

The canary is stored beside the files, so this is obfuscation against casual
reading and indexing, not access control. The launcher decodes the tasks into
a temporary folder for each run and removes it afterwards. To read the tasks,
write a decoded copy:

```bash
uv run python task_tools/task_encoding.py decode /tmp/everydaybench-tasks
```

Please do not publish decoded task files.

## Judge credentials

The judge calls GPT-5.4 at temperature zero through an OpenAI-compatible Chat
Completions endpoint. It can use OpenRouter or OpenAI. OpenRouter is the
default:

```bash
export EVERYDAYBENCH_JUDGE_API_KEY=...   # OpenRouter key
export JUDGE_RUNS=1                      # optional
```

To use OpenAI directly, give an OpenAI key, OpenAI's endpoint, and OpenAI's
name for the model:

```bash
export EVERYDAYBENCH_JUDGE_API_KEY=...   # OpenAI key
export EVERYDAYBENCH_JUDGE_BASE_URL=https://api.openai.com/v1
export JUDGE_MODEL=gpt-5.4
```

The defaults are `EVERYDAYBENCH_JUDGE_BASE_URL=https://openrouter.ai/api/v1` and
`JUDGE_MODEL=openai/gpt-5.4`.

When a grounding check cannot read a cited page, it asks a Codex agent to open
that URL again. That agent needs a Codex login of its own: an OpenAI key in
`EVERYDAYBENCH_GROUNDING_CODEX_API_KEY`, or a Codex `auth.json` passed to the
launcher with `--grounding-codex-auth`. Without one the run still completes,
but scores can differ from a run that had it.

Agent credentials are separate from judge credentials and are supplied in the
normal way for the selected Harbor agent.

## Run from the Harbor registry

EverydayBench is published on the Harbor registry as
[`everydayeval/everydaybench`](https://hub.harborframework.com/datasets/everydayeval/everydaybench).
With Harbor 0.24.0 and a running Docker daemon, you can run it without cloning
this repository:

```bash
uv tool install harbor==0.24.0

export EVERYDAYBENCH_JUDGE_API_KEY=...
harbor run -d everydayeval/everydaybench \
  --agent codex \
  --model gpt-6.1-sol \
  --ak version=0.163.0 \
  --ak reasoning_effort=high \
  --n-attempts 1 \
  --agent-setup-timeout-multiplier 3 \
  --n-concurrent 4 \
  --resume-trajectory
```

`--resume-trajectory` is required: without it the second step starts a new
agent session that has not seen the first step's conversation. In the
registry copy, each task's rubric, schema and checks stay encoded and are
decoded only inside the judging container.

## Run the benchmark from this repository

```bash
export EVERYDAYBENCH_JUDGE_API_KEY=...
uv run python task_tools/run_one_harbor.py \
  --agent codex \
  --model gpt-6.1-sol \
  --version 0.163.0 \
  --reasoning-effort high \
  --concurrency 4
```

This runs all 77 tasks. To run some of them, name each with `--task`. A task
is named by its folder under `tasks/`, and a pattern
such as `'task-shop*'` selects every match:

```bash
uv run python task_tools/run_one_harbor.py --list-tasks

uv run python task_tools/run_one_harbor.py \
  --agent codex \
  --model gpt-6.1-sol \
  --version 0.163.0 \
  --task task-research02-go-to-the-uspto \
  --task task-software06-llm-api-pricing
```

The benchmark result is the pass rate over all 77 tasks.

Options:

- `--version` is the agent CLI version.
- `--task TASK` runs only that task; repeat it for several.
- `--list-tasks` prints every task with its domain and exits.
- `--concurrency N` controls concurrent Harbor tasks; each task has one agent
  attempt.
- `--jobs-dir PATH` selects the Harbor job directory.
- `--job-name NAME` overrides the default job name,
  `everydaybench-<agent>-<model>-<start time>`.
- Calendar-dependent tasks use natural relative wording. Their deterministic
  checks derive the effective date from the judge's execution date and require
  the submission to record it; a later rerun therefore targets the later date.
- `--grounding-codex-auth PATH` gives the page re-reading agent a Codex
  `auth.json`.
- `--materialize-only PATH` writes the Harbor-ready suite to `PATH` and exits
  without running Harbor.

Each task is a native Harbor two-step task: Harbor first provides the user
request, then resumes the same trajectory with the outcome schema used to
submit the final structured result. Each agent step may take 3,000 seconds and
judging 3,600 seconds. Every task container has 2 CPUs, 4 GB of memory, and
10 GB of storage.

Judging runs in a container of its own. When the agent has finished, Harbor
stops its container, starts a fresh one from the task image, and copies in the
agent's `/output` folder and log. The task's rubric and tests are never placed
in the container the agent works in, and nothing the agent changes there can
affect judging. The launcher sets this for every task when it prepares a run;
there is no other judging setup to choose.

To call Harbor yourself, write the Harbor-ready suite first. Do not pass
`tasks/` or a decoded copy of it to Harbor directly:
the stored task files are encoded and do not yet tell Harbor to judge in a
separate container.
The folder written below holds decoded tasks and is not removed automatically.

```bash
runtime_root="$(mktemp -d)"
uv run python task_tools/run_one_harbor.py \
  --materialize-only "$runtime_root/suite"

export EVERYDAYBENCH_JUDGE_API_KEY=...
uv run harbor run --yes \
  --path "$runtime_root/suite" \
  --env docker \
  --agent codex \
  --model gpt-6.1-sol \
  --ak version=0.163.0 \
  --ak reasoning_effort=high \
  --n-attempts 1 \
  --agent-setup-timeout-multiplier 3 \
  --n-concurrent 4 \
  --resume-trajectory
```

## Run outputs

A Harbor trial contains the two agent trajectories and the judge record:

```text
steps/research/agent/trajectory.json
steps/deliver/agent/trajectory.json
steps/deliver/artifacts/output/
steps/deliver/verifier/agent_result.json
steps/deliver/verifier/reward.json
steps/deliver/verifier/judge_runs.json
steps/deliver/verifier/feedback.txt
steps/deliver/verifier/grounding_snapshots/
```

`artifacts/output/` is the agent's `/output` folder as the judge received it,
and `agent_result.json` is the agent's final reply as the judge read it.
`reward.json` is Harbor's top-level reward: the weighted component score scaled
to `[0, 1]`. `judge_runs.json` is the judge record. Its `passed` field applies
the pass rule above, `details.pass_rule` records the thresholds and the lowest
component score, and `details.criteria` lists every direct-test, grounding, and
rubric finding. `grounding_snapshots/` holds the page captures the grounding
checks were judged against.

The launcher prints the pass rate and the mean score when the run ends. To
print them again for a Harbor job directory, with `--tasks` to list every task,
or to browse the traces:

```bash
uv run everydaybench results summary <run-dir> --tasks
uv run everydaybench visualize <run-dir>
```

A trial without a judge record counts as not passed.

## License

EverydayBench is released under the [MIT License](LICENSE). Software bundled
with a task, and software each task image installs, is listed with its own
license in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{huang2026everydaybench,
  title   = {EverydayBench: Evaluating Satisfactory Completion of Live User-Facing Digital Work},
  author  = {Huang, Fangrui and Wang, Bingyang and Li, Chuhan and Li, Yijiang and
             Khatua, Arpandeep and Shen, Austin and Choi, Riki R Z and
             Chen, Cuiyuanxiu and Huang, Jin and Robertson, Zachary and Lin, Kate and
             Paruchuri, Akshay and Wang, Sheng and Tan, Sijun and Liu, Xin and
             Ni, Zhengmin and Koyejo, Sanmi and Adeli, Ehsan},
  journal = {arXiv preprint arXiv:2611.25146},
  year    = {2026}
}
```

## Contact

Corresponding authors: Fangrui Huang (fangruih@stanford.edu) and Ehsan Adeli
(eadeli@stanford.edu).
