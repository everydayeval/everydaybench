# EverydayBench

**Evaluating Satisfactory Completion of Live User-Facing Digital Work**

[Paper](https://arxiv.org/abs/2611.25146) · [Project website](https://everydaybench.stanford.edu)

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

## The tasks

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

Each task is curated by at least three curators, who derive success criteria
from the user's explicit requirements and from the implicit requirements the
user would reasonably expect.

| | |
|---|---:|
| Success criteria | 869 |
| Per task | 11.3 on average, from 5 to 22 |
| Checked by deterministic direct tests | 275 |
| Checked against the cited web pages | 302 |
| Assessed by the rubric judge | 292 |
| Outcome components, each with 1/3/5 rubric anchors | 329 |
| Per task | 4.3 on average, from 2 to 6 |

Every task has two steps. The agent first receives the user request, then the
same session is resumed with the schema of the structured result to submit.
Each step may take 3,000 seconds and judging 3,600 seconds. Every task
container has 2 CPUs, 4 GB of memory, and 10 GB of storage.

Calendar-dependent tasks use the judge's execution date. Their prompts use
relative language, their JSON schemas contain no frozen calendar minima or
enums, and their direct checks require the submitted effective date and derive
the applicable years from it. Running this same registry version later may
therefore target different calendar dates and years.

Each task's rubric, schema and checks are stored encoded, as in the repository,
and are decoded only inside the judging container. The canary is stored beside
them: this keeps them out of search indexes and training crawls and is not
access control. Please do not publish a decoded copy.

## Run

The judge calls GPT-5.4 through an OpenAI-compatible endpoint, OpenRouter by
default. Export a key for it, then start a run:

```bash
export EVERYDAYBENCH_JUDGE_API_KEY=...

harbor run -d everydayeval/everydaybench \
  --agent codex \
  --model <model> \
  --n-attempts 1 \
  --agent-setup-timeout-multiplier 3 \
  --resume-trajectory
```

`--resume-trajectory` is required: without it the second step starts a new
agent session that has not seen the first step's conversation. Use Harbor
0.24.0, the version the paper uses.

Judging runs in a container of its own. When the agent has finished, Harbor
stops its container, starts a fresh one from the task image, and copies in the
agent's `/output` folder and log.

## Scoring

Each outcome component is scored from 1 to 5 against its rubric anchors, using
the submitted outcome together with the direct-test and source-grounding
findings. An output that violates the required output format scores 0 on every
component. Component scores are combined by a weighted average and scaled to
`[0, 1]` to give the task reward.

**A task passes when its overall score is at least 85% and no rubric component
scores below 3.** The mean reward Harbor prints for a run is the average
overall score, not the pass rate. Each trial's `evaluation.json` records
whether the task passed.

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

EverydayBench is released under the MIT License.
