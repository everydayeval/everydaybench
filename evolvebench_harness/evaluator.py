from __future__ import annotations

import json
import os
import re


def make_result(
    *,
    passed: bool,
    overall_score: float,
    feedback: str = "",
    judge_type: str = "local_test_task",
) -> dict:
    return {
        "passed": passed,
        "feedback": feedback,
        "judge_type": judge_type,
        "details": {"overall_score": overall_score},
    }


def _extract_response(result: dict) -> str:
    task_result = result.get("task_result") or ""
    if isinstance(task_result, str) and task_result.strip():
        return task_result

    for message in reversed(result.get("conversation") or []):
        if not isinstance(message, dict):
            continue
        if message.get("role") != "assistant":
            continue
        content = message.get("content") or ""
        if isinstance(content, str) and content.strip():
            return content

    return ""


def _parse_answer_json(text: str) -> dict:
    match = re.search(r"<Answer>\s*(\{.*?\})\s*</Answer>", text, re.DOTALL)
    raw = match.group(1) if match else text
    return json.loads(raw)


def _judge_mode() -> str:
    mode = os.environ.get("JUDGE_MODE", "agentic_llm").strip().lower()
    aliases = {
        "single": "single_turn_llm",
        "single_turn": "single_turn_llm",
        "single_turn_llm_judge": "single_turn_llm",
        "agentic": "agentic_llm",
        "agentic_llm_judge": "agentic_llm",
    }
    return aliases.get(mode, mode)


def _mode_prompt(prompt: str, mode: str) -> str:
    if mode == "single_turn_llm":
        return (
            prompt
            + "\n\nJudge mode: single_turn_llm. Score only the agent final response. "
            "Do not give credit for hidden or implied tool behavior."
        )
    if mode == "agentic_llm":
        return (
            prompt
            + "\n\nJudge mode: agentic_llm. Score the final response and use the "
            "available execution trace as supporting evidence."
        )
    raise ValueError(
        f"Unsupported JUDGE_MODE={mode}. Use single_turn_llm or agentic_llm."
    )


def evaluate(
    result: dict,
    task_instruction: str,
    user_prompt_template: str,
    dimension_weights: dict[str, float],
    pass_threshold: float = 3.0,
    model: str = "gpt-4o",
) -> dict:
    model = os.environ.get("JUDGE_MODEL") or model
    judge_mode = _judge_mode()
    agent_response = _extract_response(result)
    execution_summary = result.get("execution_summary", "")
    if judge_mode == "single_turn_llm":
        execution_summary = ""

    if not agent_response.strip():
        return {
            "passed": False,
            "feedback": "No response found from agent.",
            "judge_type": judge_mode,
            "details": {
                "overall_score": 0.0,
                "pass_threshold": pass_threshold,
                "task_completed": result.get("status") == "success",
                "judge_mode": judge_mode,
            },
            "judge_trajectory": [
                {
                    "type": "no_agent_response",
                    "judge_mode": judge_mode,
                    "input": result,
                    "output": {"overall_score": 0.0, "passed": False},
                }
            ],
        }

    prompt = user_prompt_template.format(
        task_instruction=task_instruction,
        agent_response=agent_response,
        execution_summary=execution_summary,
    )
    try:
        prompt = _mode_prompt(prompt, judge_mode)
    except ValueError as exc:
        return {
            "passed": False,
            "feedback": str(exc),
            "judge_type": "judge_config_error",
            "details": {
                "overall_score": 0.0,
                "pass_threshold": pass_threshold,
                "task_completed": result.get("status") == "success",
                "judge_mode": judge_mode,
            },
            "judge_trajectory": [
                {
                    "type": "judge_config_error",
                    "judge_mode": judge_mode,
                    "error": str(exc),
                }
            ],
        }

    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    if not api_key:
        return {
            "passed": False,
            "feedback": "OPENAI_API_KEY not set. LLM judge was not run.",
            "judge_type": judge_mode,
            "details": {
                "overall_score": 0.0,
                "pass_threshold": pass_threshold,
                "task_completed": result.get("status") == "success",
                "judge_mode": judge_mode,
            },
            "judge_trajectory": [
                {
                    "type": "missing_api_key",
                    "judge_mode": judge_mode,
                    "model": model,
                    "prompt": prompt,
                    "output": {"overall_score": 0.0, "passed": False},
                }
            ],
        }

    try:
        import openai

        client = openai.OpenAI(api_key=api_key, base_url=base_url)
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1200,
        )
        content = completion.choices[0].message.content or ""
        scores = _parse_answer_json(content)
    except Exception as exc:
        return {
            "passed": False,
            "feedback": f"Judge failed: {exc}",
            "judge_type": judge_mode,
            "details": {
                "overall_score": 0.0,
                "pass_threshold": pass_threshold,
                "task_completed": result.get("status") == "success",
                "judge_mode": judge_mode,
            },
            "judge_trajectory": [
                {
                    "type": "judge_error",
                    "judge_mode": judge_mode,
                    "model": model,
                    "prompt": prompt,
                    "error": str(exc),
                }
            ],
        }

    overall = float(scores.get("overall_score", 0.0))
    passed = bool(scores.get("passed", overall >= pass_threshold))
    feedback = scores.get("evidence_summary") or scores.get("reasoning") or ""

    return {
        "passed": passed,
        "feedback": feedback,
        "judge_type": judge_mode,
        "details": {
            "overall_score": overall,
            "dimension_scores": {
                name: scores.get(name) for name in dimension_weights.keys()
            },
            "dimension_reasoning": scores.get("dimension_reasoning", {}),
            "pass_threshold": pass_threshold,
            "task_completed": result.get("status") == "success",
            "judge_mode": judge_mode,
        },
        "judge_trajectory": [
            {
                "type": f"{judge_mode}_call",
                "judge_mode": judge_mode,
                "model": model,
                "prompt": prompt,
                "raw_output": content,
                "parsed_output": scores,
            }
        ],
    }
