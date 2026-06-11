import os
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evolvebench_harness.evaluator import evaluate  # noqa: E402


PROMPT = """Task:
{task_instruction}

Agent Response:
{agent_response}

Agent Tool-Call Trace:
{execution_summary}

Respond ONLY with:
<Answer>{{"overall_score": 0, "passed": false}}</Answer>
"""


def _result():
    return {
        "status": "success",
        "task_result": "I found a backpack under budget.",
        "execution_summary": "opened browser and searched",
    }


class EvaluatorModeTests(unittest.TestCase):
    def setUp(self):
        self.old_api_key = os.environ.pop("OPENAI_API_KEY", None)
        self.old_judge_mode = os.environ.get("JUDGE_MODE")

    def tearDown(self):
        if self.old_api_key is not None:
            os.environ["OPENAI_API_KEY"] = self.old_api_key
        else:
            os.environ.pop("OPENAI_API_KEY", None)
        if self.old_judge_mode is not None:
            os.environ["JUDGE_MODE"] = self.old_judge_mode
        else:
            os.environ.pop("JUDGE_MODE", None)

    def test_single_turn_mode_uses_single_turn_judge_type(self):
        os.environ["JUDGE_MODE"] = "single_turn_llm"

        judged = evaluate(_result(), "Find a backpack.", PROMPT, {"answer": 1.0})

        self.assertEqual(judged["judge_type"], "single_turn_llm")
        self.assertEqual(judged["details"]["judge_mode"], "single_turn_llm")
        self.assertEqual(judged["judge_trajectory"][0]["judge_mode"], "single_turn_llm")
        self.assertEqual(judged["judge_trajectory"][0]["type"], "missing_api_key")
        self.assertNotIn("opened browser", judged["judge_trajectory"][0]["prompt"])

    def test_agentic_mode_uses_agentic_judge_type(self):
        os.environ["JUDGE_MODE"] = "agentic_llm"

        judged = evaluate(_result(), "Find a backpack.", PROMPT, {"answer": 1.0})

        self.assertEqual(judged["judge_type"], "agentic_llm")
        self.assertEqual(judged["details"]["judge_mode"], "agentic_llm")
        self.assertEqual(judged["judge_trajectory"][0]["judge_mode"], "agentic_llm")
        self.assertIn("opened browser", judged["judge_trajectory"][0]["prompt"])

    def test_invalid_judge_mode_returns_config_error(self):
        os.environ["JUDGE_MODE"] = "unknown_mode"

        judged = evaluate(_result(), "Find a backpack.", PROMPT, {"answer": 1.0})

        self.assertIs(judged["passed"], False)
        self.assertEqual(judged["judge_type"], "judge_config_error")
        self.assertIn("Unsupported JUDGE_MODE", judged["feedback"])


if __name__ == "__main__":
    unittest.main()
