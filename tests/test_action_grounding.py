import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from everydaybench_harness.action_grounding import (  # noqa: E402
    UNIVERSAL_RETRIEVAL_INSTRUCTION,
    parse_action_hints,
)
from everydaybench_harness.grounding import (  # noqa: E402
    ground_batches,
)


URL = "https://www.commercialcafe.com/commercial-property/us/ca/palo-alto/1117-south-california-avenue/"


class ActionGroundingTests(unittest.TestCase):
    def test_universal_retrieval_instruction_is_safe_and_claim_blind(self):
        self.assertIn("meaningful publicly visible contents", UNIVERSAL_RETRIEVAL_INSTRUCTION)
        self.assertIn("cookie or consent overlay", UNIVERSAL_RETRIEVAL_INSTRUCTION)

    def test_accepts_only_exact_cited_url_and_safe_bounded_action(self):
        good = "url: " + json.dumps({"url": URL, "instruction": "Click See Details for suite #100"})
        other = "url: " + json.dumps({"url": "https://other.example/", "instruction": "Click details"})
        unsafe = "url: " + json.dumps({"url": URL, "instruction": "Submit the contact form"})
        accepted, rejected = parse_action_hints("\n".join([good, other, unsafe]), {URL})

        self.assertEqual(accepted, {URL: "Click See Details for suite #100"})
        self.assertEqual([item["reason"] for item in rejected], [
            "url_not_exact_citation", "unsafe_interaction",
        ])

    def test_rejects_malformed_lines_without_executing_them(self):
        accepted, rejected = parse_action_hints(
            "url: {url: https://example.com, instruction: click}\n"
            "url: " + json.dumps({"url": URL, "instruction": "Click details", "extra": 1}),
            {URL},
        )
        self.assertEqual(accepted, {})
        self.assertEqual([item["reason"] for item in rejected], [
            "invalid_json", "invalid_action_shape",
        ])

    def test_official_flow_records_validated_hints(self):
        spec = {"task_id": "example", "criteria": [{
            "id": "G01", "type": "grounding", "required": True,
            "description": "Exact URL claim match",
        }]}
        batches = [{"urls": [URL], "criteria": {"G01": ["Suite #100 is 45,832 SF"]}}]
        text = "url: " + json.dumps({"url": URL, "instruction": "Click See Details"})
        text += "\nurl: " + json.dumps({"url": "https://other.example/", "instruction": "Click"})
        passive = {
            "selected": {"ok": True, "excerpt": "Existing evidence"},
            "selected_method": "http_or_jina",
            "decision": {"classification": "content"},
        }
        with patch("everydaybench_harness.grounding.capture_url", return_value=passive):
            _, trace = ground_batches(spec, batches, run_judge=False, action_text=text)
        self.assertEqual(trace["action_grounding"]["accepted_hints"], {URL: "Click See Details"})
        self.assertEqual(trace["action_grounding"]["rejected_hints"][0]["reason"], "url_not_exact_citation")
        self.assertEqual(trace["captures"][URL]["selected_method"], "http_or_jina")


if __name__ == "__main__":
    unittest.main()
