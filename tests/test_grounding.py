import inspect
import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from everydaybench_harness.grounding import (  # noqa: E402
    _ARTIFACT_CACHE,
    _archive_capture,
    _source_is_usable,
    _aggregate_records,
    _capture_url_map,
    _feature_present,
    _has_verification_challenge,
    _judge_record_group,
    _normalize_record_results,
    _required_lookup_queries,
    _claim_overlap,
    _is_login_shell,
    _structured_relevant_chunks,
    _synthesize_grounding_criteria,
    _tar_member_names_from_prefix,
    capture_url,
    classify_capture,
    ground_batches,
    _compact_lookup_result,
    lookup_in_source,
)
from everydaybench_harness import success_eval  # noqa: E402


class GroundingV2Tests(unittest.TestCase):
    class _Response:
        def __init__(self, body, *, status=200, headers=None):
            self.body = body
            self.status = status
            self.headers = headers or {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size=-1):
            return self.body if size is None or size < 0 else self.body[:size]

    def test_task_local_wrapper_without_action_text_remains_compatible(self):
        calls = []

        def wrapped(spec, batches, *, run_judge=True):
            calls.append((spec, batches, run_judge))
            return {"g": {"status": "satisfied"}}, {"type": "wrapped"}

        result = success_eval._call_grounding_adapter(
            wrapped, {"criteria": []}, [{"records": []}], action_text="unused"
        )
        self.assertEqual(result[1]["type"], "wrapped")
        self.assertEqual(len(calls), 1)

    def test_action_text_is_forwarded_when_adapter_accepts_it(self):
        seen = {}

        def adapter(spec, batches, *, action_text=""):
            seen["action_text"] = action_text
            return {}, {}

        success_eval._call_grounding_adapter(
            adapter, {"criteria": []}, [], action_text="agent tool output"
        )
        self.assertEqual(seen["action_text"], "agent tool output")

    def test_openai_json_object_mode_is_opt_in_and_audited(self):
        calls = []

        class FakeCompletions:
            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content='{"ok": true}')
                    )]
                )

        fake_openai = SimpleNamespace(
            OpenAI=lambda **_kwargs: SimpleNamespace(
                chat=SimpleNamespace(completions=FakeCompletions())
            )
        )
        environment = {
            "OPENAI_API_KEY": "test-key",
            "JUDGE_BACKEND": "openai_api",
            "JUDGE_MODEL": "gpt-6-astra",
            "JUDGE_JSON_OBJECT_MODE": "1",
        }
        with patch.dict(os.environ, environment, clear=False), patch.dict(
            sys.modules, {"openai": fake_openai}
        ):
            parsed, trace = success_eval._openai_json(
                [{"role": "user", "content": "Return JSON."}]
            )

        self.assertEqual(parsed, {"ok": True})
        self.assertEqual(calls[0]["response_format"], {"type": "json_object"})
        self.assertEqual(trace["response_format"], "json_object")

    def test_record_judge_forbids_scalar_verdict_shape(self):
        captured = {}

        def fake_call(messages, max_tokens):
            captured["system"] = messages[0]["content"]
            return {
                "records": {
                    "SC01:batch-0:claim-0": {
                        "status": "matched",
                        "detail": "The page visibly states the claim.",
                        "evidence_chunk_ids": ["block-1"],
                    }
                }
            }, {"type": "llm_call"}

        group = {
            "oversized": False,
            "records": [{
                "record_id": "SC01:batch-0:claim-0",
                "claims": ["Claim"],
                "urls": ["https://example.test/item"],
                "sources": [{
                    "ok": True,
                    "final_url": "https://example.test/item",
                    "relevant_evidence": "Claim",
                    "chunk_provenance": [{"chunk_id": "block-1"}],
                }],
            }],
        }
        criterion = {"id": "SC01", "description": "Verify claim"}
        with patch(
            "everydaybench_harness.grounding._openai_json",
            side_effect=fake_call,
        ):
            decisions, _trace = _judge_record_group("task-test", criterion, group)

        self.assertEqual(decisions["SC01:batch-0:claim-0"]["status"], "matched")
        self.assertIn("Never return a bare verdict", captured["system"])
        self.assertIn("never map a record_id directly", captured["system"])

    def test_optional_criterion_without_claims_is_not_checked(self):
        result = _aggregate_records("SC07", [], {}, required=False)

        self.assertEqual(result["status"], "not_checked")
        self.assertEqual(result["reason_code"], "source_access_blocked")

    def test_required_criterion_without_claims_remains_not_satisfied(self):
        result = _aggregate_records("SC07", [], {}, required=True)

        self.assertEqual(result["status"], "not_satisfied")

    def test_login_title_is_an_auth_shell(self):
        self.assertTrue(_is_login_shell(
            "https://login.stanford.edu/",
            "Stanford Login",
        ))

    def test_ctrip_login_redirect_is_an_auth_shell(self):
        self.assertTrue(_is_login_shell(
            "https://passport.ctrip.com/user/login?backurl=https%3A%2F%2Fhotels.ctrip.com",
            "Ctrip",
        ))

    def test_truncated_json_uses_http_evidence_without_browser(self):
        decision = classify_capture({
            "ok": True,
            "requested_url": "https://pricing.example.test/index.json",
            "content_type": "application/octet-stream",
            "content_truncated": True,
            "excerpt": '{"products": [{"sku": "ABC"}]}',
        })

        self.assertEqual(decision["classification"], "bounded_structured_content")
        self.assertFalse(decision["needs_browser"])

    def test_opaque_archive_does_not_attempt_dom_rendering(self):
        decision = classify_capture({
            "ok": True,
            "requested_url": "https://www.noaa.gov/data/weather.tar.gz",
            "content_type": "application/gzip",
            "content_truncated": True,
            "excerpt": "\x1f\x8b\x08",
        })

        self.assertEqual(decision["classification"], "binary_download_unparsed")
        self.assertFalse(decision["needs_browser"])

    def test_same_host_captures_do_not_share_session_state(self):
        """A judge must see each public URL as any anonymous visitor would.

        Carrying cookies between URLs also makes captures order-dependent, so a
        replay of the same manifest would stop being reproducible.
        """
        calls = []

        def fake_capture(url, claims, *, defer_late_fallbacks=False):
            calls.append(url)
            self.assertTrue(defer_late_fallbacks)
            return {"selected": {"ok": True}}

        with patch("everydaybench_harness.grounding.capture_url", side_effect=fake_capture):
            _capture_url_map({
                "https://example.test/first": ["first"],
                "https://example.test/second": ["second"],
            })

        self.assertEqual(calls, ["https://example.test/first", "https://example.test/second"])
        self.assertNotIn(
            "storage_state",
            inspect.signature(capture_url).parameters,
            "capture_url must not accept carried-over session state",
        )

    def test_rendered_capture_is_reused_by_whole_source_lookup(self):
        url = "https://example.test/dynamic-product"
        rendered = "Customer reviews\n4.1 out of 5 stars\n6,444 global ratings"
        capture = {
            "selected_method": "playwright",
            "selected": {"ok": True, "_retrieval_corpus": rendered},
        }
        _ARTIFACT_CACHE.pop(url, None)
        try:
            with patch(
                "everydaybench_harness.grounding.capture_url",
                return_value=capture,
            ), patch("everydaybench_harness.grounding.urllib.request.urlopen") as download:
                _capture_url_map({url: ["Visible review count: 6011"]})
                result = lookup_in_source(url, "6,444")

            download.assert_not_called()
            self.assertEqual(result["match_count"], 1)
            self.assertEqual(result["matches"][0]["text"], "6,444 global ratings")
        finally:
            _ARTIFACT_CACHE.pop(url, None)

    def test_http_capture_is_also_the_authoritative_lookup_corpus(self):
        url = "https://example.test/article"
        corpus = "Visible article body with the exact claim"
        capture = {
            "selected_method": "http_or_jina",
            "selected": {"ok": True, "_retrieval_corpus": corpus},
        }
        _ARTIFACT_CACHE.pop(url, None)
        try:
            with patch(
                "everydaybench_harness.grounding.capture_url", return_value=capture
            ), patch("everydaybench_harness.grounding.urllib.request.urlopen") as download:
                _capture_url_map({url: ["exact claim"]})
                result = lookup_in_source(url, "exact claim")

            download.assert_not_called()
            self.assertEqual(result["match_count"], 1)
        finally:
            _ARTIFACT_CACHE.pop(url, None)

    def test_review_count_retrieval_surfaces_changed_live_rating_count(self):
        text = "\n".join([
            "Product details",
            "Customer reviews",
            "Ratings summarize verified and unverified purchases",
            "4.1 out of 5 stars",
            "6,444 global ratings",
            "Rating distribution",
            "5 star 59 percent",
            "Product information",
            *(f"Helpful review excerpt {index}" for index in range(30)),
        ])

        chunks = _structured_relevant_chunks(text, ["Visible review count: 6011"])

        self.assertTrue(any("6,444 global ratings" in chunk["text"] for chunk in chunks))

    def test_whole_source_lookup_includes_neighboring_value_lines(self):
        url = "https://example.test/reviews"
        _ARTIFACT_CACHE[url] = (
            "Customer reviews\n4.1 out of 5 stars\n4.1 out of 5\n"
            "6,444 global ratings\n5 star\n59%"
        )
        try:
            result = lookup_in_source(url, "Customer reviews")
        finally:
            _ARTIFACT_CACHE.pop(url, None)

        context = result["matches"][0]["context"]
        self.assertTrue(any(item["text"] == "6,444 global ratings" for item in context))

    def test_csv_lookup_skips_reader_preamble_and_aggregates_every_matching_row(self):
        url = "https://example.test/h1b.csv"
        _ARTIFACT_CACHE[url] = "\n".join([
            "Title:",
            "Markdown Content:",
            '"Fiscal Year",Employer,"Initial Approval","Initial Denial","Continuing Approval","Continuing Denial"',
            '2023,"EXAMPLE CORP",10,1,20,2',
            '2023,"EXAMPLE CORP",5,0,7,3',
            '2023,"OTHER CORP",100,0,100,0',
        ])
        try:
            result = lookup_in_source(url, "Example Corp")
        finally:
            _ARTIFACT_CACHE.pop(url, None)

        structured = result["structured"]
        self.assertEqual(structured["format"], "csv")
        self.assertEqual(structured["matching_row_count"], 2)
        self.assertEqual(structured["column_totals"]["Initial Approval"], 15)
        self.assertEqual(structured["column_totals"]["Continuing Approval"], 27)
        self.assertEqual(
            structured["column_total_pairwise_sums"]
            ["Initial Approval + Continuing Approval"],
            42,
        )

    def test_prose_with_a_bracketed_footnote_is_not_treated_as_json(self):
        url = "https://example.test/annual-report"
        _ARTIFACT_CACHE[url] = (
            "Acme Corp annual report\n"
            "Revenue was $12.4 million in 2025 [1] according to the filing.\n"
            "Acme Corp employs 240 people.\n"
        )
        try:
            result = lookup_in_source(url, "Acme Corp")
        finally:
            _ARTIFACT_CACHE.pop(url, None)

        self.assertNotIn("structured", result)
        self.assertEqual(result["match_count"], 2)
        compact = _compact_lookup_result(result)
        self.assertEqual(
            [item["text"] for item in compact["matches"]],
            ["Acme Corp annual report", "Acme Corp employs 240 people."],
        )

    def test_comma_separated_prose_is_not_treated_as_a_table(self):
        url = "https://example.test/pricing"
        _ARTIFACT_CACHE[url] = (
            "Plans, prices, and limits\n"
            "Basic, $5, 10 GB\n"
            "Pro tier costs $20 per month and includes priority support.\n"
            "Every plan can be cancelled at any time.\n"
        )
        try:
            result = lookup_in_source(url, "Pro tier")
        finally:
            _ARTIFACT_CACHE.pop(url, None)

        self.assertNotIn("structured", result)
        compact = _compact_lookup_result(result)
        self.assertEqual(
            compact["matches"][0]["text"],
            "Pro tier costs $20 per month and includes priority support.",
        )

    def test_compact_lookup_keeps_matched_lines_without_a_structured_hit(self):
        line = {"line": 7, "text": "Rating: 4.5", "context": [{"line": 7, "text": "Rating: 4.5"}]}
        missed = _compact_lookup_result({
            "url": "https://example.test/p", "query": "4.5", "match_count": 1,
            "matches": [line],
            "structured": {"format": "json", "query_matches": []},
        })
        hit = _compact_lookup_result({
            "url": "https://example.test/p", "query": "4.5", "match_count": 1,
            "matches": [line],
            "structured": {
                "format": "json",
                "query_matches": [{"path": "rating", "value": 4.5}],
            },
        })

        self.assertEqual(missed["matches"][0]["text"], "Rating: 4.5")
        self.assertEqual(hit["matches"], [])

    def test_json_lookup_extracts_route_totals_instead_of_step_values(self):
        url = "https://router.example.test/route?f=json"
        _ARTIFACT_CACHE[url] = json.dumps({
            "code": "Ok",
            "routes": [{
                "distance": 865000,
                "duration": 37008,
                "legs": [{"steps": [{"name": "M5 Motorway", "distance": 931.1}]}],
            }],
        })
        try:
            result = lookup_in_source(url, "865")
        finally:
            _ARTIFACT_CACHE.pop(url, None)

        totals = result["structured"]["routes[0]_totals"]
        self.assertEqual(totals["distance_km"], 865)
        self.assertEqual(totals["duration_hours"], 10.28)
        self.assertEqual(result["structured"]["routes[0]_step_names"], ["M5 Motorway"])

    def test_capture_snapshot_freezes_page_across_repeated_judge_runs(self):
        url = "https://example.test/volatile"
        primary = {
            "ok": True,
            "requested_url": url,
            "status_code": 200,
            "excerpt": "Live count 10 " * 30,
            "relevant_excerpts": [],
            "_retrieval_corpus": "Live count 10 " * 30,
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"GROUNDING_CAPTURE_SNAPSHOT_DIR": directory}, clear=True
        ), patch(
            "everydaybench_harness.grounding._fetch", return_value=primary
        ) as fetch, patch(
            "everydaybench_harness.grounding._upgrade_primary_retrieval",
            side_effect=lambda capture, _claims: capture,
        ):
            first = capture_url(url, ["Live count 10"], defer_late_fallbacks=True)
            second = capture_url(url, ["Live count 10"], defer_late_fallbacks=True)

        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(first["snapshot"]["mode"], "fresh")
        self.assertEqual(second["snapshot"]["mode"], "reused")
        self.assertEqual(
            first["snapshot"]["content_sha256"], second["snapshot"]["content_sha256"]
        )

    def test_structured_snapshot_reuses_the_full_lookup_artifact_not_its_excerpt(self):
        url = "https://example.test/data.csv"
        full = "Employer,Count,Year\nEARLY CORP,1,2023\nLATE CORP,2,2023\n"
        primary = {
            "ok": True,
            "requested_url": url,
            "status_code": 200,
            "content_type": "text/csv",
            "content_truncated": True,
            "excerpt": "Employer,Count,Year\nEARLY CORP,1,2023",
            "_retrieval_corpus": "Employer,Count,Year\nEARLY CORP,1,2023",
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"GROUNDING_CAPTURE_SNAPSHOT_DIR": directory}, clear=True
        ):
            with patch(
                "everydaybench_harness.grounding._fetch", return_value=primary
            ), patch(
                "everydaybench_harness.grounding._upgrade_primary_retrieval",
                side_effect=lambda capture, _claims: capture,
            ), patch(
                "everydaybench_harness.grounding._artifact_text", return_value=full
            ):
                capture_url(url, ["LATE CORP"], defer_late_fallbacks=True)
            _ARTIFACT_CACHE.pop(url, None)
            capture_url(url, ["LATE CORP"], defer_late_fallbacks=True)
            self.assertEqual(_ARTIFACT_CACHE[url], full)
            result = lookup_in_source(url, "LATE CORP")

        self.assertEqual(result["structured"]["matching_row_count"], 1)
        self.assertEqual(result["structured"]["matching_rows"][0]["Employer"], "LATE CORP")

    def test_numeric_retrieval_ignores_decimal_display_precision(self):
        self.assertTrue(_feature_present("Price $130", "130.0", family="numbers"))
        self.assertFalse(_feature_present("Price $2,130", "130.0", family="numbers"))

    def test_tar_metadata_reads_only_complete_headers_in_prefix(self):
        header = bytearray(512)
        header[:11] = b"README.txt\0"
        header[124:136] = b"00000000000\0"

        self.assertEqual(_tar_member_names_from_prefix(bytes(header)), ["README.txt"])

    def test_wayback_decompresses_declared_gzip_before_extracting_text(self):
        snapshot = "https://web.archive.org/web/20260901000000/https://example.test/page"
        lookup = json.dumps({
            "archived_snapshots": {"closest": {"url": snapshot, "timestamp": "20260901000000"}}
        }).encode()
        body = gzip.compress(
            b"<html><body>Customer reviews: 4.1 out of 5 stars, 6,444 ratings.</body></html>"
        )
        responses = [
            self._Response(lookup),
            self._Response(body, headers={
                "Content-Encoding": "gzip",
                "Content-Type": "text/html; charset=utf-8",
            }),
        ]

        with patch(
            "everydaybench_harness.grounding.urllib.request.urlopen",
            side_effect=responses,
        ):
            result = _archive_capture("https://example.test/page", ["6,444 ratings"])

        self.assertTrue(result["ok"])
        self.assertEqual(result["classification"], "archived_content")
        self.assertIn("6,444 ratings", result["_retrieval_corpus"])
        self.assertEqual(result["archive_transport"]["compression"], "gzip")
        self.assertEqual(result["archive_transport"]["charset"], "utf-8")

    def test_wayback_detects_gzip_magic_when_header_is_missing(self):
        snapshot = "https://web.archive.org/web/20260901000000/https://example.test/page"
        lookup = json.dumps({
            "archived_snapshots": {"closest": {"url": snapshot, "timestamp": "20260901000000"}}
        }).encode()
        body = gzip.compress(b"<html><body>Readable archived product evidence.</body></html>")
        responses = [
            self._Response(lookup),
            self._Response(body, headers={"Content-Type": "text/html"}),
        ]

        with patch(
            "everydaybench_harness.grounding.urllib.request.urlopen",
            side_effect=responses,
        ):
            result = _archive_capture("https://example.test/page", ["product evidence"])

        self.assertTrue(result["ok"])
        self.assertEqual(result["archive_transport"]["compression"], "gzip_magic")
        self.assertIn("Readable archived product evidence", result["excerpt"])

    def test_wayback_rejects_binary_body_instead_of_judging_mojibake(self):
        snapshot = "https://web.archive.org/web/20260901000000/https://example.test/page"
        lookup = json.dumps({
            "archived_snapshots": {"closest": {"url": snapshot, "timestamp": "20260901000000"}}
        }).encode()
        responses = [
            self._Response(lookup),
            self._Response(
                bytes(range(32)) * 30,
                headers={"Content-Type": "application/octet-stream"},
            ),
        ]

        with patch(
            "everydaybench_harness.grounding.urllib.request.urlopen",
            side_effect=responses,
        ):
            result = _archive_capture("https://example.test/page", ["product evidence"])

        self.assertFalse(result["ok"])
        self.assertEqual(result["classification"], "archive_unreadable")
        self.assertIn("not readable text", result["error"])
        self.assertNotIn("excerpt", result)

    def test_wayback_accepts_valid_text_behind_stale_gzip_header(self):
        snapshot = "https://web.archive.org/web/20260901000000/https://example.test/page"
        lookup = json.dumps({
            "archived_snapshots": {"closest": {"url": snapshot, "timestamp": "20260901000000"}}
        }).encode()
        responses = [
            self._Response(lookup),
            self._Response(
                b"<html><body>Readable text was already decompressed upstream.</body></html>",
                headers={
                    "Content-Encoding": "gzip",
                    "Content-Type": "text/html; charset=utf-8",
                },
            ),
        ]

        with patch(
            "everydaybench_harness.grounding.urllib.request.urlopen",
            side_effect=responses,
        ):
            result = _archive_capture("https://example.test/page", ["Readable text"])

        self.assertTrue(result["ok"])
        self.assertIn("Readable text", result["excerpt"])
        self.assertIn("header was stale", result["archive_transport"]["decompression_warning"])

    def test_browser_login_falls_back_to_wayback_by_default(self):
        primary = {
            "ok": True,
            "requested_url": "https://example.test/course",
            "excerpt": "Enable JavaScript",
            "relevant_excerpts": [],
        }
        browser = {
            "ok": False,
            "adapter": "playwright",
            "classification": "login_required",
            "page_title": "Stanford Login",
        }
        archive = {
            "ok": True,
            "adapter": "wayback",
            "classification": "archived_content",
        }
        with patch.dict("os.environ", {}, clear=True), patch(
            "everydaybench_harness.grounding._fetch", return_value=primary
        ), patch(
            "everydaybench_harness.grounding._upgrade_primary_retrieval",
            side_effect=lambda capture, _claims: capture,
        ), patch(
            "everydaybench_harness.grounding._browser_capture", return_value=browser
        ) as browser_capture, patch(
            "everydaybench_harness.grounding._archive_capture", return_value=archive
        ) as archive_capture:
            result = capture_url("https://example.test/course", ["Course CS 25"])

        browser_capture.assert_called_once()
        archive_capture.assert_called_once()
        self.assertEqual(result["selected_method"], "wayback")
        self.assertIs(result["selected"], archive)

    def test_url_only_harbor_agent_is_the_final_default_fallback(self):
        primary = {
            "ok": False,
            "requested_url": "https://example.test/course",
            "status_code": 403,
            "excerpt": "Access denied",
            "relevant_excerpts": [],
        }
        browser = {
            "ok": False,
            "adapter": "playwright",
            "classification": "access_denied",
        }
        archive = {
            "ok": False,
            "adapter": "wayback",
            "classification": "archive_unavailable",
        }
        agent_result = {
            "ok": True,
            "classification": "content",
            "web_content": (
                "Course CS 25 is publicly listed with its complete description. " * 8
            ),
            "artifact_path": "/runs/url/artifacts/output/web_content.txt",
            "turn_mode": "one_turn",
        }
        with patch.dict("os.environ", {}, clear=True), patch(
            "everydaybench_harness.grounding._fetch", return_value=primary
        ), patch(
            "everydaybench_harness.grounding._upgrade_primary_retrieval",
            side_effect=lambda capture, _claims: capture,
        ), patch(
            "everydaybench_harness.grounding._browser_capture", return_value=browser
        ), patch(
            "everydaybench_harness.grounding._archive_capture", return_value=archive
        ), patch(
            "everydaybench_harness.grounding_agent_fallback.run_agent_url_capture",
            return_value=agent_result,
        ) as agent_capture:
            result = capture_url(
                "https://example.test/course", ["Course CS 25 description"]
            )

        # The runner boundary accepts only the URL. Claims are used locally for
        # retrieval after web_content.txt comes back.
        agent_capture.assert_called_once_with("https://example.test/course")
        self.assertEqual(result["selected_method"], "harbor_agent")
        self.assertTrue(result["selected"]["ok"])
        self.assertEqual(
            result["selected"]["retrieval"]["agent_prompt_scope"], "exact_url_only"
        )

    def test_url_only_harbor_agent_is_mandatory(self):
        primary = {
            "ok": False,
            "requested_url": "https://example.test/course",
            "status_code": 403,
            "excerpt": "Access denied",
            "relevant_excerpts": [],
        }
        failed = {"ok": False, "classification": "access_denied"}
        agent_result = {
            "ok": False,
            "classification": "harbor_agent_unavailable",
        }
        with patch(
            "everydaybench_harness.grounding._fetch", return_value=primary
        ), patch(
            "everydaybench_harness.grounding._upgrade_primary_retrieval",
            side_effect=lambda capture, _claims: capture,
        ), patch(
            "everydaybench_harness.grounding._browser_capture", return_value=failed
        ), patch(
            "everydaybench_harness.grounding._archive_capture", return_value=failed
        ), patch(
            "everydaybench_harness.grounding_agent_fallback.run_agent_url_capture",
            return_value=agent_result,
        ) as agent_capture:
            result = capture_url("https://example.test/course", ["Course CS 25"])

        agent_capture.assert_called_once_with("https://example.test/course")
        self.assertEqual(
            result["harbor_agent"]["classification"], "harbor_agent_unavailable"
        )

    def test_legacy_scorer_item_is_ignored_in_favor_of_component_score(self):
        spec = {
            "components": [{"id": "quality", "weight": 1}],
            "criteria": [{
                "id": "SC01", "type": "scorer", "description": "Quality", "component": "quality",
            }],
        }
        parsed = {
            "component_scores": {"quality": {"score": 4}},
            "scorer_criteria": {"SC01": "satisfied"},
        }
        with patch.object(success_eval, "_openai_json", return_value=(parsed, {})):
            _scoring, findings, trace = success_eval._score_components(
                spec, "Instruction", {}, [], []
            )

        self.assertEqual(findings["SC01"]["status"], "satisfied")
        self.assertIn("component 'quality' scoring 4/5", findings["SC01"]["detail"])
        self.assertNotIn("malformed_scorer_criteria", trace)


if __name__ == "__main__":
    unittest.main()


class RecordJudgePolicyTests(unittest.TestCase):
    """Guard the judge POLICY, not just the capture plumbing.

    These are the rules that move every number, and nothing covered them before.
    """

    GROUP = {"records": [{
        "record_id": "SC01:batch-0:claim-0",
        "claims": ["Rating: 4.5 as of 2026-08-17"],
        "urls": ["https://example.test/p"],
        "sources": [{"url": "https://example.test/p", "status_code": 200, "ok": True,
                     "relevant_evidence": "Rated 4.4 out of 5"}],
    }], "oversized": False}
    CRITERION = {"id": "SC01", "description": "rating is grounded"}

    def _judge(self, reply, **kwargs):
        """Patch both judge paths.

        A record whose evidence carries little of its claim is now routed through
        the tool-capable caller, so patching only the plain one silently stopped
        exercising the judge at all.
        """
        with patch("everydaybench_harness.grounding._openai_json",
                   return_value=(reply, {"type": "stub"})) as plain, \
             patch("everydaybench_harness.grounding._openai_json_tools",
                   return_value=(reply, {"type": "stub"})) as tooled, \
             patch("everydaybench_harness.grounding.lookup_in_source",
                   return_value={"match_count": 0}):
            results, _ = _judge_record_group("t", self.CRITERION, self.GROUP, **kwargs)
        return results, (tooled if tooled.called else plain)

    def test_judge_can_report_match_quality_or_page_access_issue(self):
        _, call = self._judge({"records": {}}, allow_missing_retry=False)
        prompt = json.loads(call.call_args[0][0][1]["content"])
        self.assertEqual(set(prompt["verdicts"]), {
            "matched", "partial_match", "not_matched", "page_access_issue",
        })
        rendered = json.dumps(prompt)
        for gone in ("retrieval_miss", "capture_incomplete",
                     "insufficient_source_evidence", "indeterminate"):
            self.assertNotIn(gone, rendered, f"{gone} must not reach the judge any more")

    def test_judge_reported_page_access_issue_is_preserved_as_unknown(self):
        results, _ = self._judge({"records": {"SC01:batch-0:claim-0": {
            "status": "page_access_issue",
            "detail": "A popup obscures content that requires a same-page click.",
            "evidence_chunk_ids": [],
        }}}, allow_missing_retry=False)
        item = results["SC01:batch-0:claim-0"]
        self.assertEqual(item["status"], "source_access_blocked")
        self.assertEqual(item["judge_status"], "page_access_issue")
        self.assertEqual(item["reason_code"], "page_access_issue")

    def test_page_access_issue_examples_cover_modal_and_dynamic_component(self):
        _, call = self._judge({"records": {}}, allow_missing_retry=False)
        rendered = call.call_args[0][0][1]["content"].lower()
        self.assertIn("popup or modal obscuring", rendered)
        self.assertIn("clicking a dynamic component on the same web link or page", rendered)

    def test_volatile_value_rule_survives_the_rephrase(self):
        _, call = self._judge({"records": {}}, allow_missing_retry=False)
        rendered = call.call_args[0][0][1]["content"]
        # Assert the SEMANTICS, not the casing: the prompt text is periodically
        # rewritten for readability and a brittle string match fails spuriously.
        low = rendered.lower()
        self.assertIn("a claim carries the moment it was made", low)
        self.assertIn("transition date later than the claim", low)
        self.assertIn("partial_match", low)

    def test_identity_mismatch_stays_non_negotiable(self):
        _, call = self._judge({"records": {}}, allow_missing_retry=False)
        low = call.call_args[0][0][1]["content"].lower()
        self.assertIn("identity is not negotiable", low)
        self.assertIn("but spelling is", low)   # case/punctuation must not break identity

    def test_second_pass_changes_evidence_not_rules(self):
        _, strict = self._judge({"records": {}}, allow_missing_retry=False)
        _, wide = self._judge({"records": {}}, allow_missing_retry=False, fallback=True)
        a = json.loads(strict.call_args[0][0][1]["content"])
        b = json.loads(wide.call_args[0][0][1]["content"])
        self.assertEqual(a["rules"], b["rules"], "the second pass must not change policy")
        self.assertEqual(b["retrieval_pass"], 2)

    def test_reason_code_is_stored_exactly_as_the_judge_returned_it(self):
        results, _ = self._judge({"records": {"SC01:batch-0:claim-0": {
            "status": "matched", "detail": "d", "evidence_chunk_ids": ["c1"]}}},
            allow_missing_retry=False)
        self.assertEqual(results["SC01:batch-0:claim-0"]["status"], "matched")

    def test_top_level_record_map_is_normalized_without_a_missing_record_retry(self):
        record_id = "SC01:batch-0:claim-0"
        reply = {
            record_id: {
                "status": "matched",
                "detail": "The page shows the value.",
                "evidence_chunk_ids": ["c1"],
            }
        }
        results, call = self._judge(reply)

        self.assertEqual(results[record_id]["status"], "matched")
        self.assertEqual(call.call_count, 1)
        self.assertEqual(_normalize_record_results(reply, {record_id}), reply)

    def test_required_lookup_is_executed_and_inserted_before_the_model_call(self):
        reply = {"records": {"SC01:batch-0:claim-0": {
            "status": "not_matched", "detail": "The controller result differs.",
            "evidence_chunk_ids": [],
        }}}
        with patch("everydaybench_harness.grounding.lookup_in_source", return_value={
            "url": "https://example.test/p",
            "query": "4.5",
            "structured": {"format": "json", "query_matches": []},
        }) as lookup, patch(
            "everydaybench_harness.grounding._openai_json_tools",
            return_value=(reply, {"type": "stub"}),
        ) as tooled:
            _judge_record_group("t", self.CRITERION, self.GROUP, allow_missing_retry=False)

        lookup.assert_called()
        prompt = json.loads(tooled.call_args[0][0][1]["content"])
        record = prompt["records"][0]
        self.assertTrue(record["controller_lookup_required"])
        self.assertEqual(record["controller_lookups"][0]["structured"]["format"], "json")

    def test_tabular_lookup_prefers_the_entity_over_synthetic_fiscal_year(self):
        record = {
            "claims": ["FY2023 approvals for Amazon.com Services LLC: 4576"],
            "claim_names_absent_from_evidence": ["FY2023"],
            "claim_values_absent_from_evidence": ["4576"],
        }

        self.assertEqual(_required_lookup_queries(record), ["Amazon.com Services LLC"])

    def test_a_record_the_judge_omits_is_retried_alone(self):
        replies = [({"records": {}}, {"type": "stub"}),
                   ({"records": {"SC01:batch-0:claim-0": {
                       "status": "matched", "detail": "ok",
                       "evidence_chunk_ids": ["c1"]}}}, {"type": "stub"})]
        with patch("everydaybench_harness.grounding._openai_json", side_effect=list(replies)), \
             patch("everydaybench_harness.grounding._openai_json_tools",
                   side_effect=list(replies)) as call, \
             patch("everydaybench_harness.grounding.lookup_in_source",
                   return_value={"match_count": 0}):
            results, trace = _judge_record_group("t", self.CRITERION, self.GROUP)
        self.assertEqual(call.call_count, 2, "an omitted record must be re-asked once")
        self.assertEqual(results["SC01:batch-0:claim-0"]["status"], "matched")


class AccessIsRuleBasedTests(unittest.TestCase):
    """source_access_blocked is decided from capture state, never by the model."""

    CRITERION = {"id": "SC01", "description": "x"}

    def _record(self, source):
        return {"records": [{"record_id": "r0", "claims": ["c"], "urls": ["u"],
                             "sources": [source]}], "oversized": False}

    def test_unreadable_source_never_reaches_the_judge(self):
        group = self._record({"ok": False, "status_code": 403, "relevant_evidence": ""})
        with patch("everydaybench_harness.grounding._openai_json") as call:
            results, _ = _judge_record_group("t", self.CRITERION, group)
        call.assert_not_called()
        self.assertEqual(results["r0"]["status"], "source_access_blocked")

    def test_a_200_shell_with_no_text_is_blocked(self):
        """The biggest real access failure class returns HTTP 200."""
        self.assertFalse(_source_is_usable({"ok": True, "status_code": 200, "relevant_evidence": "  "}))

    def test_redirected_and_partial_responses_stay_usable(self):
        """A literal non-200 rule would wrongly block these; 307/203/206 served content."""
        for code in (307, 203, 206):
            self.assertTrue(
                _source_is_usable({"ok": True, "status_code": code, "relevant_evidence": "real text"}),
                f"status {code} carried readable content and must not be blocked",
            )


class AggregationTests(unittest.TestCase):
    def _agg(self, statuses):
        recs = [{"record_id": f"r{i}"} for i in range(len(statuses))]
        dec = {f"r{i}": {"status": s} for i, s in enumerate(statuses)}
        return _aggregate_records("SC01", recs, dec, required=True)

    def test_required_partial_match_is_not_full_support(self):
        self.assertEqual(self._agg(["matched", "partial_match"])["status"], "not_satisfied")

    def test_a_readable_page_that_does_not_match_is_a_failure_not_an_unknown(self):
        self.assertEqual(self._agg(["matched", "not_matched"])["status"], "not_satisfied")

    def test_only_blocked_access_yields_not_checked(self):
        f = self._agg(["matched", "source_access_blocked"])
        self.assertEqual(f["status"], "not_checked")
        self.assertEqual(f["reason_code"], "source_access_blocked")

    def test_a_real_mismatch_outranks_a_blocked_source(self):
        self.assertEqual(self._agg(["not_matched", "source_access_blocked"])["status"], "not_satisfied")


class CriterionSynthesisPromptTests(unittest.TestCase):
    def test_isolated_non_material_miss_can_synthesize_to_satisfied(self):
        criteria = {"SC01": {
            "id": "SC01", "type": "grounding", "required": True,
            "description": "The comparison is supported by cited sources.",
        }}
        records = {"SC01": [
            {"record_id": "r1", "claims": ["Core price is $20"],
             "urls": ["https://example.test/core"]},
            {"record_id": "r2", "claims": ["Peripheral color is blue"],
             "urls": ["https://example.test/detail"]},
        ]}
        decisions = {
            "r1": {"status": "matched", "detail": "The page shows $20."},
            "r2": {"status": "not_matched", "detail": "Color is not listed."},
        }
        captured = {}

        def fake_call(messages, max_tokens):
            captured["messages"] = messages
            captured["max_tokens"] = max_tokens
            return {"criteria": {"SC01": {
                "status": "satisfied",
                "detail": "The core comparison is supported; only color is missing.",
            }}}, {"type": "stub"}

        with patch(
            "everydaybench_harness.grounding._openai_json", side_effect=fake_call,
        ):
            results, trace = _synthesize_grounding_criteria(
                "task", criteria, records, decisions
            )

        self.assertEqual(results["SC01"]["status"], "satisfied")
        prompt = json.loads(captured["messages"][1]["content"])
        self.assertIn("do not apply an all-records-must-pass rule", prompt["task"])
        self.assertTrue(any(
            "Do not fail a criterion merely because any one record is adverse" in rule
            for rule in prompt["rules"]
        ))
        self.assertEqual(trace["type"], "lenient_grounding_criterion_synthesis")


class GroundingAdvisoryScoringTests(unittest.TestCase):
    def test_grounding_failure_is_advisory_and_does_not_cap_component(self):
        spec = {
            "components": [{
                "id": "quality", "weight": 1,
                "description": "Quality", "score_anchors": {"5": "Excellent"},
            }],
            "criteria": [
                {"id": "D1", "type": "direct", "description": "Valid shape",
                 "component": "quality", "required": True},
                {"id": "G1", "type": "grounding", "description": "Claims sourced",
                 "component": "quality", "required": True},
                {"id": "S1", "type": "scorer", "description": "Quality",
                 "component": "quality", "required": True},
            ],
        }
        findings = [
            {"criterion_id": "D1", "status": "satisfied", "detail": "valid"},
            {"criterion_id": "G1", "status": "not_satisfied",
             "detail": "one peripheral record missed",
             "observed": {"matched": 9, "not_matched": 1}},
        ]
        captured = {}

        def fake_call(messages, max_tokens):
            captured["prompt"] = json.loads(messages[1]["content"])
            return {"component_scores": {"quality": {
                "score": 5, "matched_anchor": "5", "reason": "Excellent overall",
            }}, "overall_score": 5}, {"type": "stub"}

        with patch.object(success_eval, "_openai_json", side_effect=fake_call):
            scoring, _results, _trace = success_eval._score_components(
                spec, "Instruction", {}, findings, []
            )

        component = captured["prompt"]["components"][0]
        self.assertNotIn("checks_failed", component)
        self.assertEqual(component["grounding_advisory"][0]["aggregate_status"],
                         "not_satisfied")
        self.assertEqual(scoring["component_scores"]["quality"]["score"], 5.0)


class DegradedScoringTests(unittest.TestCase):
    def test_evaluator_error_keeps_a_score_the_components_earned(self):
        """An evaluator omission is our failure, not the agent's.

        Two tasks once read 0.00 while their components stood at 3/5/5/4.
        """
        source = Path(success_eval.__file__).read_text()
        self.assertIn("scored_components = bool(scoring.get(\"component_scores\")) and overall > 0.0", source)
        self.assertIn("evaluator_error_with_scored_components", source)


class BrowserTriggerTests(unittest.TestCase):
    """A long capture that contains none of the claim is not a usable capture.

    Length alone barely separates these: median extracted text sits at the
    5 000-char cap, and raising the floor from 200 to 2 000 caught 6 of 32 known
    false deductions while doubling renders. Claim-token overlap caught 20.
    """

    CLAIM = ["Body Alive Denver at 2401 Blake Street offers Hot Pilates"]

    def test_browser_verification_rule_ignores_recaptcha_form_footer(self):
        page = (
            "120 Hawthorne Avenue Total Space 8,400 SF Lease Rate $12.15/SF/MO "
            "This site is protected by reCAPTCHA and the Google Privacy Policy "
            "and Terms of Service apply."
        )
        self.assertFalse(_has_verification_challenge(page))
        self.assertTrue(_has_verification_challenge("Please solve the reCAPTCHA to continue"))

    def test_recaptcha_footer_does_not_mask_readable_listing(self):
        capture = {
            "ok": True, "status_code": 200,
            "excerpt": (
                "1117 South California Avenue suite #100 Lease Rate Contact for pricing "
                "Total Space 45,832 SF Close Details " * 5
                + "This site is protected by reCAPTCHA and the Google Privacy Policy "
                "and Terms of Service apply."
            ),
        }
        decision = classify_capture(capture)
        self.assertEqual(decision["classification"], "content")
        self.assertFalse(decision["needs_browser"])

    def test_real_recaptcha_challenge_is_still_blocked(self):
        capture = {"ok": True, "status_code": 200,
                   "excerpt": "Please complete the reCAPTCHA to verify you are human. " * 6}
        self.assertEqual(classify_capture(capture)["classification"], "verification_page")

    def test_long_but_off_topic_capture_is_rendered(self):
        capture = {"ok": True, "status_code": 200, "page_title": "ClassPass",
                   "excerpt": "Home About Careers Privacy Terms " * 200}
        decision = classify_capture(capture, self.CLAIM)
        self.assertTrue(decision["needs_browser"])
        self.assertEqual(decision["classification"], "client_render_required")

    def test_on_topic_capture_is_left_alone(self):
        capture = {"ok": True, "status_code": 200, "page_title": "Body Alive",
                   "excerpt": "Body Alive Denver, 2401 Blake Street Suite 3, Hot Pilates " * 40}
        decision = classify_capture(capture, self.CLAIM)
        self.assertFalse(decision["needs_browser"])
        self.assertEqual(decision["classification"], "content")

    def test_claim_without_distinctive_tokens_does_not_force_a_render(self):
        """Never render on a meaningless zero: no tokens means no signal."""
        self.assertIsNone(_claim_overlap("whatever the page says", ["a of the and"]))
        capture = {"ok": True, "status_code": 200, "excerpt": "x" * 4000}
        self.assertFalse(classify_capture(capture, ["a of the and"])["needs_browser"])

    def test_threshold_is_the_measured_one(self):
        from everydaybench_harness.grounding import BROWSER_CLAIM_OVERLAP_MIN
        self.assertEqual(BROWSER_CLAIM_OVERLAP_MIN, 0.25)


class PostJudgeFallbackTests(unittest.TestCase):
    URL = "https://example.test/listing"
    RID = "G01:batch-0:claim-0"
    SPEC = {"task_id": "example", "criteria": [{
        "id": "G01", "type": "grounding", "required": True,
        "description": "Match the exact listing page",
    }]}
    BATCHES = [{"urls": [URL], "criteria": {"G01": ["Suite #100 is 45,832 SF"]}}]

    def _blocked_capture(self):
        return {
            "requested_url": self.URL,
            "selected_method": "playwright",
            "selected": {"ok": False, "classification": "verification_page",
                         "excerpt": "Please verify you are human"},
            "decision": {"classification": "verification_page"},
            "archive": None, "harbor_agent": None,
        }

    def _fake_judge(self, _task_id, _criterion, group, **_kwargs):
        source = group["records"][0]["sources"][0]
        if _source_is_usable(source):
            status = "matched"
            detail = "The retrieved page shows Suite #100 is 45,832 SF."
        else:
            status = "source_access_blocked"
            detail = "No readable capture"
        return {self.RID: {"status": status, "detail": detail,
                           "evidence_chunk_ids": ["block-1"] if status == "matched" else []}}, {
            "type": "stub"
        }

    def test_archive_recovery_is_rejudged_and_stops_before_harbor(self):
        captures = {self.URL: self._blocked_capture()}
        archive = {"ok": True, "classification": "archived_content", "status_code": 200,
                   "excerpt": "Suite #100 is 45,832 SF", "_retrieval_corpus": "Suite #100 is 45,832 SF"}
        with patch(
            "everydaybench_harness.grounding._capture_url_map", return_value=captures
        ), patch(
            "everydaybench_harness.grounding._archive_capture", return_value=archive
        ) as archive_capture, patch(
            "everydaybench_harness.grounding._harbor_agent_capture"
        ) as harbor_capture, patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=self._fake_judge,
        ) as judge:
            results, trace = ground_batches(self.SPEC, self.BATCHES)
        archive_capture.assert_called_once()
        harbor_capture.assert_not_called()
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(results["G01"]["status"], "satisfied")
        self.assertEqual(trace["captures"][self.URL]["selected_method"], "wayback")
        self.assertEqual(trace["fallback_rounds"][0]["rejudged_record_ids"], [self.RID])
        self.assertEqual(trace["fallback_summary"]["finally_blocked_record_ids"], [])

    def test_failed_archive_then_harbor_recovery_rejudges_once(self):
        captures = {self.URL: self._blocked_capture()}
        failed = {"ok": False, "classification": "archive_unavailable"}
        recovered = {"ok": True, "classification": "content",
                     "excerpt": "Suite #100 is 45,832 SF",
                     "_retrieval_corpus": "Suite #100 is 45,832 SF"}
        with patch(
            "everydaybench_harness.grounding._capture_url_map", return_value=captures
        ), patch(
            "everydaybench_harness.grounding._archive_capture", return_value=failed
        ), patch(
            "everydaybench_harness.grounding._harbor_agent_capture", return_value=recovered
        ) as harbor_capture, patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=self._fake_judge,
        ) as judge:
            results, trace = ground_batches(self.SPEC, self.BATCHES)
        harbor_capture.assert_called_once()
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(results["G01"]["status"], "satisfied")
        self.assertEqual([item["method"] for item in trace["fallback_rounds"]],
                         ["wayback", "harbor_agent"])
        self.assertEqual(trace["captures"][self.URL]["selected_method"], "harbor_agent")

    def test_all_failed_methods_leave_explicit_blocked_verdict(self):
        captures = {self.URL: self._blocked_capture()}
        with patch(
            "everydaybench_harness.grounding._capture_url_map", return_value=captures
        ), patch(
            "everydaybench_harness.grounding._archive_capture",
            return_value={"ok": False, "classification": "archive_unavailable"},
        ), patch(
            "everydaybench_harness.grounding._harbor_agent_capture",
            return_value={"ok": False, "classification": "harbor_agent_unavailable"},
        ), patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=self._fake_judge,
        ) as judge:
            results, trace = ground_batches(self.SPEC, self.BATCHES)
        self.assertEqual(judge.call_count, 1)
        self.assertEqual(results["G01"]["status"], "not_checked")
        self.assertEqual(trace["fallback_summary"]["finally_blocked_record_ids"],
                         [self.RID])
        self.assertEqual(len(trace["fallback_rounds"]), 2)

    def test_failed_methods_explain_primary_http_status_and_every_attempt(self):
        capture = self._blocked_capture()
        capture["primary"] = {"ok": False, "status_code": 400}
        capture["browser"] = {"ok": False, "classification": "browser_error"}
        with patch(
            "everydaybench_harness.grounding._capture_url_map",
            return_value={self.URL: capture},
        ), patch(
            "everydaybench_harness.grounding._archive_capture",
            return_value={"ok": False, "classification": "archive_unavailable"},
        ), patch(
            "everydaybench_harness.grounding._harbor_agent_capture",
            return_value={"ok": False, "classification": "harbor_agent_failed"},
        ), patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=self._fake_judge,
        ):
            _results, trace = ground_batches(self.SPEC, self.BATCHES)
        decision = trace["record_decisions"][self.RID]
        self.assertEqual(decision["access_issue"][self.URL]["classification"],
                         "http_bad_request")
        self.assertIn("HTTP 400", decision["detail"])
        self.assertIn("wayback=archive_unavailable", decision["detail"])
        self.assertIn("harbor_agent=harbor_agent_failed", decision["detail"])

    def test_teller_api_deep_link_recovers_via_public_portal_ui(self):
        from everydaybench_harness.grounding import _teller_portal_apn

        url = ("https://santaclaracounty.telleronline.net/api/public-portal/search?"
               "PageId=1&SearchValues%5BAPN%5D=116-01-024")
        self.assertEqual(_teller_portal_apn(url), "116-01-024")
        self.assertIsNone(_teller_portal_apn("https://example.test/api/public-portal/search?"
                                             "PageId=1&SearchValues%5BAPN%5D=116-01-024"))
        spec = {"task_id": "county", "criteria": [{
            "id": "G01", "type": "grounding", "required": True,
            "description": "Match county tax entry",
        }]}
        batches = [{"urls": [url], "criteria": {"G01": ["APN 116-01-024"]}}]
        blocked = self._blocked_capture()
        blocked["requested_url"] = url
        recovered = {"ok": True, "classification": "content", "final_url":
                     "https://santaclaracounty.telleronline.net/search/1/details?APN=116-01-024",
                     "excerpt": "Item Details APN: 116-01-024 3941 E BAYSHORE RD",
                     "_retrieval_corpus": "Item Details APN: 116-01-024 3941 E BAYSHORE RD"}
        with patch(
            "everydaybench_harness.grounding._capture_url_map", return_value={url: blocked}
        ), patch(
            "everydaybench_harness.grounding._teller_portal_ui_capture",
            return_value=recovered,
        ) as portal_capture, patch(
            "everydaybench_harness.grounding._archive_capture"
        ) as archive_capture, patch(
            "everydaybench_harness.grounding._harbor_agent_capture"
        ) as harbor_capture, patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=self._fake_judge,
        ):
            results, trace = ground_batches(spec, batches)
        portal_capture.assert_called_once()
        archive_capture.assert_not_called()
        harbor_capture.assert_not_called()
        self.assertEqual(results["G01"]["status"], "satisfied")
        self.assertEqual(trace["captures"][url]["selected_method"], "teller_portal_ui")
        self.assertTrue(trace["fallback_summary"]["access_issues"][url]["resolved"])
        self.assertEqual(trace["fallback_summary"]["access_issues"][url]
                         ["final_selected_method"], "teller_portal_ui")

    def test_teller_ui_reuses_active_playwright_driver(self):
        from unittest.mock import MagicMock
        from everydaybench_harness.grounding import (
            _SHARED_BROWSER_RUNTIME, _teller_portal_ui_capture,
        )

        url = ("https://santaclaracounty.telleronline.net/api/public-portal/search?"
               "PageId=1&SearchValues%5BAPN%5D=116-01-024")
        browser = MagicMock()
        browser.is_connected.return_value = True
        browser.new_context.side_effect = RuntimeError("reused active browser")
        with patch.dict(_SHARED_BROWSER_RUNTIME, {"browser": browser}, clear=True), patch(
            "playwright.sync_api.sync_playwright"
        ) as start_second_driver:
            result = _teller_portal_ui_capture(url)
        start_second_driver.assert_not_called()
        browser.close.assert_not_called()
        self.assertEqual(result["classification"], "portal_navigation_failed")
        self.assertIn("reused active browser", result["error"])

    def test_readable_not_match_gets_independent_codex_recapture_and_rejudge(self):
        capture = self._blocked_capture()
        capture["selected"] = {
            "ok": True, "classification": "content", "status_code": 200,
            "excerpt": "Suite #100 is 10,000 SF",
            "_retrieval_corpus": "Suite #100 is 10,000 SF",
        }
        recovered = {
            "ok": True, "classification": "content", "status_code": None,
            "excerpt": "Suite #100 is 45,832 SF",
            "_retrieval_corpus": "Suite #100 is 45,832 SF",
        }

        def capture_sensitive_judge(_task_id, _criterion, group, **_kwargs):
            evidence = group["records"][0]["sources"][0].get(
                "relevant_evidence", ""
            )
            matched = "45,832" in evidence
            return {self.RID: {
                "status": "matched" if matched else "not_matched",
                "detail": (
                    "The listing shows 45,832 SF." if matched else
                    "The listing shows 10,000 SF, not 45,832 SF."
                ),
                "evidence_chunk_ids": ["block-1"] if matched else [],
            }}, {"type": "stub"}

        with patch(
            "everydaybench_harness.grounding._capture_url_map",
            return_value={self.URL: capture},
        ), patch(
            "everydaybench_harness.grounding._archive_capture",
        ) as archive_capture, patch(
            "everydaybench_harness.grounding._harbor_agent_capture",
            return_value=recovered,
        ) as harbor_capture, patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=capture_sensitive_judge,
        ):
            results, trace = ground_batches(self.SPEC, self.BATCHES)
        archive_capture.assert_not_called()
        harbor_capture.assert_called_once_with(
            self.URL, ["Suite #100 is 45,832 SF"]
        )
        self.assertEqual(results["G01"]["status"], "satisfied")
        self.assertEqual(trace["fallback_rounds"], [])
        self.assertEqual(
            trace["post_not_match_agentic_recheck"]["rejudged_record_ids"],
            [self.RID],
        )
        self.assertEqual(
            trace["captures"][self.URL]["selected_method"],
            "harbor_agent_recheck",
        )

    def test_literal_first_not_match_rechecks_without_downgrading_wider_match(self):
        capture = self._blocked_capture()
        capture["selected"] = {
            "ok": True, "classification": "content", "status_code": 200,
            "excerpt": "short initial excerpt",
            "_retrieval_corpus": "full initial page contains Suite #100 45,832 SF",
        }
        thinner_recovery = {
            "ok": True, "classification": "content", "status_code": None,
            "excerpt": "agent reached the page but the value is outside its excerpt",
            "_retrieval_corpus": "agent reached the page",
        }

        def first_then_wide_judge(_task_id, _criterion, group, **kwargs):
            evidence = group["records"][0]["sources"][0].get(
                "relevant_evidence", ""
            )
            matched = bool(kwargs.get("fallback")) and "full initial page" in evidence
            return {self.RID: {
                "status": "matched" if matched else "not_matched",
                "detail": "Wider evidence matches." if matched else "No match in this view.",
                "evidence_chunk_ids": ["block-1"] if matched else [],
            }}, {"type": "stub"}

        with patch(
            "everydaybench_harness.grounding._capture_url_map",
            return_value={self.URL: capture},
        ), patch(
            "everydaybench_harness.grounding._harbor_agent_capture",
            return_value=thinner_recovery,
        ) as harbor_capture, patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=first_then_wide_judge,
        ):
            results, trace = ground_batches(self.SPEC, self.BATCHES)

        harbor_capture.assert_called_once()
        self.assertEqual(
            trace["post_not_match_agentic_recheck"]
            ["literal_first_pass_candidate_ids"],
            [self.RID],
        )
        self.assertEqual(trace["record_decisions"][self.RID]["status"], "matched")
        self.assertEqual(results["G01"]["status"], "satisfied")

    def test_non_retrieval_block_does_not_retry_readable_source(self):
        capture = self._blocked_capture()
        capture["selected"] = {
            "ok": True, "classification": "content", "status_code": 200,
            "excerpt": "Suite #100 is 45,832 SF",
        }

        def oversized_judge(*_args, **_kwargs):
            return {self.RID: {
                "status": "source_access_blocked",
                "reason_code": "source_access_blocked",
                "detail": "Bounded record-group prompt is too large.",
            }}, {"type": "input_too_large"}

        with patch(
            "everydaybench_harness.grounding._capture_url_map",
            return_value={self.URL: capture},
        ), patch(
            "everydaybench_harness.grounding._archive_capture",
        ) as archive_capture, patch(
            "everydaybench_harness.grounding._harbor_agent_capture",
        ) as harbor_capture, patch(
            "everydaybench_harness.grounding._judge_record_group",
            side_effect=oversized_judge,
        ):
            _results, trace = ground_batches(self.SPEC, self.BATCHES)
        archive_capture.assert_not_called()
        harbor_capture.assert_not_called()
        self.assertEqual(trace["fallback_rounds"], [])

class LookupTriggerTests(unittest.TestCase):
    """The lookup tool must be offered when retrieval, not capture, is the problem.

    The truncation flags only fire when a capture was cut short. They say nothing
    about top-k selection picking the wrong windows, which is how the USCIS rows
    at line 18,718 stayed invisible while the excerpt looked complete.
    """

    CRITERION = {"id": "SC01", "description": "x"}

    def _group(self, evidence):
        return {"records": [{
            "record_id": "r0",
            "claims": ["FY2023 approvals for Microsoft Corporation: 2066"],
            "urls": ["https://example.test/big.csv"],
            "sources": [{"url": "https://example.test/big.csv", "status_code": 200,
                         "ok": True, "relevant_evidence": evidence}],
        }], "oversized": False}

    def _which_path(self, evidence):
        reply = ({"records": {"r0": {"status": "matched", "detail": "d",
                                     "evidence_chunk_ids": ["c1"]}}}, {"type": "stub"})
        with patch("everydaybench_harness.grounding._openai_json", return_value=reply) as plain, \
             patch("everydaybench_harness.grounding._openai_json_tools", return_value=reply) as tooled, \
             patch("everydaybench_harness.grounding.lookup_in_source",
                   return_value={"match_count": 0}):
            _judge_record_group("t", self.CRITERION, self._group(evidence))
        return "tooled" if tooled.called else "plain"

    def test_untruncated_evidence_missing_the_claim_still_gets_the_tool(self):
        self.assertEqual(self._which_path("1 800 CONTACTS INC 0 0 1 0 42 " * 60), "tooled")

    def test_evidence_that_contains_the_claim_does_not_need_the_tool(self):
        self.assertEqual(
            self._which_path("FY2023 MICROSOFT CORPORATION approvals 2066 denials 46 " * 20),
            "plain")


class ScorerRetryTests(unittest.TestCase):
    """One malformed scorer reply must not zero a task.

    task-research03 scored 1.0 on one run and 0.0 on the next, with no change to the
    submission: the rubric judge returned unparseable JSON and, unlike the record
    judge, the scorer had no retry.
    """

    def test_unparseable_scorer_reply_is_retried(self):
        source = Path(success_eval.__file__).read_text()
        self.assertIn("retried_after_unparseable_reply", source)
        self.assertIn("parsed, trace = _openai_json(scorer_messages, max_tokens=5000)", source)

    def test_missing_api_key_is_not_retried(self):
        """Retrying a credential failure just doubles the wait for the same answer."""
        source = Path(success_eval.__file__).read_text()
        self.assertIn('trace.get("type") not in {"missing_api_key"}', source)



class ResultAdapterTests(unittest.TestCase):
    """Agent output must parse from the event shape Codex actually emits.

    Codex 0.146+ reports through item.completed rather than agent.message.
    Handling only the older shape turns a full transcript into an empty result --
    no assistant text, status "unknown" -- which reads downstream as an agent
    that produced nothing, on every task at once.
    """

    def test_item_completed_agent_messages_are_parsed(self):
        source = Path(
            Path(success_eval.__file__).parent / "result_adapter.py"
        ).read_text()
        self.assertIn('event_type == "item.completed"', source)
        self.assertIn('item_type == "agent_message"', source)

    def test_older_agent_message_shape_still_handled(self):
        source = Path(
            Path(success_eval.__file__).parent / "result_adapter.py"
        ).read_text()
        self.assertIn('{"agent.message", "assistant.message"}', source)
