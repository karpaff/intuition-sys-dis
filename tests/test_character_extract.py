"""Regression tests for evidence coordinates and grouped claim scoring."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from character_extract import Block, extract, infer, windows
from eval_characters import score


class EvidenceTests(unittest.TestCase):
    def test_context_overflow_can_be_recorded_for_retry(self):
        client = Mock(folder="test")
        response = {
            "model": "test-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 10},
        }
        client.request.return_value = (response, 0)
        with self.assertRaisesRegex(ValueError, "tokenizer budget"):
            infer(client, {"max_tokens": 1400})
        result = infer(client, {"max_tokens": 1400}, discard_over_budget=True)
        self.assertEqual(result["finish"], "context_budget")
        self.assertEqual(result["tokens"], response["usage"])
        self.assertIsNone(result["result"])

    def test_truncated_window_retries_once_and_keeps_call_cost_and_coordinates(self):
        tokens = {"prompt_tokens": 8, "completion_tokens": 5}
        success = {
            "finish": "stop",
            "tokens": tokens,
            "model": "test",
            "seconds": 0,
            "retries": 0,
            "result": {
                "characters": [{"name": "Анна", "aliases": [], "blocks": [1]}],
                "claims": [],
            },
        }
        truncated = {**success, "finish": "length", "result": None}
        with TemporaryDirectory() as cache:
            window = [Block("АннаБорис", 1, 2, 10, 19)]
            responses = [truncated, success, truncated]
            with patch("character_extract.infer", side_effect=responses) as request:
                records, usage, calls = extract(
                    None, [("epub", window)], Path(cache), "test", retry_truncated=True
                )
            self.assertEqual(request.call_count, 3)
            self.assertEqual(usage["completion_tokens"], 15)
            self.assertEqual(usage["length"], 2)
            self.assertEqual(records[0]["evidence_options"], [[(1, 2, 10, 15)]])
            self.assertEqual([c["blocks"] for c in calls[1:]], [[[1, 2, 10, 15]], [[1, 2, 15, 19]]])
            self.assertTrue(all(c["retry_of"] == calls[0]["sha256_request"] for c in calls[1:]))

    def test_rendered_website_block_keeps_original_quote_span(self):
        block = Block("A long editorial lead. Quote: abc.", 2, 3, 120, 123)
        [[prepared]] = list(windows([block], 120, 0))
        self.assertEqual(prepared.evidence(), [2, 3, 120, 123])

    def test_split_epub_paragraph_keeps_offsets(self):
        block = Block("abcdefghij", 2, 3, 120, 130)
        prepared = [parts[0] for parts in windows([block], 4, 1)]
        self.assertEqual([b.text for b in prepared], ["abcd", "efgh", "ij"])
        self.assertEqual(
            [b.evidence() for b in prepared],
            [
                [2, 3, 120, 124],
                [2, 3, 124, 128],
                [2, 3, 128, 130],
            ],
        )

    def test_alternative_bundles_do_not_combine_evidence(self):
        gold = {
            "characters": {"a": ["Анна"], "b": ["Борис"]},
            "observed_aliases": [],
            "claims": [["a", "teacher_of", "b", [[[1, 3], [1, 4]]]]],
        }
        claim = {
            "kind": "claim",
            "subject": "Анна",
            "predicate": "teacher_of",
            "object": "Борис",
            "evidence_options": [[[1, 3, 5, 10]], [[1, 4, 20, 25]]],
        }
        metrics, _ = score([claim], gold)
        self.assertEqual(metrics["relation"]["tp"], 1)
        self.assertEqual(metrics["citation"]["supported"], 0)
        claim["evidence_options"].append([[1, 3, 5, 10], [1, 4, 20, 25]])
        metrics, _ = score([claim], gold)
        self.assertEqual(metrics["citation"]["supported"], 1)
