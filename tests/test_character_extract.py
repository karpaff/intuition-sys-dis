"""Regression tests for evidence coordinates and grouped claim scoring."""

import unittest

from character_extract import Block, windows
from eval_characters import score


class EvidenceTests(unittest.TestCase):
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
