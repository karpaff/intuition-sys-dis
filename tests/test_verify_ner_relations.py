"""Tests for evidence isolation and verifier decision handling."""

import unittest

from character_extract import Block
from verify_ner_relations import cited_blocks, resolve_verdict


class VerifyRelationsTests(unittest.TestCase):
    def test_preserves_only_cited_slice(self):
        chapters = {2: [Block("abcdefghi", 2, 1, 30, 39)]}
        (block,) = cited_blocks(chapters, [[2, 1, 32, 35]])
        self.assertEqual(block.text, "cde")
        self.assertEqual(block.evidence(), [2, 1, 32, 35])
        with self.assertRaisesRegex(ValueError, "Invalid evidence span"):
            cited_blocks(chapters, [[2, 1, 32, 40]])
        with self.assertRaisesRegex(ValueError, "Invalid evidence paragraph"):
            cited_blocks(chapters, [[2, 0, 32, 35]])

    def test_reverses_only_when_the_alternative_supports_it(self):
        proposal = ("a", "lends_to", "b")
        reverse = {"bundle": [[1, 3, 30, 40]], "verdict": "reversed"}
        insufficient = {"bundle": [[1, 2, 10, 20]], "verdict": "insufficient"}
        expected = "reverse", ("b", "lends_to", "a"), [reverse["bundle"]]
        self.assertEqual(resolve_verdict(proposal, [insufficient, reverse]), expected)

    def test_excludes_conflicting_direction(self):
        proposal = ("a", "parent_of", "b")
        first = {"bundle": [[1, 2, 10, 20]], "verdict": "supported"}
        second = {"bundle": [[1, 3, 30, 40]], "verdict": "reversed"}
        self.assertEqual(resolve_verdict(proposal, [first, second]), ("conflict", None, []))

    def test_symmetry_never_changes_participants(self):
        reverse = {"bundle": [[1, 2, 10, 20]], "verdict": "reversed"}
        expected = "keep", ("a", "spouse_of", "b"), [reverse["bundle"]]
        self.assertEqual(resolve_verdict(("a", "spouse_of", "b"), [reverse]), expected)
