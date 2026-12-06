"""Regression tests for relation IDs and position-filtered NER aliases."""

import unittest

from character_extract import Block, infer
from ner_relations import available_people, screened


class NerRelationsTests(unittest.TestCase):
    def setUp(self):
        self.catalogue = {
            "p1": {
                "first_mention": [1, 1, 0, 4],
                "forms": [
                    {"name": "Иван", "mentions": [[1, 1, 0, 4]]},
                    {"name": "Иван Петрович", "mentions": [[2, 1, 0, 13]]},
                ],
            },
            "p2": {
                "first_mention": [1, 2, 6, 10],
                "forms": [{"name": "Анна", "mentions": [[1, 2, 6, 10]]}],
            },
        }
        self.blocks = [Block("Иван", 1, 1, 0, 4), Block("Анна", 1, 2, 6, 10)]

    def test_budget_uses_requested_output_limit(self):
        class FakeChat:
            folder = "dev-folder"

            def request(self, body):
                return {
                    "model": "gpt://deepseek-v4.1-flash/latest",
                    "usage": {"prompt_tokens": 3500},
                    "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
                }, 0

        self.assertEqual(infer(FakeChat(), {"max_tokens": 1400})["result"], {})
        with self.assertRaisesRegex(ValueError, "tokenizer budget"):
            infer(FakeChat(), {"max_tokens": 3000})

    def test_hides_alias_from_later_chapter(self):
        roster = available_people(self.catalogue, self.blocks)
        self.assertEqual(roster, {"p1": ["Иван"], "p2": ["Анна"]})

    def test_rejects_early_evidence_and_self_reference_and_merges_spouse_directions(self):
        def proposal(subject, obj, refs):
            return {"subject": subject, "object": obj, "predicate": "spouse_of", "blocks": refs}

        rows = [
            proposal("p1", "p2", [1]),
            proposal("p1", "p1", [1, 2]),
            proposal("p2", "p1", [1, 2]),
            proposal("p1", "p2", [1, 2]),
        ]
        roster = available_people(self.catalogue, self.blocks)
        kept, rejected = screened(rows, self.blocks, roster, self.catalogue)
        self.assertEqual(
            [r["reason"] for r in rejected],
            [
                "evidence_precedes_participant",
                "unknown_or_same_participant",
            ],
        )
        self.assertEqual(kept[0], kept[1])
        self.assertEqual(kept[0][0], ("p1", "spouse_of", "p2"))
