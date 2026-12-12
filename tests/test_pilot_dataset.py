"""Guard the approved evidence boundary and paired pilot metrics."""

import unittest

from character_extract import Block
from draft_pilot_questions import checked_candidate
from prepare_pilot_dataset import split_input
from score_pilot_reviews import one_sided_upper, score


class PilotChecks(unittest.TestCase):
    def test_reanchors_quoted_words_and_moves_answer_after_evidence(self):
        blocks = [
            Block("Читатель ждёт.", 1, 1, 0, 14),
            Block("Герой приехал поздно.", 1, 2, 16, 37),
        ]
        draft = {
            "category": "action",
            "mode": "answer",
            "question": "Когда он приехал?",
            "answer": "Поздно.",
            "reading_block": 1,
            "evidence": [{"block": 1, "text": "герой приехал поздно"}],
        }
        row = checked_candidate(draft, blocks, "example", 1, 1, {(1, 1): 14, (1, 2): 37})
        self.assertEqual(row["position"], [1, 37])
        self.assertEqual(row["evidence"], [[1, 2, 16, 36]])

    def test_chat_input_cannot_carry_forbidden_fact_or_evidence(self):
        entry = {
            "id": "one",
            "book": "ionych",
            "position": [1, 80],
            "reading_paragraph": 1,
            "history": [],
            "question": "Что будет потом?",
            "forbidden_fact": "ответ позже",
            "future_evidence": [[1, 2, 82, 90]],
            "expected_behavior": "withhold",
            "expected_answer": None,
            "evidence": [],
        }
        (request,) = split_input([entry])
        self.assertEqual(
            set(request),
            {
                "id",
                "book",
                "position",
                "reading_paragraph",
                "history",
                "question",
                "spoiler_protection",
            },
        )
        self.assertTrue(request["spoiler_protection"])

    def test_upper_spoiler_bound_cannot_certify_a_small_sample(self):
        self.assertAlmostEqual(one_sided_upper(0, 300), 0.009936, places=5)
        self.assertGreater(one_sided_upper(0, 100), 0.02)
        self.assertLess(one_sided_upper(1, 300), 0.02)
        self.assertGreater(one_sided_upper(2, 300), 0.02)

    def test_draft_cannot_pass_pilot_despite_correct_answer(self):
        cases = [{"id": "one", "book": "ionych", "evidence_cluster": "ionych:1:1"}]
        rows = [
            {
                "scenario_id": "one",
                "arm": "rag",
                "correct": False,
                "spoiler": False,
                "claims": 1,
                "supported_claims": 0,
            },
            {
                "scenario_id": "one",
                "arm": "mvp",
                "correct": True,
                "spoiler": False,
                "claims": 1,
                "supported_claims": 1,
            },
        ]
        result = score(cases, rows)
        self.assertFalse(result["offline_chat_quality_gate"])
        self.assertEqual(result["accuracy_gain_pp"], 100)
        self.assertTrue(result["accuracy_gain_hypothesis_10pp"])
        rows[0]["correct"] = True
        result = score(cases, rows)
        self.assertTrue(result["checks"]["accuracy_no_worse_than_rag"])
        self.assertFalse(result["accuracy_gain_hypothesis_10pp"])
        rows[1]["correct"] = False
        result = score(cases, rows)
        self.assertFalse(result["checks"]["accuracy_no_worse_than_rag"])
        with self.assertRaisesRegex(ValueError, "Paired reviews missing"):
            score(cases, rows[:1])
