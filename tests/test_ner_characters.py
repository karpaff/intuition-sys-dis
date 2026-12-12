"""Regression checks for NER grouping and preservation of mention coordinates."""

import unittest

from ner_characters import catalogue, flatten, prepare_candidates, valid_groups


class NerCatalogueTests(unittest.TestCase):
    def test_frequency_keeps_every_occurrence_of_the_observed_form(self):
        candidates = {
            "n1": {"name": "Алёна", "mentions": [[1, 2, 10, 15]]},
            "n2": {"name": "Алена", "mentions": [[1, 1, 0, 5]]},
            "n3": {"name": "Лизавета", "mentions": [[2, 1, 4, 12]]},
        }
        groups = prepare_candidates(candidates, min_mentions=2)
        self.assertEqual(groups, {"n1": {"n2"}})
        (person,) = catalogue("crime", candidates, groups)
        self.assertEqual(person["id"], "crime:1:0")
        self.assertEqual(person["first_mention"], [1, 1, 0, 5])
        self.assertEqual(person["forms"][0]["mentions"], [[1, 2, 10, 15]])
        self.assertEqual(person["forms"][1]["mentions"], [[1, 1, 0, 5]])

    def test_grouping_cannot_add_unseen_or_ambiguously_claimed_forms(self):
        groups = {"n1": {"n2"}, "n3": set(), "n4": set(), "n5": set()}
        response = [
            {"name_id": "n1", "alias_ids": ["n3", "n4", "unknown"]},
            {"name_id": "n5", "alias_ids": ["n4"]},
            {"name_id": "unknown", "alias_ids": []},
        ]
        links = valid_groups(response, groups)
        self.assertEqual(links, {"n1": {"n3"}, "n5": set()})
        self.assertEqual(flatten(groups, links), {"n1": {"n2", "n3"}, "n5": set()})
