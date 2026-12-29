import unittest

from character_extract import Block
from extract_inference_facts import extract_row, person_lookup


class ExtractionTests(unittest.TestCase):
    def test_relation_requires_both_people_in_the_exact_citation(self):
        text = "Анна — сестра Бориса."
        block = Block(text, 1, 1, 0, len(text))
        originals = {(1, 1): block}
        boris = text.index("Бориса")
        mentions = {(1, 1): [(0, 4, "anna", "Анна"), (boris, boris + 6, "boris", "Бориса")]}
        book = {
            "sources": {},
            "people": {"anna": [{"text": "Анна"}], "boris": [{"text": "Борис"}]},
        }
        resolve = person_lookup(book, {"p1": "anna", "p2": "boris"})
        row = {
            "subject": "Анна",
            "target": "p2",
            "kind": "relation",
            "topics": ["сестра"],
            "evidence": [{"block": 1, "quote": "сестра Бориса."}],
        }
        self.assertIsNone(extract_row(book, originals, [block], mentions, resolve, row))
        row["evidence"][0]["quote"] = "Анна — родственница Бориса."
        self.assertIsNone(extract_row(book, originals, [block], mentions, resolve, row))
        row["evidence"][0]["quote"] = text
        fact = extract_row(book, originals, [block], mentions, resolve, row)
        self.assertEqual(fact["text"], f"«{text}»")
        [[source]] = fact["evidence"]
        self.assertEqual(book["sources"][source]["reveal_offset"], len(text))
