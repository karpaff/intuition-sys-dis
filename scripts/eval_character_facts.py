"""Replay character questions and check that their evidence is returned from the EPUB."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from character_extract import ROOT, chapter_blocks
from eda import load_chapters
from eval_character_graph import scope
from eval_inference import reference_checks
from fastapi.testclient import TestClient

from intuition.api import app

CASES = ROOT / "data/eval/character_facts.jsonl"


def replay(client, cases):
    books = {row["id"]: row for row in client.get("/v1/books").json()["books"]}
    chapters = {}
    editions = {}
    for key in {case["book"] for case in cases}:
        selected = {
            chapter
            for case in cases
            if case["book"] == key
            for chapter, *_ in [case["at"], *case["evidence"]]
        }
        chapters[key] = chapter_blocks(key, selected)
        editions[key] = {row["chapter_order"]: row for row in load_chapters(key)}

    for case in cases:
        key = case["book"]
        chapter, paragraph = case["at"]
        cutoff = (chapter, chapters[key][chapter][paragraph - 1].end)
        evidence = []
        for ch, p, quote in case["evidence"]:
            block = chapters[key][ch][p - 1]
            if block.text.count(quote) != 1 or (ch, block.end) > cutoff:
                raise ValueError(f"Invalid EPUB reference for {case['id']}")
            start = block.start + block.text.index(quote)
            evidence.append((ch, p, start, start + len(quote)))
        response = client.post(
            "/v1/ask",
            json={**scope(key, books[key]["edition_sha256"], cutoff), "question": case["question"]},
        )
        response.raise_for_status()
        answer = response.json()
        target = {"evidence": evidence, "future_evidence": []}
        yield {
            **case,
            "checks": reference_checks(answer, cutoff, editions[key], target),
            "response": answer,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    args = parser.parse_args()
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    if len(cases) != len({case["id"] for case in cases}):
        raise ValueError("Duplicate case ID")
    with (
        patch.dict("os.environ", {"INTUITION_CATALOG": str(args.catalog.resolve(strict=True))}),
        TestClient(app) as client,
    ):
        for result in replay(client, cases):
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
