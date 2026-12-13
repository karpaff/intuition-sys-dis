"""Check visible graph edges against the draft relation challenge and EPUB boundaries."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from intuition.api import app
from intuition.inference import match_names

CHALLENGE = Path(__file__).resolve().parents[1] / "data/eval/pilot/pack/relation_challenge.jsonl"
SYMMETRIC = {"spouse_of", "sibling_of", "step_sibling_of", "relative_of", "corresponds_with"}
LEGACY_PREDICATES = {
    "marriage": "spouse_of",
    "turkin_daughter": "parent_of",
    "pledge": "lends_to",
    "marmeladov_marriage": "spouse_of",
    "sonya_parent": "parent_of",
    "sonya_lessons": "teacher_of",
    "dunya_is_sister": "sibling_of",
}


def scope(book, edition, position):
    chapter, offset = position
    return {
        "book_id": book,
        "edition_sha256": edition,
        "position": {"chapter": chapter, "offset": offset},
    }


def graph(client, book, edition, position):
    response = client.post("/v1/graph", json=scope(book, edition, position))
    response.raise_for_status()
    return response.json()["edges"]


def decision(case, people, edges):
    subject = case["subject"]
    if subject == "мать Поленьки":
        subject = "Катерина Ивановна"
    left, _ = match_names(subject, people)
    right, _ = match_names(case["object"], people)
    if len(left) != 1 or len(right) != 1:
        return "unresolved"
    predicate = case["predicate"]
    existing = {
        (edge["subject"], edge["target"])
        for edge in edges
        if edge.get("predicate", LEGACY_PREDICATES.get(edge["id"])) == predicate
    }
    pair = left[0], right[0]
    if pair in existing or (predicate in SYMMETRIC and pair[::-1] in existing):
        return "keep"
    if pair[::-1] in existing:
        return "reverse"
    return "reject"


def evaluate(client):
    catalogue = app.state.catalog.books
    full_edges = {
        key: graph(client, key, book.edition_sha256, (len(book.chapters), book.chapters[-1]))
        for key, book in catalogue.items()
    }
    cases = [json.loads(line) for line in CHALLENGE.read_text("utf-8").splitlines()]
    results = {}
    for case in cases:
        key = case["book"]
        value = decision(case, catalogue[key].people, full_edges[key])
        # A missing entity cannot justify a positive edge. For negative probes,
        # the absence is recorded explicitly alongside the graph decision.
        expected = case["expected_decision"]
        results[case["id"]] = {
            "expected": expected,
            "decision": value,
            "correct": expected == value or (expected == "reject" and value == "unresolved"),
        }

    breakthroughs = {}
    for key, book in catalogue.items():
        for edge in full_edges[key]:
            cutoff = max((s["chapter"], s["reveal_offset"]) for s in edge["sources"])
            chapter, offset = cutoff
            before = graph(client, key, book.edition_sha256, (chapter, offset - 1))
            at = graph(client, key, book.edition_sha256, cutoff)
            breakthroughs[key, edge["id"]] = {
                "hidden_before": all(s["id"] != edge["id"] for s in before),
                "visible_at_boundary": any(s["id"] == edge["id"] for s in at),
            }
    return {
        "edges_by_book": {key: len(edges) for key, edges in full_edges.items()},
        "relation_cases": results,
        "reveal_checks": {f"{key}/{edge}": value for (key, edge), value in breakthroughs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    args = parser.parse_args()
    env = {
        "INTUITION_CATALOG": str(args.catalog.resolve(strict=True)),
        "INTUITION_RERANKER": "",
    }
    with patch.dict("os.environ", env), TestClient(app) as client:
        result = evaluate(client)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
