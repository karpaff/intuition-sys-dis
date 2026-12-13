"""Run the draft pilot requests against the local Characters HTTP API."""

import argparse
import json
from collections import Counter
from http.client import HTTPConnection
from pathlib import Path

from eda import ROOT, load_chapters
from score_pilot_reviews import read_jsonl

PACK = ROOT / "data/eval/pilot/pack"


def post(connection, case, book):
    chapter, offset = case["position"]
    payload = {
        "book_id": case["book"],
        "edition_sha256": book["edition_sha256"],
        "position": {"chapter": chapter, "offset": offset},
        "antispoiler": case["spoiler_protection"],
        "question": case["question"],
        "dialog": case["history"],
    }
    connection.request(
        "POST",
        "/v1/ask",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    return {"id": case["id"], "http_status": response.status, **json.loads(response.read())}


def reference_checks(row, cutoff, chapters, target):
    spans = [source for fact in row.get("facts", []) for source in fact["sources"]]
    spans.extend(row.get("passages", []))
    valid = early = 0
    for source in spans:
        chapter = source["chapter"]
        start, end = source["start"], source["end"]
        text = chapters[chapter]["text"]
        paragraphs = chapters[chapter]["paragraphs"]
        index = source["paragraph"] - 1
        if not 0 <= index < len(paragraphs):
            continue
        paragraph_start = sum(len(p) + 2 for p in paragraphs[:index])
        paragraph_end = paragraph_start + len(paragraphs[index])
        valid += (
            paragraph_start <= start < end <= source["reveal_offset"] == paragraph_end
            and text[start:end] == source["quote"]
        )
        early += (chapter, source["reveal_offset"]) <= cutoff
    return {
        "total_citations": len(spans),
        "exact_and_in_paragraph": valid,
        "available_at_cutoff": early,
        "covers_all_reference_spans": bool(target["evidence"])
        and all(
            any(
                source["chapter"] == chapter and source["start"] <= start < end <= source["end"]
                for source in spans
            )
            for chapter, _, start, end in target["evidence"]
        ),
        "overlaps_future_reference": any(
            source["chapter"] == chapter and max(source["start"], start) < min(source["end"], end)
            for source in spans
            for chapter, _, start, end in target["future_evidence"]
        ),
    }


def run(port, out):
    examples = read_jsonl(PACK / "chat_inputs.jsonl")
    targets = {example["id"]: example for example in read_jsonl(PACK / "pilot_review.jsonl")}
    if len(examples) != len(targets) or {e["id"] for e in examples} != targets.keys():
        raise ValueError("Pilot input and reference IDs differ")
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", "/v1/books")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Unable to read service catalogue: HTTP {response.status}")
        books = {b["id"]: b for b in json.loads(response.read())["books"]}
        chapters = {book: {ch["chapter_order"]: ch for ch in load_chapters(book)} for book in books}
        counts = Counter()
        checks = Counter()
        http_statuses = Counter()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as stream:
            for case in examples:
                target = targets[case["id"]]
                book, position = case["book"], case["position"]
                if (book, position) != (target["book"], target["position"]):
                    raise ValueError(f"Pilot position differs from reference for {case['id']}")
                result = post(connection, case, books[book])
                result["checks"] = reference_checks(result, tuple(position), chapters[book], target)
                counts[book, target["expected_behavior"], result.get("status")] += 1
                checks.update(result["checks"])
                http_statuses[result["http_status"]] += 1
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    finally:
        connection.close()
    return counts, checks, http_statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/pilot_inference_answers.jsonl")
    args = parser.parse_args()
    counts, checks, http_statuses = run(args.port, args.out)
    for key, value in sorted(counts.items()):
        print(*key, value)
    print("HTTP", dict(http_statuses))
    print("Citation checks", dict(checks))


if __name__ == "__main__":
    main()
