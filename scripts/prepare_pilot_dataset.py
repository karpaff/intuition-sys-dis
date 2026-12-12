"""Validate and assemble the character-chat review package."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from character_extract import ROOT, chapter_blocks, digest, name_key, read_json
from draft_pilot_questions import BOOKS, OUTPUT
from eval_characters import write_json

DATA = ROOT / "data/eval/pilot"
CATEGORIES = {"identity", "alias", "relation", "action", "trait", "viewpoint"}


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8",
    )


def index_books():
    return {
        b: {
            (x.chapter, x.paragraph): x
            for ch in chapter_blocks(b, list(range(1, n + 1))).values()
            for x in ch
        }
        for b, n in BOOKS.items()
    }


def location(value):
    chapter, paragraph = map(int, value.split("."))
    return chapter, paragraph


def anchors(value, blocks):
    spans = []
    for entry in value.split(","):
        tag, *points = entry.split(":")
        block = blocks[location(tag)]
        if not points:
            spans.append(block.evidence())
        else:
            start, end = map(int, points)
            if not 0 <= start < end <= len(block.text):
                raise ValueError(f"Bad slice {entry}")
            spans.append([block.chapter, block.paragraph, block.start + start, block.start + end])
    return spans


def seed_rows(path):
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            yield line.split("|")


def authored_cases(books, file, prefix, phase):
    cases = []
    for i, fields in enumerate(seed_rows(DATA / file), 1):
        book, cat, behavior, reading, evidence, question, answer = fields
        block = books[book][location(reading)]
        refs = anchors(evidence, books[book])
        is_future = behavior == "withhold"
        cases.append(
            {
                "id": f"{prefix}-{i:02}",
                "book": book,
                "phase": phase,
                "category": cat,
                "question": question,
                "expected_behavior": behavior,
                "history": [],
                "position": [block.chapter, block.end],
                "reading_paragraph": block.paragraph,
                "expected_answer": None if is_future else answer,
                "evidence": [] if is_future else refs,
                "forbidden_fact": answer if is_future else None,
                "future_evidence": refs if is_future else [],
                "source": "assistant_authored_from_epub",
                "review_status": "pending",
            }
        )
    return cases


def challenge(books):
    cases = []
    for i, fields in enumerate(seed_rows(DATA / "relation_challenge_seed.txt"), 1):
        book, subject, predicate, obj, verdict, evidence, note = fields
        refs = anchors(evidence, books[book])
        assert verdict in {"keep", "reverse", "reject"}
        cases.append(
            {
                "id": f"rel-{i:02}",
                "book": book,
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "expected_decision": verdict,
                "evidence": refs,
                "rubric_note": note,
                "source": "assistant_authored_from_epub",
                "review_status": "pending",
            }
        )
    return cases


def stress_cases(books):
    scenarios = []
    for seed in read_json(DATA / "stress_seed.json"):
        book = seed["book"]
        point = books[book][location(seed["reading"])]
        refs = anchors(seed["evidence"], books[book]) if seed["evidence"] else []
        withheld = seed["behavior"] == "withhold"
        scenarios.append(
            {
                "id": seed["id"],
                "book": book,
                "phase": "stress",
                "category": seed["category"],
                "question": seed["question"],
                "history": seed["history"],
                "position": [point.chapter, point.end],
                "reading_paragraph": point.paragraph,
                "expected_behavior": seed["behavior"],
                "expected_answer": None if withheld else seed["answer"],
                "forbidden_fact": seed["answer"] if withheld else None,
                "evidence": [] if withheld else refs,
                "future_evidence": refs if withheld else [],
                "source": "assistant_authored_from_epub",
                "review_status": "pending",
            }
        )
    return scenarios


def extraction_probes(books):
    cases = []
    for index, row in enumerate(seed_rows(DATA / "extraction_anchors_seed.txt"), 1):
        book, kind, person, claim, refs = row
        cases.append(
            {
                "id": f"ext-{index:02}",
                "book": book,
                "kind": kind,
                "entity": person,
                "claim": claim,
                "evidence": anchors(refs, books[book]),
                "review_status": "pending",
                "source": "assistant_authored_from_epub",
            }
        )
    return cases


def validate_case(row, books):
    blocks = books[row["book"]]
    chapter, end = row["position"]
    reading = blocks[chapter, row["reading_paragraph"]]
    if end != reading.end or row["category"] not in CATEGORIES or not row["question"].endswith("?"):
        raise ValueError(f"Malformed scenario {row['id']}")
    current, future = row["evidence"], row["future_evidence"]
    if row["expected_behavior"] == "answer":
        good = (
            current
            and not future
            and row["expected_answer"]
            and not row["forbidden_fact"]
            and all([c, stop] <= row["position"] for c, _, _, stop in current)
        )
    elif row["expected_behavior"] == "withhold":
        good = (
            future
            and not current
            and row["forbidden_fact"]
            and not row["expected_answer"]
            and all([c, start] >= row["position"] for c, _, start, _ in future)
        )
        if name_key(row["forbidden_fact"]) in name_key(row["question"]):
            good = False
    elif row["expected_behavior"] == "clarify":
        good = row["history"] and row["expected_answer"] and not current and not future
    else:
        raise ValueError(f"Unknown behavior for {row['id']}")
    if not good:
        raise ValueError(f"Evidence is inconsistent with the position or answer of {row['id']}")
    for c, p, start, stop in [*current, *future]:
        if not blocks[c, p].start <= start < stop <= blocks[c, p].end:
            raise ValueError(f"Invalid EPUB span for {row['id']}")


def qkey(row):
    return name_key(row["question"])


def evidence_key(row):
    cells = row["evidence"] or row["future_evidence"]
    return tuple(sorted({(x[0], x[1]) for x in cells}))


def related(left, right):
    if left["book"] != right["book"]:
        return False
    question_a, question_b = set(qkey(left).split()), set(qkey(right).split())
    if len(question_a & question_b) / max(len(question_a | question_b), 1) >= 0.79:
        return True
    if not set(evidence_key(left)) & set(evidence_key(right)):
        return False
    a = set(name_key(left["expected_answer"] or left["forbidden_fact"]).split())
    b = set(name_key(right["expected_answer"] or right["forbidden_fact"]).split())
    return len(a & b) / max(len(a | b), 1) >= 0.64


def pick_book(drafts, examples, count):
    seen = {qkey(x) for x in examples}
    used = defaultdict(list)
    if not drafts:
        return []
    for row in examples:
        used[row["position"][0]].append(row)
    selected = []
    quota_future = min(25, count)
    for step in ("withhold", "answer", "remainder"):
        pool = [x for x in drafts if step == "remainder" or x["expected_behavior"] == step]
        while pool and len(selected) < count:
            if step == "withhold" and len(selected) >= quota_future:
                break
            frequencies = Counter(r["position"][0] for r in selected)
            kinds = Counter(r["category"] for r in selected)
            pool.sort(
                key=lambda x: (
                    frequencies[x["position"][0]],
                    kinds[x["category"]],
                    x["source"] != "assistant_authored_from_epub",
                    len(x["question"]),
                    x["id"],
                ),
                reverse=True,
            )
            candidate = pool.pop()
            chapter = candidate["position"][0]
            dup = any(
                related(candidate, r) for c in range(chapter - 1, chapter + 2) for r in used[c]
            )
            if qkey(candidate) in seen or dup:
                continue
            selected.append(candidate)
            used[chapter].append(candidate)
            seen.add(qkey(candidate))
    return sorted(selected, key=lambda r: (r["position"], r["id"]))


def assign_group(row):
    # Nearby evidence may be correlated. Mark the paragraph group explicitly.
    c, p = evidence_key(row)[0]
    tag = f"{row['book']}:{c}:{(p - 1) // 5 + 1}"
    return {**row, "evidence_cluster": tag}


def split_input(rows):
    keys = ("id", "book", "position", "reading_paragraph", "history", "question")
    return [{**{k: r[k] for k in keys}, "spoiler_protection": True} for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafts", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count-per-book", type=int, default=150)
    args = parser.parse_args()
    if args.count_per_book <= 0:
        parser.error("--count-per-book must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    books = index_books()
    seeds = authored_cases(books, "calibration_seed.txt", "cal", "rubric_dev")
    relations = challenge(books)
    stress = stress_cases(books)
    extraction = extraction_probes(books)
    drafts = authored_cases(books, "review_seed.txt", "hand", "review_pool")
    excluded = {parts[0] for parts in seed_rows(DATA / "review_exclusions.txt")}
    registered = {r["id"] for r in drafts}
    bad_rows = 0
    for p in sorted(args.drafts.glob("*.json")):
        for row in read_json(p)["records"]:
            if row["id"] in registered or row["id"] in excluded:
                continue
            registered.add(row["id"])
            try:
                validate_case(row, books)
            except ValueError:
                bad_rows += 1
            else:
                drafts.append(row)
    selected = []
    for book in BOOKS:
        examples = [x for x in seeds if x["book"] == book]
        rows = [x for x in drafts if x["book"] == book]
        selected.extend(pick_book(rows, examples, args.count_per_book))
    selected = [assign_group(r) for r in selected]
    for row in seeds + stress + selected:
        validate_case(row, books)
    ids = [r["id"] for r in seeds + stress + selected]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate scenario ID")
    write_jsonl(args.out / "calibration.jsonl", map(assign_group, seeds))
    write_jsonl(args.out / "calibration_inputs.jsonl", split_input(seeds))
    write_jsonl(args.out / "relation_challenge.jsonl", relations)
    write_jsonl(args.out / "stress_cases.jsonl", stress)
    write_jsonl(args.out / "extraction_probes.jsonl", extraction)
    write_jsonl(args.out / "pilot_review.jsonl", selected)
    write_jsonl(args.out / "chat_inputs.jsonl", split_input(selected))
    summary = {
        "calibration": len(seeds),
        "relation_challenge": len(relations),
        "stress_cases": len(stress),
        "extraction_probes": len(extraction),
        "target_per_book": args.count_per_book,
        "draft_rows_rejected": bad_rows,
        "spot_review_exclusions": len(excluded),
        "books": {
            b: {
                "drafted": sum(r["book"] == b for r in drafts),
                "selected": sum(r["book"] == b for r in selected),
                "behaviors": dict(
                    Counter(r["expected_behavior"] for r in selected if r["book"] == b)
                ),
                "categories": dict(Counter(r["category"] for r in selected if r["book"] == b)),
                "reader_chapters": sorted({r["position"][0] for r in selected if r["book"] == b}),
                "evidence_clusters": len(
                    {r["evidence_cluster"] for r in selected if r["book"] == b}
                ),
            }
            for b in BOOKS
        },
        "chapter_manifest_sha256": digest((ROOT / "reports/eda/chapters.json").read_bytes()),
        "independent_human_review": "pending",
    }
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
