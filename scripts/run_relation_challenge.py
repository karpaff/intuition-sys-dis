"""Run the frozen DeepSeek relation verifier on new citation-bound probes."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from character_extract import MODEL, ROOT, YandexChat, digest, infer, read_json
from eval_characters import write_json
from prepare_pilot_dataset import challenge, index_books
from verify_ner_relations import SCHEMA, SYSTEM

OUTPUT = ROOT / "data/raw/pilot_relation_challenge"
LABELS = {"supported": "keep", "reversed": "reverse", "insufficient": "reject"}


def request_case(client, row, books, cache):
    sections = []
    for chapter, paragraph, start, stop in row["evidence"]:
        block = books[row["book"]][chapter, paragraph]
        sections.append(
            f"[{chapter}.{paragraph}] {block.text[start - block.start : stop - block.start]}"
        )
    people = json.dumps({"A": [row["subject"]], "B": [row["object"]]}, ensure_ascii=False)
    excerpts = "\n\n".join(sections)
    body = {
        "temperature": 0,
        "max_tokens": 420,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Участники: {people}\nЗаявленная связь: A → {row['predicate']} → B"
                    f"\n\n{excerpts}"
                ),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "relation_verdict",
                "strict": True,
                "schema": SCHEMA,
            },
        },
    }
    key = digest(json.dumps([MODEL, row["evidence"], body], ensure_ascii=False).encode())
    path = cache / f"{key}.json"
    if path.exists():
        answer = read_json(path)
    else:
        answer = infer(client, body)
        temporary = path.with_suffix(".tmp")
        write_json(temporary, answer)
        temporary.replace(path)
    obj = answer["result"]
    actual = LABELS.get(obj["verdict"], "unresolved") if obj else "unresolved"
    if row["predicate"] in {"spouse_of", "sibling_of"} and actual == "reverse":
        actual = "keep"
    print(f"{row['id']}: {actual}", flush=True)
    return {
        **row,
        "actual_decision": actual,
        "matches_draft_label": actual == row["expected_decision"],
        "reason": obj["reason"] if obj else None,
        "sha256_request": key,
        **{k: v for k, v in answer.items() if k != "result"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        client = YandexChat(os.environ["YANDEX_FOLDER_ID"], os.environ["YANDEX_API_KEY"])
    except KeyError as error:
        parser.error(f"set {error.args[0]} for Yandex AI Studio")
    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    books = index_books()
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(
            pool.map(lambda row: request_case(client, row, books, cache), challenge(books))
        )
    matrix = Counter((x["expected_decision"], x["actual_decision"]) for x in records)
    summary = {
        "cases": len(records),
        "matching_draft_labels": sum(r["matches_draft_label"] for r in records),
        "matrix": [
            {"expected": e, "actual": a, "count": n} for (e, a), n in sorted(matrix.items())
        ],
        "model": MODEL,
        "scope": "verifier decisions with supplied names and evidence",
    }
    write_json(args.out / "results.json", {"summary": summary, "records": records})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
