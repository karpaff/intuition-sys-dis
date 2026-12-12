"""Check frozen relation proposals against their cited paragraphs."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from character_extract import (
    MODEL,
    STR,
    Block,
    YandexChat,
    chapter_blocks,
    digest,
    infer,
    object_schema,
    read_json,
)
from eval_characters import SYMMETRIC, claim_key, load_gold, write_json
from ner_relations import (
    CATALOGUE,
    HOLDOUT_CATALOGUE,
    ROOT,
    available_people,
    load_catalogue,
    score_relations,
)

PROPOSALS = ROOT / "reports/ner_relations/results.json"
RESULTS = ROOT / "data/raw/ner_verification"
SYSTEM = """Проверь, следует ли заявленная связь из приведённых фрагментов.
Проверяй один набор фрагментов и не используй знание книги за их пределами.
Сначала определи роли участников, затем сопоставь их с заявленной связью.
parent_of: родитель → ребёнок. Мачеха и отчим не считаются родителями.
spouse_of: супруги. sibling_of: брат или сестра. Обе связи симметричны.
teacher_of: кто действительно учил → ученик. Домашнее обучение подходит.
lends_to: кто предоставил деньги в долг → заёмщик. При закладе кредитор выдаёт
деньги, а заёмщик приносит вещь, платит проценты или выкупает её.
Аренда комнаты, подарок и простое упоминание денег не означают заём.
Формы имён — подсказки для разрешения местоимений. Они сами не доказывают связь.
Если неясно, о ком говорится или есть ли нужная связь, верни insufficient.
Если роли доказаны в указанном направлении или связь симметрична, верни supported.
Обратное направление отмечай как reversed только если точно доказаны обе роли
и предикат направленный. Баллы или степень уверенности не нужны.
В reason объясни решение одной фразой без длинных цитат.
Верни объект JSON с полями verdict и reason."""
SCHEMA = object_schema(
    {
        "verdict": {"type": "string", "enum": ["supported", "reversed", "insufficient"]},
        "reason": STR,
    }
)


def cited_blocks(chapters, bundle):
    result = []
    for chapter, paragraph, start, end in bundle:
        chapter_blocks = chapters.get(chapter, [])
        if not 1 <= paragraph <= len(chapter_blocks):
            raise ValueError(f"Invalid evidence paragraph: {(chapter, paragraph)}")
        block = chapter_blocks[paragraph - 1]
        if not block.start <= start < end <= block.end:
            raise ValueError(f"Invalid evidence span: {(chapter, paragraph, start, end)}")
        text = block.text[start - block.start : end - block.start]
        result.append(Block(text, chapter, paragraph, start, end))
    return sorted(result, key=lambda b: (b.chapter, b.start, b.end))


def request_body(proposal, blocks, catalogue):
    subject, predicate, obj = proposal
    roster = available_people({key: catalogue[key] for key in (subject, obj)}, blocks)
    if subject not in roster or obj not in roster:
        return None
    names = {"A": roster[subject], "B": roster[obj]}
    details = json.dumps(names, ensure_ascii=False)
    text = "\n\n".join(f"[{b.chapter}.{b.paragraph}] {b.text}" for b in blocks)
    return {
        "temperature": 0,
        "max_tokens": 420,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Участники: {details}\nЗаявленная связь: A → {predicate} → B\n\n{text}"
                ),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "relation_verdict", "strict": True, "schema": SCHEMA},
        },
    }


def check_bundle(client, proposal, bundle, chapters, catalogue, cache):
    blocks = cited_blocks(chapters, bundle)
    body = request_body(proposal, blocks, catalogue)
    if body is None:
        return {
            "bundle": bundle,
            "verdict": "unavailable_participant",
            "reason": "Для одного из участников нет доступной по позиции формы имени.",
            "call": None,
        }
    key = digest(json.dumps([MODEL, bundle, body], ensure_ascii=False).encode())
    path = cache / f"{key}.json"
    if path.exists():
        response = read_json(path)
    else:
        response = infer(client, body)
        tmp = path.with_suffix(".tmp")
        write_json(tmp, response)
        tmp.replace(path)
    content = response["result"]
    call = {"sha256_request": key, **{k: v for k, v in response.items() if k != "result"}}
    if content is None:
        return {"bundle": bundle, "verdict": "no_decision", "reason": None, "call": call}
    return {"bundle": bundle, **content, "call": call}


def resolve_verdict(proposal, checks):
    subject, predicate, obj = proposal
    support = [c["bundle"] for c in checks if c["verdict"] == "supported"]
    reverse = [c["bundle"] for c in checks if c["verdict"] == "reversed"]
    if predicate in SYMMETRIC:
        # A swapped pair describes the same relation.
        support += reverse
        reverse = []
    if support and reverse:
        return "conflict", None, []
    if support:
        return "keep", claim_key(subject, predicate, obj), support
    if reverse:
        return "reverse", claim_key(obj, predicate, subject), reverse
    if any(c["verdict"] == "no_decision" for c in checks):
        return "unresolved", None, []
    return "reject", None, []


def verify(client, split, out, proposals=None):
    baseline = read_json(PROPOSALS)[split] if proposals is None else read_json(proposals)
    gold, gold_path = load_gold(split)
    catalogue_path = HOLDOUT_CATALOGUE if split == "holdout" else CATALOGUE
    if (baseline["book"], baseline["chapters"], baseline["model"]) != (
        gold["book"],
        gold["chapters"],
        MODEL,
    ):
        raise ValueError("The stored proposals use a different book, scope or model")
    if baseline["gold_sha256"] != digest(gold_path.read_bytes()):
        raise ValueError("The gold dataset changed since proposing relations")
    if baseline["catalogue_sha256"] != digest(catalogue_path.read_bytes()):
        raise ValueError("The NER catalogue changed since proposing relations")
    catalogue = load_catalogue(gold["book"], catalogue_path)
    chapters = chapter_blocks(gold["book"], gold["chapters"])
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    jobs = [
        (i, row["ids"], b)
        for i, row in enumerate(baseline["predictions"])
        for b in row["evidence_options"]
    ]
    by_row = [[] for _ in baseline["predictions"]]
    with ThreadPoolExecutor(max_workers=3) as pool:

        def evaluate(job):
            i, proposal, bundle = job
            check = check_bundle(client, proposal, bundle, chapters, catalogue, cache)
            return i, check

        for index, check in pool.map(evaluate, jobs):
            by_row[index].append(check)
            print(f"{split} proposal {index + 1}: {check['verdict']}", flush=True)

    records = {}
    audit = []
    for row, checks in zip(baseline["predictions"], by_row, strict=True):
        result, key, evidence = resolve_verdict(row["ids"], checks)
        if key:
            options = records.setdefault(key, [])
            options.extend(bundle for bundle in evidence if bundle not in options)
        audit.append(
            {
                "proposal": row["ids"],
                "names": row["names"],
                "decision": result,
                "output": key,
                "checks": checks,
            }
        )
    return {
        "book": gold["book"],
        "chapters": gold["chapters"],
        "model": MODEL,
        "proposal_sha256": digest((proposals or PROPOSALS).read_bytes()),
        "catalogue_sha256": baseline["catalogue_sha256"],
        "gold_sha256": baseline["gold_sha256"],
        "before": baseline["metrics"],
        "before_supported_paragraphs": baseline["supported_paragraphs"],
        "decisions": dict(Counter(a["decision"] for a in audit)),
        "audit": audit,
        **score_relations(records, catalogue, gold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test", "holdout"])
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--proposals", type=Path, help="Results for a single split")
    args = parser.parse_args()
    if args.split == "holdout" and args.proposals is None:
        parser.error("holdout requires --proposals from the holdout relation extraction run")
    try:
        client = YandexChat(os.environ["YANDEX_FOLDER_ID"], os.environ["YANDEX_API_KEY"])
    except KeyError as error:
        parser.error(f"set the {error.args[0]} environment variable for Yandex AI Studio")
    result = verify(client, args.split, args.out, args.proposals)
    write_json(args.out / f"{args.split}.json", result)
    print(result["metrics"], flush=True)


if __name__ == "__main__":
    main()
