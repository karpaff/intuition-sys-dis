"""Evaluate extraction of relations by ID on the frozen NER catalogue."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from character_extract import (
    IDS,
    MODEL,
    RELATIONS,
    ROOT,
    STR,
    YandexChat,
    chapter_blocks,
    digest,
    infer,
    object_schema,
    read_json,
    windows,
)
from eval_characters import GOLD, claim_key, load_gold, scores, write_json
from ner_characters import eval_aliases

CATALOGUE = ROOT / "reports/ner_catalogue/evaluation_catalogue.jsonl"
HOLDOUT_CATALOGUE = ROOT / "data/eval/pilot/pack/crime_ner_catalogue.jsonl"
RESULTS = ROOT / "data/raw/ner_relations"
SYSTEM = """Извлеки только связи персонажей, которые следуют из текста окна.
Используй ID из списка героев для обоих участников. Варианты имени помогают
разрешить местоимения и обращения. Если участник неоднозначен, пропусти связь.
Предикаты: parent_of (родитель → ребёнок, мачеха или отчим не считаются родителями),
spouse_of (супруги), teacher_of (тот, кто учит → ученик, обучение может быть дома),
lends_to (кредитор → тот, кому дал деньги в долг, включая заём под залог),
sibling_of (брат или сестра). Не заменяй одно родство другим. Не угадывай имена
по знанию произведения. Не повторяй симметричную связь в обратном порядке.
В blocks укажи все необходимые номера блоков текущего окна. Если тип связи
или хотя бы один участник по этому тексту неясен, верни меньше записей.
Формат JSON: {"relations": [{"subject": "p1", "predicate": "...", "object": "p2",
"blocks": [1, 2]}]}. Пустой список допустим."""
SCHEMA = object_schema(
    {
        "relations": {
            "type": "array",
            "maxItems": 16,
            "items": object_schema(
                {
                    "subject": STR,
                    "object": STR,
                    "predicate": {"type": "string", "enum": sorted(RELATIONS)},
                    "blocks": IDS,
                }
            ),
        },
    }
)


def last_position(blocks):
    return max((b.chapter, b.end) for b in blocks)


def visible(mention, position):
    return (mention[0], mention[3]) <= position


def available_people(catalogue, blocks):
    end = last_position(blocks)
    start = (blocks[0].chapter, blocks[0].start)
    roster = {}
    for key, character in catalogue.items():
        forms = {}
        for form in character["forms"]:
            past = [m for m in form["mentions"] if visible(m, end)]
            if not past:
                continue
            # Prefer forms seen in the window, then the most recent prior forms.
            forms[form["name"]] = max(((m[0], m[2]) >= start, m[0], m[3]) for m in past)
        if forms:
            roster[key] = sorted(forms, key=forms.get, reverse=True)[:5]
    return roster


def make_request(blocks, roster, catalogue):
    inputs = "\n\n".join(f"[{index}] {b.text}" for index, b in enumerate(blocks, 1))
    people = []
    for key, forms in roster.items():
        mentions = [
            index
            for index, block in enumerate(blocks, 1)
            if any(
                m[0] == block.chapter and block.start <= m[2] < m[3] <= block.end
                for form in catalogue[key]["forms"]
                for m in form["mentions"]
            )
        ]
        people.append({"id": key, "forms": forms, "mentions_in_blocks": mentions})
    return {
        "temperature": 0,
        "max_tokens": 1400,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"Персонажи: {json.dumps(people, ensure_ascii=False)}"
                f"\n\nТекст:\n{inputs}",
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "ner_relations", "strict": True, "schema": SCHEMA},
        },
    }


def screened(rows, blocks, roster, catalogue):
    kept, rejected = [], []
    for row in rows:
        subject, obj, predicate = row["subject"], row["object"], row["predicate"]
        refs = row["blocks"]
        if subject not in roster or obj not in roster or subject == obj:
            reason = "unknown_or_same_participant"
        elif predicate not in RELATIONS or not refs or any(not 1 <= n <= len(blocks) for n in refs):
            reason = "invalid_type_or_block"
        else:
            cited = [blocks[i - 1] for i in sorted(set(refs))]
            end = last_position(cited)
            if all(visible(catalogue[key]["first_mention"], end) for key in (subject, obj)):
                key = claim_key(subject, predicate, obj)
                kept.append((key, [b.evidence() for b in cited]))
                continue
            reason = "evidence_precedes_participant"
        rejected.append({"proposal": row, "reason": reason})
    return kept, rejected


def extract_window(client, blocks, catalogue, cache):
    roster = available_people(catalogue, blocks)
    if len(roster) < 2:
        return [], [], []
    body = make_request(blocks, roster, catalogue)
    coordinates = [b.evidence() for b in blocks]
    key = digest(json.dumps([MODEL, coordinates, body], ensure_ascii=False).encode())
    path = cache / f"{key}.json"
    if path.exists():
        answer = read_json(path)
    else:
        answer = infer(client, body, discard_over_budget=True)
        temporary = path.with_suffix(".tmp")
        write_json(temporary, answer)
        temporary.replace(path)
    call = {
        "sha256_request": key,
        "blocks": coordinates,
        **{k: v for k, v in answer.items() if k != "result"},
    }
    print(f"{coordinates[0][:2]}: {answer['finish']} ({answer['seconds']} s)", flush=True)
    if answer["finish"] in {"length", "context_budget"} and len(blocks) > 1:
        middle = len(blocks) // 2
        left = extract_window(client, blocks[:middle], catalogue, cache)
        right = extract_window(client, blocks[middle:], catalogue, cache)
        return left[0] + right[0], left[1] + right[1], [call, *left[2], *right[2]]
    if answer["result"] is None:
        return [], [], [call]
    kept, rejected = screened(answer["result"]["relations"], blocks, roster, catalogue)
    return kept, rejected, [call]


def score_relations(records, catalogue, gold):
    from pymorphy3 import MorphAnalyzer

    morph = MorphAnalyzer()
    names = {key: eval_aliases(forms, morph) for key, forms in gold["characters"].items()}
    identities = {}
    for key, person in catalogue.items():
        found = eval_aliases([f["name"] for f in person["forms"]], morph)
        candidates = [g for g, aliases in names.items() if found & aliases]
        if len(candidates) == 1:
            identities[key] = candidates[0]
    expected = {claim_key(s, p, o): refs for s, p, o, refs in gold["claims"] if p in RELATIONS}
    matched, supported = set(), set()
    inspected = []
    for (subject, predicate, obj), bundles in sorted(records.items()):
        key = None
        if subject in identities and obj in identities:
            key = claim_key(identities[subject], predicate, identities[obj])
        correct = key in expected and key not in matched
        cited = correct and any(
            {tuple(r) for r in group} <= {tuple(span[:2]) for span in bundle}
            for group in expected[key]
            for bundle in bundles
        )
        if correct:
            matched.add(key)
        if cited:
            supported.add(key)
        inspected.append(
            {
                "ids": [catalogue[subject]["id"], predicate, catalogue[obj]["id"]],
                "names": [catalogue[subject]["name"], catalogue[obj]["name"]],
                "gold_key": key,
                "matched": correct,
                "supported_paragraphs": cited,
                "evidence_options": bundles,
            }
        )
    return {
        "metrics": scores(len(matched), len(records), len(expected)),
        "supported_paragraphs": len(supported),
        "missing": sorted(set(expected) - matched),
        "predictions": inspected,
    }


def load_catalogue(book, path):
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {row["id"]: row for row in rows if row.get("book", book) == book}


def run(client, gold, out, *, catalogue_path=CATALOGUE, gold_path=GOLD):
    chapters = chapter_blocks(gold["book"], gold["chapters"])
    rows = load_catalogue(gold["book"], catalogue_path).values()
    catalogue = {f"p{i}": row for i, row in enumerate(rows, 1)}
    if not catalogue:
        raise ValueError(f"No frozen NER catalogue for {gold['book']}")
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    packs = [pack for ch in chapters.values() for pack in windows(ch, 6000, 1)]
    records, rejected, calls = {}, [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = pool.map(lambda pack: extract_window(client, pack, catalogue, cache), packs)
        for kept, dropped, stats in results:
            for key, bundle in kept:
                options = records.setdefault(key, [])
                if bundle not in options:
                    options.append(bundle)
            rejected.extend(dropped)
            calls.extend(stats)
    return {
        "book": gold["book"],
        "chapters": gold["chapters"],
        "model": MODEL,
        "catalogue_sha256": digest(catalogue_path.read_bytes()),
        "gold_sha256": digest(gold_path.read_bytes()),
        "calls": calls,
        "rejected": rejected,
        **score_relations(records, catalogue, gold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test", "holdout"])
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    try:
        client = YandexChat(os.environ["YANDEX_FOLDER_ID"], os.environ["YANDEX_API_KEY"])
    except KeyError as error:
        parser.error(f"set the {error.args[0]} environment variable for Yandex AI Studio")
    gold, gold_path = load_gold(args.split)
    catalogue_path = HOLDOUT_CATALOGUE if args.split == "holdout" else CATALOGUE
    result = run(client, gold, args.out, catalogue_path=catalogue_path, gold_path=gold_path)
    write_json(args.out / f"{args.split}.json", result)
    print(result["metrics"], flush=True)


if __name__ == "__main__":
    main()
