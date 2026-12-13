"""Extract attributable quotes from frozen EPUBs and package a local inference catalogue."""

import argparse
import gzip
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_inference_catalog import build as build_curated_catalog
from character_extract import (
    EDA,
    MODEL,
    ROOT,
    STR,
    YandexChat,
    chapter_blocks,
    digest,
    infer,
    name_key,
    object_schema,
    read_json,
    windows,
)

DATA = ROOT / "data/inference"
CACHE = ROOT / "data/raw/inference-facts"
FULL = CACHE.parent / "catalog.full.json.gz"
INDEX = DATA / "facts.index.json.gz"
KINDS = ["identity", "occupation", "age", "trait", "event", "relation"]
SYSTEM = """Выделяй факты о персонажах художественного текста из входного окна.
Учитывай биографию, занятия, возраст, быт, свойства, поступки, высказывания героя, события,
встречи и отношения. Отмечай каждое отдельное новое сведение о любом из данных персонажей.
Для связи между двумя персонажами выбери relation и оба ID. Для остальных сведений
target — пустая строка. Kind identity подходит только для короткой биографической справки.
О намерении говори только как о намерении. Не выдавай речь персонажа за вывод повествователя.
В качестве evidence копируй одну или две точные непрерывные выдержки из указанных блоков,
сохраняя орфографию. Выдержка должна быть понятной и подтверждать сведение в этом контексте.
Для местоимений приведи соседнюю выдержку, где ясно, о ком речь. Не пересказывай текст
и не используй сведения из других мест книги. В topics кратко укажи смысл для поиска,
например «учёба, университет» или «приглашение на поминки». Пустой список допустим."""
SCHEMA = object_schema(
    {
        "facts": {
            "type": "array",
            "maxItems": 18,
            "items": object_schema(
                {
                    "subject": STR,
                    "target": STR,
                    "kind": {"type": "string", "enum": KINDS},
                    "topics": {"type": "array", "maxItems": 5, "items": STR},
                    "evidence": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 2,
                        "items": object_schema({"block": {"type": "integer"}, "quote": STR}),
                    },
                }
            ),
        }
    }
)


def add_source(book, block, quote, start):
    key = f"{block.chapter}:{start}:{len(quote)}"
    book["sources"].setdefault(
        key,
        {
            "chapter": block.chapter,
            "paragraph": block.paragraph,
            "start": start,
            "end": start + len(quote),
            "reveal_offset": block.end,
            "quote": quote,
        },
    )
    return key


def catalogue_mentions(book_id, book, blocks):
    path = ROOT / f"data/eval/pilot/pack/{book_id}_ner_catalogue.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    mentions = defaultdict(list)
    labels = defaultdict(set)
    for person, names in book["people"].items():
        for name in names:
            for form in [name["text"], *name.get("forms", [])]:
                labels[name_key(form)].add(person)

    for row in rows:
        matches = set().union(*(labels[name_key(form["name"])] for form in row["forms"]))
        if len(matches) > 1:
            continue
        person = next(iter(matches)) if matches else row["id"]
        existing = {
            name_key(form)
            for name in book["people"].get(person, [])
            for form in [name["text"], *name.get("forms", [])]
        }
        additions = []
        for form in row["forms"]:
            valid = []
            for ch, p, start, end in form["mentions"]:
                block = blocks[ch, p]
                quote = block.text[start - block.start : end - block.start]
                if name_key(quote) != name_key(form["name"]):
                    continue
                mentions[ch, p].append((start, end, person, quote))
                valid.append((ch, start, block, quote))
            if valid and name_key(form["name"]) not in existing:
                _, start, block, quote = min(valid, key=lambda item: item[:2])
                additions.append((block.chapter, start, block, quote))
        for _, start, block, quote in sorted(additions, key=lambda item: item[:2]):
            ref = add_source(book, block, quote, start)
            book["people"].setdefault(person, []).append({"text": quote, "source": ref})
    return mentions


def request_window(blocks, mentions):
    people = defaultdict(set)
    for block in blocks:
        for start, end, person, form in mentions[block.chapter, block.paragraph]:
            if block.start <= start < end <= block.end:
                people[person].add(form)
    roster = {f"p{i}": key for i, key in enumerate(people, 1)}
    descriptions = {key: sorted(people[person]) for key, person in roster.items()}
    text = "\n\n".join(f"[{i}] {block.text}" for i, block in enumerate(blocks, 1))
    return roster, {
        "temperature": 0,
        "max_tokens": 2300,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"Персонажи: {json.dumps(descriptions, ensure_ascii=False)}\n\n{text}",
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "book_facts", "strict": True, "schema": SCHEMA},
        },
    }


def infer_window(client, blocks, mentions, cache):
    roster, body = request_window(blocks, mentions)
    if not roster:
        return []
    positions = [block.evidence() for block in blocks]
    key = digest(json.dumps([MODEL, positions, body], ensure_ascii=False).encode())
    path = cache / f"{key}.json"
    if path.is_file():
        result = read_json(path)
    else:
        if client is None:
            raise FileNotFoundError(f"No response cached for {positions[0]} ({key})")
        result = infer(client, body, discard_over_budget=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)
    completed = [(blocks, roster, result)]
    if result["finish"] in {"length", "context_budget"}:
        size = sum(len(b.text) for b in blocks)
        if size > 1400:
            for pack in windows(blocks, (size + 1) // 2, 0):
                completed.extend(infer_window(client, pack, mentions, cache))
    return completed


def person_lookup(book, roster):
    aliases = defaultdict(set)
    for person in roster.values():
        for name in book["people"].get(person, []):
            for form in (name["text"], *name.get("forms", [])):
                aliases[name_key(form)].add(person)

    def resolve(value):
        if value in roster:
            return roster[value]
        key = name_key(value)
        words = key.split()
        matches = aliases[key]
        if not matches and len(words) > 1 and len(words[-1]) >= 4:
            matches = aliases[words[-1]]
        return next(iter(matches)) if len(matches) == 1 else None

    return resolve


def extract_row(book, originals, blocks, mentions, resolve, row):
    subject, target = resolve(row["subject"]), resolve(row["target"])
    kind = row["kind"]
    if (
        subject not in book["people"]
        or (row["target"] and target not in book["people"])
        or (kind == "relation") != (target is not None)
        or subject == target
    ):
        return None
    spans = []
    for proof in row["evidence"]:
        index, quote = proof["block"], proof["quote"].strip()
        if not 1 <= index <= len(blocks) or not 12 <= len(quote) <= 320:
            return None
        block = blocks[index - 1]
        offset = block.text.find(quote)
        if offset < 0:
            return None
        spans.append((originals[block.chapter, block.paragraph], quote, block.start + offset))
    if not spans:
        return None
    if kind == "relation":
        named = {
            person
            for block, quote, start in spans
            for left, right, person, _ in mentions[block.chapter, block.paragraph]
            if start <= left < right <= start + len(quote)
        }
        if not {subject, target} <= named:
            return None
    topics = [t.strip()[:80] for t in row["topics"][:5] if re.search(r"\w", t)]
    texts = list(dict.fromkeys(quote for _, quote, _ in spans))
    refs = list(dict.fromkeys(add_source(book, *span) for span in spans))
    identity = digest(json.dumps([subject, target, kind, texts], ensure_ascii=False).encode())[:16]
    return {
        "id": f"q-{identity}",
        "kind": kind,
        "subject": subject,
        "target": target,
        "text": " … ".join(f"«{text}»" for text in texts),
        "evidence": [refs],
        "topics": topics,
        "extractive": True,
    }


def extract_book(client, book_id, book, workers):
    chapters = chapter_blocks(book_id, range(1, len(book["chapters"]) + 1))
    originals = {(b.chapter, b.paragraph): b for chapter in chapters.values() for b in chapter}
    mentions = catalogue_mentions(book_id, book, originals)
    cache = CACHE / book_id
    cache.mkdir(parents=True, exist_ok=True)
    packs = [pack for chapter in chapters.values() for pack in windows(chapter, 6200, 1)]
    facts, usage = {}, defaultdict(int)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda pack: infer_window(client, pack, mentions, cache), packs)
        for number, completed in enumerate(results, 1):
            for blocks, roster, outcome in completed:
                usage[outcome["finish"]] += 1
                usage["input_tokens"] += outcome["tokens"]["prompt_tokens"]
                usage["output_tokens"] += outcome["tokens"]["completion_tokens"]
                if outcome["result"] is None:
                    continue
                resolve = person_lookup(book, roster)
                for row in outcome["result"]["facts"]:
                    if fact := extract_row(book, originals, blocks, mentions, resolve, row):
                        old = facts.setdefault(fact["id"], fact)
                        for bundle in fact["evidence"]:
                            if bundle not in old["evidence"]:
                                old["evidence"].append(bundle)
                    else:
                        usage["discarded_rows"] += 1
            if number % 10 == 0 or number == len(packs):
                print(f"{book_id}: {number}/{len(packs)} windows, {len(facts)} facts", flush=True)
    book["facts"].extend(facts.values())
    return dict(usage)


def save(path, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def save_index(catalog):
    for book in catalog["books"].values():
        book.pop("passages", None)
        for source in book["sources"].values():
            del source["quote"]
        for fact in book["facts"]:
            if fact.get("extractive"):
                del fact["text"]
    save(INDEX, catalog)


def book_passages(chapters):
    for chapter in chapters.values():
        for block in chapter:
            start = 0
            while start < len(block.text):
                end = min(start + 620, len(block.text))
                if end < len(block.text):
                    boundary = block.text.rfind(" ", start + 310, end)
                    if boundary != -1:
                        end = boundary
                quote = block.text[start:end].strip()
                if quote:
                    offset = (
                        start + len(block.text[start:end]) - len(block.text[start:end].lstrip())
                    )
                    yield {
                        "chapter": block.chapter,
                        "paragraph": block.paragraph,
                        "start": block.start + offset,
                        "end": block.start + offset + len(quote),
                        "reveal_offset": block.end,
                        "quote": quote,
                    }
                start = end


def merge_curated(book, curated, identity_anchors):
    for key, source in curated["sources"].items():
        if key in book["sources"] and book["sources"][key] != source:
            raise ValueError(f"Curated source coordinates changed: {key}")
    book["sources"].update(curated["sources"])

    for person, aliases in curated["people"].items():
        known = {name_key(alias["text"]) for alias in aliases}
        additions = book["people"].get(person, [])
        if anchor := identity_anchors.get(person):
            additions = [alias for alias in additions if anchor in name_key(alias["text"])]
        book["people"][person] = [
            *aliases,
            *(alias for alias in additions if name_key(alias["text"]) not in known),
        ]

    curated_ids = {row["id"] for row in curated["facts"]}
    facts = [*curated["facts"]]
    for fact in book["facts"]:
        if fact["id"] in curated_ids:
            continue
        anchors = {
            identity_anchors[person]
            for person in (fact["subject"], fact.get("target"))
            if person in identity_anchors
        }
        if anchors:
            evidence = []
            for bundle in fact["evidence"]:
                quote = name_key(" ".join(book["sources"][ref]["quote"] for ref in bundle))
                if all(anchor in quote for anchor in anchors):
                    evidence.append(bundle)
            if not evidence:
                continue
            fact = {**fact, "evidence": evidence}
        if fact.get("extractive"):
            quotes = dict.fromkeys(book["sources"][ref]["quote"] for ref in fact["evidence"][0])
            fact = {**fact, "text": " … ".join(f"«{quote}»" for quote in quotes)}
        facts.append(fact)
    book["facts"] = facts


def from_index():
    catalog = json.loads(gzip.decompress(INDEX.read_bytes()))
    editions = {row["book"]: row["sha256_epub"] for row in read_json(EDA / "sources.json")}
    annotations = read_json(DATA / "annotations.json")
    curated = build_curated_catalog()["books"]
    for key, book in catalog["books"].items():
        if book["edition_sha256"] != editions[key]:
            raise ValueError(f"Index refers to a different EPUB revision: {key}")
        chapters = chapter_blocks(key, range(1, len(book["chapters"]) + 1))
        book["passages"] = list(book_passages(chapters))
        for source in book["sources"].values():
            block = chapters[source["chapter"]][source["paragraph"] - 1]
            if not block.start <= source["start"] < source["end"] <= block.end:
                raise ValueError(f"Invalid source coordinates in {key}")
            if source["reveal_offset"] != block.end:
                raise ValueError(f"Invalid reveal boundary in {key}")
            source["quote"] = block.text[
                source["start"] - block.start : source["end"] - block.start
            ]
        merge_curated(book, curated[key], annotations[key].get("identity_anchors", {}))
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=FULL)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cached-only", action="store_true")
    modes.add_argument("--from-index", action="store_true")
    args = parser.parse_args()
    if args.from_index:
        save(args.output, from_index())
        return
    catalog = read_json(DATA / "catalog.json")
    client = None
    if not args.cached_only:
        client = YandexChat(os.environ["YANDEX_FOLDER_ID"], os.environ["YANDEX_API_KEY"])
    usage = {
        key: extract_book(client, key, book, args.workers) for key, book in catalog["books"].items()
    }
    annotations = read_json(DATA / "annotations.json")
    curated = build_curated_catalog()["books"]
    for key, book in catalog["books"].items():
        chapters = chapter_blocks(key, range(1, len(book["chapters"]) + 1))
        merge_curated(book, curated[key], annotations[key].get("identity_anchors", {}))
        book["passages"] = list(book_passages(chapters))
    save(args.output, catalog)
    save_index(catalog)
    print(json.dumps(usage, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
