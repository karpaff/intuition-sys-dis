"""Build a text-anchored character catalogue from Natasha PER mentions."""

import argparse
import json
import os
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from character_extract import MAX_OUTPUT, MODEL, ROOT, YandexChat, chapter_blocks, digest, read_json
from eval_characters import GOLD, alias_key, scores

MERGE_PROMPT = """Сгруппируй формы имён из NER русского художественного текста.
Для каждого отдельного человека выбери один ID для основного имени и ID остальных его форм.
Разные падежи, отчество, полное имя и прозвище объединяй, если они относятся к одному лицу.
Если у короткой формы возможны несколько носителей, не объединяй их по этой форме.
Игнорируй междометия, названия мест, явно нарицательные слова и авторов или героев чужих
произведений, если они попали в список как культурная отсылка.
Частота помогает оценить кандидата. Редкое настоящее имя оставляй.
В ответе используй только ID из входа. Каждый ID разрешён в одной группе.
При сомнении оставь отдельную группу. Верни только JSON."""
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["characters"],
    "properties": {
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name_id", "alias_ids"],
                "properties": {
                    "name_id": {"type": "string"},
                    "alias_ids": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}
EXPECTED_CHAPTERS = {"ionych": list(range(1, 6)), "crime": list(range(1, 42))}
BATCH_SIZE = 50
HONORIFICS = {"госпожа", "господин", "доктор", "мадам", "сударь", "сударыня"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def collect_candidates(chapters):
    from natasha import NewsEmbedding, NewsNERTagger, Segmenter
    from ner_audit import person_spans

    segmenter = Segmenter()
    tagger = NewsNERTagger(NewsEmbedding())
    names = defaultdict(list)
    excluded = 0
    for chapter, blocks in chapters.items():
        text = "\n\n".join(b.text for b in blocks)
        starts = [b.start for b in blocks]
        for span in person_spans(text, segmenter, tagger):
            surface = span.text.strip()
            start = span.start + len(span.text) - len(span.text.lstrip())
            end = start + len(surface)
            paragraph = blocks[bisect_right(starts, start) - 1]
            if end > paragraph.end or text[start:end] != surface:
                excluded += 1
                continue
            names[surface].append([chapter, paragraph.paragraph, start, end])
    candidates = {}
    for index, name in enumerate(sorted(names, key=lambda n: (n.casefold(), n)), 1):
        candidates[f"n{index:04d}"] = {"name": name, "mentions": names[name]}
    return candidates, excluded


def valid_groups(rows, available):
    """Keep unambiguous assignments and ignore any IDs that were never supplied."""
    main_counts = Counter(r["name_id"] for r in rows)
    alias_counts = Counter(k for row in rows for k in set(row["alias_ids"]))
    groups = {}
    for row in rows:
        key = row["name_id"]
        if key not in available or main_counts[key] != 1:
            continue
        groups[key] = {
            k
            for k in row["alias_ids"]
            if k in available and main_counts[k] == 0 and alias_counts[k] == 1
        }
    return groups


def signature(candidate):
    return candidate["name"].casefold().replace("ё", "е")


def prepare_candidates(candidates, min_mentions):
    """Consolidate only casing and ё/е, retaining every original span."""
    groups = defaultdict(list)
    for key, item in candidates.items():
        groups[signature(item)].append(key)
    prepared = {}
    for keys in groups.values():
        if sum(len(candidates[k]["mentions"]) for k in keys) < min_mentions:
            continue
        primary = max(keys, key=lambda k: len(candidates[k]["mentions"]))
        prepared[primary] = set(keys) - {primary}
    return prepared


def prompt_row(key, aliases, candidates):
    ids = [key, *sorted(aliases)]
    return {
        "id": key,
        "names": [candidates[k]["name"] for k in ids],
        "count": sum(len(candidates[k]["mentions"]) for k in ids),
    }


def merge_batch(client, groups, candidates, cache):
    prompt = [prompt_row(k, group, candidates) for k, group in groups.items()]
    body = {
        "temperature": 0,
        "max_tokens": MAX_OUTPUT,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": MERGE_PROMPT},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "catalogue", "strict": True, "schema": SCHEMA},
        },
    }
    key = digest(json.dumps([MODEL, body], ensure_ascii=False).encode())
    path = cache / f"{key}.json"
    if path.exists():
        data = read_json(path)
    else:
        response, retries = client.request(body)
        (choice,) = response["choices"]
        finish = choice["finish_reason"]
        choices = json.loads(choice["message"]["content"])["characters"] if finish == "stop" else []
        data = {
            "finish": finish,
            "groups": choices,
            "tokens": response["usage"],
            "model": response["model"].replace(client.folder, "<folder>"),
            "retries": retries,
        }
        tmp = path.with_suffix(".tmp")
        write_json(tmp, data)
        tmp.replace(path)
    print(
        f"{len(groups)} NER candidates → {len(data['groups'])} groups ({data['finish']})",
        flush=True,
    )
    stats = [
        {
            "sha256_request": key,
            "input_groups": len(groups),
            **{k: v for k, v in data.items() if k != "groups"},
        }
    ]
    if data["finish"] == "stop":
        return valid_groups(data["groups"], groups), stats
    if data["finish"] != "length" or len(groups) <= 1:
        raise RuntimeError(f"Yandex AI Studio returned {data['finish']} in NER grouping")
    items = list(groups.items())
    middle = len(items) // 2
    left, first = merge_batch(client, dict(items[:middle]), candidates, cache)
    right, second = merge_batch(client, dict(items[middle:]), candidates, cache)
    return left | right, stats + first + second


def flatten(groups, links):
    return {
        key: groups[key] | aliases | set().union(*(groups[k] for k in aliases))
        for key, aliases in links.items()
    }


def group_candidates(client, candidates, initial, cache):
    cache.mkdir(parents=True, exist_ok=True)
    groups, calls = {}, []
    items = list(initial.items())
    chunks = [dict(items[start : start + BATCH_SIZE]) for start in range(0, len(items), BATCH_SIZE)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = pool.map(lambda chunk: merge_batch(client, chunk, candidates, cache), chunks)
        for chunk, (links, stats) in zip(chunks, results, strict=True):
            groups.update(flatten(chunk, links))
            calls.extend(stats)
    if len(items) > BATCH_SIZE and len(groups) > 1:
        # A name and its diminutive may have landed in different alphabetical batches.
        links, stats = merge_batch(client, groups, candidates, cache)
        assigned = set(links) | set().union(*links.values())
        remaining = {k: v for k, v in groups.items() if k not in assigned}
        groups = flatten(groups, links) | remaining
        calls.extend(stats)
    return groups, calls


def catalogue(book, candidates, groups):
    output = []
    for primary, other_ids in groups.items():
        rows = []
        for key in [primary, *sorted(other_ids)]:
            item = candidates[key]
            rows.append({"name": item["name"], "mentions": sorted(item["mentions"])})
        first = min(span for row in rows for span in row["mentions"])
        output.append(
            {
                "id": f"{book}:{first[0]}:{first[2]}",
                "name": rows[0]["name"],
                "forms": rows,
                "first_mention": first,
            }
        )
    return sorted(output, key=lambda c: c["first_mention"])


def eval_aliases(names, morph):
    aliases = set()
    for name in names:
        words = [w for w in alias_key(name).split() if w not in HONORIFICS]
        if not words:
            continue
        aliases.add(" ".join(words))
        forms = []
        for word in words:
            readings = morph.parse(word)
            proper_name = next(
                (p for p in readings if {"Name", "Surn", "Patr"} & p.tag.grammemes),
                readings[0],
            )
            forms.append(proper_name.normal_form)
        aliases.add(alias_key(" ".join(forms)))
    return aliases


def evaluate(characters, gold):
    from pymorphy3 import MorphAnalyzer

    morph = MorphAnalyzer()
    expected = {person: eval_aliases(names, morph) for person, names in gold["characters"].items()}
    matches = set()
    extras = []
    for c in characters:
        names = eval_aliases([f["name"] for f in c["forms"]], morph)
        possible = {person for person, a in expected.items() if a & names}
        if len(possible) == 1 and not matches & possible:
            matches.update(possible)
        else:
            extras.append({"name": c["name"], "matches": sorted(possible)})
    return {
        "metrics": scores(len(matches), len(characters), len(expected)),
        "missing": sorted(set(expected) - matches),
        "extra_or_duplicate": extras,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["eval", "full"], default="full")
    parser.add_argument("--min-mentions", type=int, choices=[1, 2], default=1)
    parser.add_argument("--merge", action="store_true", help="Group names via Yandex AI Studio")
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/ner_characters")
    args = parser.parse_args()
    if args.merge:
        try:
            client = YandexChat(os.environ["YANDEX_FOLDER_ID"], os.environ["YANDEX_API_KEY"])
        except KeyError as error:
            parser.error(f"set the {error.args[0]} environment variable for Yandex AI Studio")
    gold = {x["book"]: x for x in read_json(GOLD)["splits"].values()}
    args.out.mkdir(parents=True, exist_ok=True)
    for book, book_chapters in EXPECTED_CHAPTERS.items():
        selected = gold[book]["chapters"] if args.scope == "eval" else book_chapters
        candidates, excluded = collect_candidates(chapter_blocks(book, selected))
        groups = prepare_candidates(candidates, args.min_mentions)
        count = len(groups)
        calls = []
        if args.merge:
            groups, calls = group_candidates(client, candidates, groups, args.out / "cache")
        characters = catalogue(book, candidates, groups)
        result = {
            "book": book,
            "chapters": selected,
            "stage": "ner_grouped" if args.merge else "ner_candidates",
            "min_mentions": args.min_mentions,
            "surface_forms": len(candidates),
            "cross_paragraph_or_invalid_spans": excluded,
            "prepared_candidates": count,
            "mentions": sum(len(v["mentions"]) for v in candidates.values()),
            "characters": characters,
            "calls": calls,
        }
        if args.scope == "eval":
            result["evaluation"] = evaluate(characters, gold[book])
        stage = result["stage"]
        write_json(args.out / f"{args.scope}-{book}-{stage}-{args.min_mentions}.json", result)
        print(f"{book}: {count} candidates, {len(characters)} catalogue entries", flush=True)


if __name__ == "__main__":
    main()
