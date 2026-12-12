"""Extract character data from EPUB windows or aligned literary profiles."""

import csv
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from eda import CACHE, ROOT, load_chapters
from quote_utils import Quotes

EDA = ROOT / "reports/eda"
MODEL = "deepseek-v4.1-flash"
ENDPOINT = "https://ai.api.cloud.yandex.net/v1/chat/completions"
CONTEXT_BUDGET = 6144
MAX_OUTPUT = 3000
ONTOLOGY = {
    "profession": ["doctor", "student", "moneylender", "official", "valet", "landlady", "tailor"],
    "skill": ["writes_fiction", "plays_piano", "amateur_theatre"],
    "age": [],
    "parent_of": [],
    "spouse_of": [],
    "teacher_of": [],
    "lends_to": [],
    "sibling_of": [],
}
RELATIONS = {"parent_of", "spouse_of", "teacher_of", "lends_to", "sibling_of"}
SYSTEM = """Извлекай сведения о персонажах русского произведения только из входа.
В characters включай всех людей с собственным именем, фамилией или устойчивым
прозвищем, даже если они только упомянуты. Исключай безымянные роли, коллективы,
припевы и культурные сравнения. Имя давай в именительном падеже; используй самое
полное доступное имя. В aliases включай лишь альтернативные имена того же лица,
которые реально есть во входе. Не добавляй фамилию или прозвище по памяти.
В claims включай только следующие атомарные сведения:
profession (doctor, student, moneylender, official, valet, landlady, tailor),
skill (writes_fiction, plays_piano, amateur_theatre), age (число строкой),
parent_of (родитель → ребёнок), spouse_of, teacher_of (учитель → ученик),
lends_to (заимодавец → заёмщик), sibling_of. Для отношений object — имя второго
персонажа. Возраст приблизительный допустим, если указано число. Планы и сравнения
не считаются фактами. В subject и object для имён используй name из characters.
Для каждой записи укажи номера блоков, вместе подтверждающих запись, включая
блок, где названо лицо. Для одного факта указывай только необходимое подтверждение.
Верни объект JSON с массивами characters и claims. Пустые массивы допустимы."""
IDS = {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "integer"}}
STR = {"type": "string"}


def object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


SCHEMA = object_schema(
    {
        "characters": {
            "type": "array",
            "maxItems": 18,
            "items": object_schema(
                {
                    "name": STR,
                    "aliases": {"type": "array", "maxItems": 6, "items": STR},
                    "blocks": IDS,
                }
            ),
        },
        "claims": {
            "type": "array",
            "maxItems": 18,
            "items": object_schema(
                {
                    "subject": STR,
                    "predicate": {"type": "string", "enum": list(ONTOLOGY)},
                    "object": STR,
                    "blocks": IDS,
                }
            ),
        },
    }
)


def read_json(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(value).hexdigest()


def name_key(name):
    return " ".join(re.findall(r"[а-яa-z0-9]+", name.casefold().replace("ё", "е")))


@dataclass(frozen=True)
class Block:
    text: str
    # Coordinates refer to the unchanged EDA chapter, not the rendered prompt.
    chapter: int
    paragraph: int
    start: int
    end: int

    def evidence(self):
        return [self.chapter, self.paragraph, self.start, self.end]


def chapter_blocks(book, selected):
    manifest = {
        r["chapter_order"]: r["sha256_text"]
        for r in read_json(EDA / "chapters.json")
        if r["book"] == book
    }
    result = {}
    for chapter in load_chapters(book):
        order = chapter["chapter_order"]
        if order not in selected:
            continue
        text = chapter["text"]
        if digest(text.encode()) != manifest[order] or "\n\n".join(chapter["paragraphs"]) != text:
            raise ValueError(f"Chapter differs from the EDA snapshot: {book}/{order}")
        offset = 0
        result[order] = []
        for number, paragraph in enumerate(chapter["paragraphs"], 1):
            end = offset + len(paragraph)
            result[order].append(Block(paragraph, order, number, offset, end))
            offset = end + 2
    if set(result) != set(selected):
        raise ValueError(f"Missing requested chapters for {book}")
    return result


def windows(blocks, limit, overlap):
    """Keep original coordinates even for paragraphs that exceed the window."""
    pieces = []
    for block in blocks:
        if len(block.text) <= limit:
            pieces.append(block)
            continue
        if len(block.text) != block.end - block.start:
            raise ValueError("Rendered input block is too long to split without changing evidence")
        for start in range(0, len(block.text), limit):
            part = block.text[start : start + limit]
            pieces.append(
                Block(
                    part,
                    block.chapter,
                    block.paragraph,
                    block.start + start,
                    block.start + start + len(part),
                )
            )
    cursor = 0
    while cursor < len(pieces):
        end = cursor + 1
        size = len(pieces[cursor].text)
        while end < len(pieces) and size + len(pieces[end].text) <= limit:
            size += len(pieces[end].text)
            end += 1
        yield pieces[cursor:end]
        if end == len(pieces):
            return
        cursor = max(cursor + 1, end - overlap)


class ProfileQuotes(Quotes):
    """Capture the immediately preceding editorial segment within the article."""

    def __init__(self):
        super().__init__()
        self.prose = []
        self.leads = []
        self.previous = ""

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "div", "h2", "h3"} and not self.active:
            text = " ".join("".join(self.prose).split())
            if text:
                self.previous = text
            self.prose.clear()
        if tag == "blockquote":
            text = " ".join("".join(self.prose).split())
            self.leads.append((text or self.previous)[-450:])
            self.previous = ""
            self.prose.clear()
        super().handle_starttag(tag, attrs)

    def handle_data(self, data):
        if not self.active:
            self.prose.append(data)
        super().handle_data(data)


def website_windows(book, chapters):
    profiles = defaultdict(list)
    with (ROOT / "data/characters/profiles.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["book_id"] == book and row["entity_type"] == "person":
                profiles[row["profile_url"]].append(row["character"])

    pages = {r["url"]: r for r in read_json(ROOT / "data/characters/profile_sources.json")}
    by_url = defaultdict(list)
    for row in read_json(EDA / "profile_verification.json")["quotes"]:
        if row["book_id"] != book or row["status"] != "unique":
            continue
        (span,) = row["candidates"]
        if span["chapter_order"] in chapters:
            by_url[row["profile_url"]].append((row, span))

    for url, rows in sorted(by_url.items()):
        if url not in profiles:
            continue
        page = pages[url]
        path = CACHE / page["cache_file"]
        raw = path.read_bytes()
        if digest(raw) != page["sha256_raw"]:
            raise ValueError(f"Profile differs from the EDA snapshot: {url}")
        parser = ProfileQuotes()
        parser.feed(raw.decode())
        selected = []
        for row, span in rows:
            index = row["quote_index"] - 1
            if digest(parser.items[index].encode()) != row["quote_sha256"]:
                raise ValueError(f"Quote order differs from the EDA snapshot: {url}")
            chapter = span["chapter_order"]
            for block in chapters[chapter]:
                start, end = max(block.start, span["start"]), min(block.end, span["end"])
                if start >= end:
                    continue
                source = block.text[start - block.start : end - block.start]
                if not source.strip():
                    continue
                label = ", ".join(profiles[url])
                lead = parser.leads[index]
                if len(source) > 3050:
                    continue
                text = f"Профиль: {label}. Тезис сайта: {lead}\nЦитата из книги: {source}"
                selected.append(Block(text, chapter, block.paragraph, start, end))
        for pack in windows(selected, 3800, 0):
            yield url, pack


@dataclass(frozen=True)
class YandexChat:
    folder: str = field(repr=False)
    api_key: str = field(repr=False)

    def request(self, body):
        request = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(
                {"model": f"gpt://{self.folder}/{MODEL}", **body}, ensure_ascii=False
            ).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    return json.load(response), attempt
            except urllib.error.HTTPError as error:
                if attempt == 2 or error.code not in {429, 500, 502, 503, 504}:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("Yandex AI Studio request exhausted its retries")


def make_request(blocks, source):
    if source == "epub":
        note = "Номера относятся к блокам текущего окна EPUB."
    else:
        note = (
            "Тезис сайта и название профиля помогают интерпретации. "
            "Имя и факт должны подтверждаться именно полем «Цитата из книги»."
        )
    inputs = "\n\n".join(f"[{i}] {b.text}" for i, b in enumerate(blocks, 1))
    return {
        "temperature": 0,
        "max_tokens": MAX_OUTPUT,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{note}\n\n{inputs}"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "extract", "strict": True, "schema": SCHEMA},
        },
    }


def infer(client, body, *, discard_over_budget=False):
    started = time.monotonic()
    response, retries = client.request(body)
    (choice,) = response["choices"]
    usage = response["usage"]
    over_budget = usage["prompt_tokens"] + body["max_tokens"] > CONTEXT_BUDGET
    if over_budget and not discard_over_budget:
        raise ValueError("Window exceeded tokenizer budget")
    result = None
    finish = "context_budget" if over_budget else choice["finish_reason"]
    if finish == "stop":
        try:
            result = json.loads(choice["message"]["content"])
        except (json.JSONDecodeError, TypeError):
            finish = "invalid_json"
    return {
        "result": result,
        "tokens": usage,
        "finish": finish,
        "model": response["model"].replace(client.folder, "<folder>"),
        "retries": retries,
        "seconds": round(time.monotonic() - started, 3),
    }


def validated(data, blocks):
    records = []
    rejected = 0
    for collection, kind in (("characters", "character"), ("claims", "claim")):
        for item in data[collection]:
            refs = item["blocks"]
            if not refs or any(not 1 <= i <= len(blocks) for i in refs):
                rejected += 1
                continue
            evidence = sorted({tuple(blocks[i - 1].evidence()) for i in refs})
            if kind == "character":
                fields = {
                    "name": item["name"].strip(),
                    "aliases": [a.strip() for a in item["aliases"] if name_key(a)],
                }
                good = name_key(fields["name"])
            else:
                subject, predicate, obj = item["subject"].strip(), item["predicate"], item["object"]
                allowed = ONTOLOGY[predicate]
                good = (
                    name_key(subject)
                    and name_key(obj)
                    and (not allowed or obj in allowed)
                    and (predicate != "age" or (obj.isascii() and obj.isdecimal()))
                )
                fields = {"subject": subject, "predicate": predicate, "object": obj}
            if good:
                records.append({"kind": kind, **fields, "evidence": evidence})
            else:
                rejected += 1
    return records, rejected


def merge(records):
    """Merge repeated names and identical triples; keep alternative evidence bundles."""
    merged = {}
    for record in records:
        if record["kind"] == "character":
            key = ("character", name_key(record["name"]))
        else:
            key = (
                "claim",
                name_key(record["subject"]),
                record["predicate"],
                name_key(record["object"]),
            )
        if key not in merged:
            merged[key] = {k: v for k, v in record.items() if k != "evidence"}
            merged[key]["evidence_options"] = []
        current = merged[key]
        if record["kind"] == "character":
            current["aliases"] = sorted(set(current["aliases"]) | set(record["aliases"]))
        if record["evidence"] not in current["evidence_options"]:
            current["evidence_options"].append(record["evidence"])
    return list(merged.values())


def extraction_attempts(client, packs, cache, run_key, retry_truncated):
    def call(source, blocks):
        body = make_request(blocks, source)
        coordinates = [b.evidence() for b in blocks]
        content = json.dumps([MODEL, run_key, source, coordinates, body], ensure_ascii=False)
        request_hash = digest(content.encode())
        path = cache / f"{request_hash}.json"
        if path.exists():
            entry = read_json(path)
        else:
            entry = infer(client, body)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        return entry, request_hash, coordinates

    for source, blocks in packs:
        entry, request_hash, coordinates = call(source, blocks)
        yield source, blocks, entry, request_hash, coordinates, None
        if not retry_truncated or entry["finish"] != "length":
            continue
        if source == "epub":
            size = sum(len(block.text) for block in blocks)
            if size <= 1:
                continue
            smaller = windows(blocks, (size + 1) // 2, 0)
        else:
            if len(blocks) < 2:
                continue
            middle = len(blocks) // 2
            smaller = (blocks[:middle], blocks[middle:])
        for part in smaller:
            response, retry_hash, spans = call(source, part)
            yield source, part, response, retry_hash, spans, request_hash


def extract(client, packs, cache: Path, run_key, *, retry_truncated=False):
    cache.mkdir(parents=True, exist_ok=True)
    records, usage, manifest = [], defaultdict(int), []
    attempts = extraction_attempts(client, packs, cache, run_key, retry_truncated)
    for index, (source, blocks, entry, request_hash, coordinates, retry_of) in enumerate(
        attempts, 1
    ):
        tokens = entry["tokens"]
        usage["calls"] += 1
        usage["retries"] += entry["retries"]
        usage["inference_seconds"] += entry["seconds"]
        usage["cached_input_tokens"] += tokens.get("prompt_tokens_details", {}).get(
            "cached_tokens", 0
        )
        usage["reasoning_tokens"] += tokens.get("completion_tokens_details", {}).get(
            "reasoning_tokens", 0
        )
        for name in ("prompt_tokens", "completion_tokens"):
            usage[name] += tokens[name]
        usage["max_prompt_tokens"] = max(usage["max_prompt_tokens"], tokens["prompt_tokens"])
        if entry["result"] is None:
            usage[entry["finish"]] += 1
        else:
            validated_records, rejected = validated(entry["result"], blocks)
            records.extend(validated_records)
            usage["rejected"] += rejected
        manifest.append(
            {
                "source": source,
                "sha256_request": request_hash,
                "blocks": coordinates,
                "tokens": tokens,
                "finish": entry["finish"],
                "model": entry["model"],
                "seconds": entry["seconds"],
                "retries": entry["retries"],
            }
        )
        if retry_of is not None:
            manifest[-1]["retry_of"] = retry_of
        print(
            f"{run_key} #{index}: {tokens['prompt_tokens']}+{tokens['completion_tokens']}"
            f" {entry['finish']}",
            flush=True,
        )
    return merge(records), dict(usage), manifest
