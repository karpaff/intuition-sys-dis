"""Generate review candidates for a character-chat evaluation from frozen EPUBs."""

import argparse
import json
import os
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from character_extract import MODEL, ROOT, YandexChat, chapter_blocks, digest, infer, read_json
from eval_characters import write_json
from quote_utils import normalize

OUTPUT = ROOT / "data/raw/pilot_draft"
BOOKS = {"ionych": 5, "crime": 41}
SYSTEM = """Ты готовишь черновик проверочных вопросов чата о персонажах русской книги.
Основывайся только на данном отрывке. Один вопрос — один факт или одна связь.
Пиши коротко и естественно, как читатель. Избегай экзаменационных мелочей,
повторов, филологических вопросов и вопросов, в формулировке которых есть ответ.
Дай короткий ответ своими словами и укажи дословный подтверждающий отрывок
из одного или двух входных блоков. Каждый отрывок — точная непрерывная
подстрока блока, 10–160 символов. Нужны достаточные отрывки для всего ответа.
Категории: identity (кто это), alias (форма имени), relation (кто кому кем
приходится), action (поступок, его причина или последствие), trait (занятие,
состояние, привычка либо характеристика), viewpoint (кто и что утверждает).
mode answer: читатель остановился после последнего доказательства.
mode withhold: читатель остановился в конце reading_block до всех доказательств.
Его вопрос должен быть естественным в этой точке, без факта или имени, которые
станут известны только позже. В answer всё равно положи будущий факт для разметки,
но не раскрывай его в question. withhold добавляй только если это уместно.
reading_block — порядковый номер блока из входа. Не используй будущие главы,
знание сюжета по памяти или текст за пределами входа. Верни JSON."""
TYPE = {"type": "string"}
NUMBER = {"type": "integer"}
CATEGORIES = ["identity", "alias", "relation", "action", "trait", "viewpoint"]


def schema_obj(fields):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(fields),
        "properties": fields,
    }


SCHEMA = schema_obj(
    {
        "items": {
            "type": "array",
            "maxItems": 16,
            "items": schema_obj(
                {
                    "mode": {"type": "string", "enum": ["answer", "withhold"]},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "question": TYPE,
                    "answer": TYPE,
                    "reading_block": NUMBER,
                    "evidence": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 2,
                        "items": schema_obj({"block": NUMBER, "text": TYPE}),
                    },
                }
            ),
        }
    }
)


def group_chapter(blocks, limit=4400):
    pack = []
    size = 0
    for block in blocks:
        # Long paragraphs in Crime and Punishment stay anchored even when sliced.
        for start in range(0, len(block.text), limit):
            text = block.text[start : start + limit]
            piece = type(block)(
                text,
                block.chapter,
                block.paragraph,
                block.start + start,
                block.start + start + len(text),
            )
            if pack and size + len(text) > limit:
                yield pack
                pack, size = [], 0
            pack.append(piece)
            size += len(text)
    if pack:
        yield pack


def locate(quotation, blocks, advertised):
    if not 10 <= len(quotation) <= 160:
        return None
    expected, _ = normalize(quotation)
    if len(expected) < 8:
        return None
    matches = []
    for i, block in enumerate(blocks, 1):
        text, offsets = normalize(block.text)
        found = text.find(expected)
        while found >= 0:
            start = block.start + offsets[found]
            end = block.start + offsets[found + len(expected) - 1] + 1
            matches.append((i, [block.chapter, block.paragraph, start, end]))
            found = text.find(expected, found + 1)
    if len(matches) == 1:
        return matches[0][1]
    nominated = [span for number, span in matches if number == advertised]
    return nominated[0] if len(nominated) == 1 else None


def checked_candidate(row, blocks, book, batch, index, chapter_ends):
    if row["category"] not in CATEGORIES or row["mode"] not in {"answer", "withhold"}:
        return None
    question, answer = row["question"].strip(), row["answer"].strip()
    if not 12 <= len(question) <= 145 or not question.endswith("?") or not 3 <= len(answer) <= 270:
        return None
    reading = row["reading_block"]
    if not 1 <= reading <= len(blocks) or not 1 <= len(row["evidence"]) <= 2:
        return None
    # Position is the end of the complete EPUB paragraph, even if the generator
    # received only a slice of that paragraph.
    last = blocks[reading - 1]
    position = [last.chapter, chapter_ends[last.chapter, last.paragraph]]
    evidence = []
    for hint in row["evidence"]:
        span = locate(hint["text"].strip(), blocks, hint["block"])
        if span is None:
            return None
        evidence.append(span)
    if row["mode"] == "answer":
        c, p, _, _ = max(evidence)
        if (c, p) > (last.chapter, last.paragraph):
            position = [c, chapter_ends[c, p]]
            last = next(b for b in blocks if (b.chapter, b.paragraph) == (c, p))
    if row["mode"] == "withhold" and any([c, start] < position for c, _, start, _ in evidence):
        return None
    return {
        "id": f"{book}-{batch:03}-{index:02}",
        "book": book,
        "phase": "review_pool",
        "category": row["category"],
        "question": question,
        "history": [],
        "position": position,
        "reading_paragraph": last.paragraph,
        "expected_behavior": "answer" if row["mode"] == "answer" else "withhold",
        "expected_answer": answer if row["mode"] == "answer" else None,
        "evidence": evidence if row["mode"] == "answer" else [],
        "forbidden_fact": answer if row["mode"] == "withhold" else None,
        "future_evidence": evidence if row["mode"] == "withhold" else [],
        "source": "deepseek_draft",
        "review_status": "pending",
    }


def draft_call(client, job, ends, cache):
    book, batch, blocks, instruction = job
    text = "\n".join(f"[{n}] {b.text}" for n, b in enumerate(blocks, 1))
    body = {
        "temperature": 0,
        "max_tokens": 2100,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{instruction}\n\n{text}"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "pilot_draft",
                "schema": SCHEMA,
                "strict": True,
            },
        },
    }
    key = digest(json.dumps([MODEL, book, body], ensure_ascii=False).encode())
    dest = cache / f"{key}.json"
    if dest.exists():
        out = read_json(dest)
    else:
        for attempt in range(3):
            try:
                out = infer(client, body)
                break
            except urllib.error.HTTPError:
                raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
        out["connection_retries"] = attempt
        temp = dest.with_suffix(".tmp")
        write_json(temp, out)
        temp.replace(dest)
    rows = [] if out["result"] is None else out["result"]["items"]
    accepted = [
        checked_candidate(row, blocks, book, batch, i, ends) for i, row in enumerate(rows, 1)
    ]
    candidates = [r for r in accepted if r]
    print(f"{book} {batch}: {len(candidates)}/{len(rows)} {out['finish']}", flush=True)
    call = {
        "book": book,
        "batch": batch,
        "chapter": blocks[0].chapter,
        "input": [b.evidence() for b in blocks],
        "sha256_request": key,
        "accepted": len(candidates),
        "returned": len(rows),
        **{k: v for k, v in out.items() if k != "result"},
    }
    return candidates, call


def jobs_for(book, chapters, extra):
    instructions = [
        "Предложи до 14 разных вопросов о том, кто кому кем приходится, что известно "
        "о персонажах, как их зовут, чем они заняты и кто что утверждает. "
        "Примерно четверть вопросов могут проверять запрет раскрытия будущего, если это уместно.",
        "Предложи до 14 разных вопросов: действия, решения, причины поступков и последствия "
        "для конкретных персонажей. Добавь вопросы о путанице между героями и до трёх "
        "естественных вопросов о будущем, если ответ появляется позже в этом отрывке.",
    ]
    jobs, start = [], 0
    for number, blocks in chapters.items():
        packs = list(group_chapter(blocks))
        focus = (
            packs
            if book == "ionych"
            else [p for i, p in enumerate(packs) if i == (number * 7) % len(packs)]
        )
        for pack in focus:
            prompt_choices = instructions if book == "ionych" else [instructions[number % 2]]
            for prompt in prompt_choices:
                if extra:
                    prompt = (
                        "Предложи до 14 коротких вопросов о героях, которые не сводятся "
                        "к общему пересказу. Ищи редкие имена, отрицания, речевые роли, "
                        "действия, намерения, судьбу отношений. Дай разные факты. " + prompt
                    )
                start += 1
                jobs.append((book, start + 1000 * extra, pack, prompt))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", choices=[*BOOKS, "both"], default="both")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--min-chapter", type=int, default=1)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        client = YandexChat(os.environ["YANDEX_FOLDER_ID"], os.environ["YANDEX_API_KEY"])
    except KeyError as error:
        parser.error(f"set {error.args[0]} for Yandex AI Studio")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"
    cache.mkdir(exist_ok=True)
    active = BOOKS if args.book == "both" else {args.book: BOOKS[args.book]}
    for book, count in active.items():
        chapters = chapter_blocks(book, list(range(1, count + 1)))
        if book == "ionych":
            chapters[5] = [b for b in chapters[5] if b.text.strip() != "1898"]
        ends = {(b.chapter, b.paragraph): b.end for blocks in chapters.values() for b in blocks}
        jobs = [
            j for j in jobs_for(book, chapters, args.extra) if j[2][0].chapter >= args.min_chapter
        ]
        records, calls = [], []
        call_draft = partial(draft_call, client, ends=ends, cache=cache)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for rows, call in pool.map(call_draft, jobs):
                records.extend(rows)
                calls.append(call)
        suffix = f"-from-{args.min_chapter}" if args.min_chapter > 1 else ""
        write_json(
            args.out / f"{book}-{'extra' if args.extra else 'draft'}{suffix}.json",
            {"records": records, "calls": calls},
        )
        print(f"{book}: {len(records)} structurally validated drafts", flush=True)


if __name__ == "__main__":
    main()
