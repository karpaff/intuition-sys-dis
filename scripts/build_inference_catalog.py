"""Bind demonstration annotations to exact coordinates in the frozen EPUB."""

import json

from character_extract import EDA, ROOT, chapter_blocks

DATA = ROOT / "data/inference"


def bind_source(chapters, reference):
    chapter, paragraph, quote = reference
    block = chapters[chapter][paragraph - 1]
    if block.text.count(quote) != 1:
        raise ValueError(f"Expected one occurrence of {quote!r} at {chapter}.{paragraph}")
    start = block.start + block.text.index(quote)
    return {
        "chapter": chapter,
        "paragraph": paragraph,
        "start": start,
        "end": start + len(quote),
        "reveal_offset": block.end,
        "quote": quote,
    }


def build():
    source_meta = json.loads((EDA / "sources.json").read_text(encoding="utf-8"))
    chapter_meta = json.loads((EDA / "chapters.json").read_text(encoding="utf-8"))
    annotations = json.loads((DATA / "annotations.json").read_text(encoding="utf-8"))
    books = {}
    for book in source_meta:
        key = book["book"]
        seed = annotations[key]
        refs = seed["sources"]
        chapters = chapter_blocks(key, {ref[0] for ref in refs.values()})
        books[key] = {
            "title": book["title"],
            "edition_sha256": book["sha256_epub"],
            "chapters": [row["characters"] for row in chapter_meta if row["book"] == key],
            "sources": {ref: bind_source(chapters, value) for ref, value in refs.items()},
            "people": seed["people"],
            "facts": seed["facts"],
        }
    return {"schema_version": 1, "books": books}


if __name__ == "__main__":
    (DATA / "catalog.json").write_text(
        json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
