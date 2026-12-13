"""The immutable snapshot shared by chat, character cards and the graph."""

import gzip
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Kind = Literal["identity", "trait", "occupation", "age", "event", "relation"]
SHA256 = r"^[0-9a-f]{64}$"


class Source(BaseModel):
    chapter: int = Field(ge=1)
    paragraph: int = Field(ge=1)
    start: int = Field(ge=0)
    end: int
    reveal_offset: int
    quote: str = Field(min_length=1)

    @property
    def position(self) -> tuple[int, int]:
        return self.chapter, self.reveal_offset


class Name(BaseModel):
    text: str = Field(min_length=1)
    forms: list[str] = Field(default_factory=list)
    source: str
    nickname: Literal["household", "general"] | None = None


class Fact(BaseModel):
    id: str
    kind: Kind
    subject: str
    target: str | None = None
    predicate: str | None = Field(default=None, pattern=r"^[a-z][a-z_]+$")
    text: str = Field(min_length=1)
    evidence: list[list[str]] = Field(min_length=1)
    topics: list[str] = Field(default_factory=list)
    facet: str | None = Field(default=None, pattern=r"^[a-z][a-z_]+$")
    extractive: bool = False


class Book(BaseModel):
    title: str
    edition_sha256: str = Field(pattern=SHA256)
    chapters: list[int] = Field(min_length=1)
    sources: dict[str, Source]
    people: dict[str, list[Name]]
    facts: list[Fact]
    passages: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify_snapshot(self):
        if min(self.chapters) <= 0:
            raise ValueError("chapter lengths must be positive")
        for source in (*self.sources.values(), *self.passages):
            if source.chapter > len(self.chapters) or not (
                0
                <= source.start
                < source.end
                <= source.reveal_offset
                <= self.chapters[source.chapter - 1]
                and source.end - source.start == len(source.quote)
            ):
                raise ValueError(f"invalid source span: {source.chapter}:{source.start}")
        for person, names in self.people.items():
            if not names or any(name.source not in self.sources for name in names):
                raise ValueError(f"missing name evidence: {person}")
        if len({fact.id for fact in self.facts}) != len(self.facts):
            raise ValueError("duplicate fact IDs")
        for fact in self.facts:
            is_relation = fact.kind == "relation"
            if (
                fact.subject not in self.people
                or is_relation != (fact.target is not None)
                or (fact.predicate is not None and not is_relation)
                or (is_relation and (fact.target not in self.people or fact.target == fact.subject))
                or any(
                    not bundle or not set(bundle) <= self.sources.keys() for bundle in fact.evidence
                )
            ):
                raise ValueError(f"invalid fact: {fact.id}")
        return self


class Catalog(BaseModel):
    schema_version: Literal[1]
    books: dict[str, Book] = Field(min_length=1)

    @classmethod
    def load(cls, path: Path):
        data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        return cls.model_validate_json(data)


def project(book: Book, cutoff: tuple[int, int] | None):
    visible = {
        ref: source
        for ref, source in book.sources.items()
        if cutoff is None or source.position <= cutoff
    }
    people = {
        person: names
        for person, aliases in book.people.items()
        if (names := [name for name in aliases if name.source in visible])
    }
    facts = []
    for fact in book.facts:
        if fact.subject not in people or (fact.target is not None and fact.target not in people):
            continue
        bundle = next((refs for refs in fact.evidence if set(refs) <= visible.keys()), None)
        if bundle is not None:
            facts.append((fact, [visible[ref] for ref in bundle]))
    return people, facts
