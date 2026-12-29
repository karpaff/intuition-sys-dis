"""Local HTTP entry points for the Characters inference service."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import environ
from pathlib import Path
from typing import Literal

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from intuition.catalog import SHA256, Catalog, project
from intuition.inference import about, label, predict, serialize_fact
from intuition.reranker import LocalReranker
from intuition.retrieval import PassageIndex

DEFAULT_CATALOG = Path(__file__).resolve().parents[2] / "data/inference/catalog.json"
FULL_CATALOG = DEFAULT_CATALOG.parents[1] / "raw/catalog.full.json.gz"


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Position(Input):
    chapter: int = Field(ge=1)
    offset: int = Field(ge=0)


class Scope(Input):
    book_id: str = Field(min_length=1, max_length=64)
    edition_sha256: str = Field(pattern=SHA256)
    position: Position
    antispoiler: bool = True


class Turn(Input):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=1000)


class Ask(Scope):
    question: str = Field(min_length=1, max_length=500)
    dialog: list[Turn] = Field(default_factory=list, max_length=6)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    default = FULL_CATALOG if FULL_CATALOG.is_file() else DEFAULT_CATALOG
    app.state.catalog = Catalog.load(Path(environ.get("INTUITION_CATALOG", str(default))))
    reranker_dir = environ.get("INTUITION_RERANKER")
    rerank = LocalReranker(Path(reranker_dir).resolve(strict=True)) if reranker_dir else None
    app.state.passage_indexes = {
        key: PassageIndex(book.passages, rerank) for key, book in app.state.catalog.books.items()
    }
    # Each process has one shared model and tokenizer.
    app.state.predict_limiter = CapacityLimiter(1)
    yield


app = FastAPI(title="Интуиция · Персонажи", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError):
    # No question or dialog content in validation responses.
    return JSONResponse(
        status_code=422,
        content={
            "detail": [{"loc": issue["loc"], "type": issue["type"]} for issue in error.errors()]
        },
    )


def visible_book(request: Request, scope: Scope):
    book = request.app.state.catalog.books.get(scope.book_id)
    if book is None:
        raise HTTPException(404, "book_not_found")
    if scope.edition_sha256 != book.edition_sha256:
        raise HTTPException(409, "edition_mismatch")
    chapter, offset = scope.position.chapter, scope.position.offset
    if chapter > len(book.chapters) or offset > book.chapters[chapter - 1]:
        raise HTTPException(422, "invalid_reading_position")
    return book, *project(book, reveal_cutoff(scope))


def reveal_cutoff(scope: Scope):
    return (scope.position.chapter, scope.position.offset) if scope.antispoiler else None


@app.get("/healthz")
async def health():
    return {"status": "ok"}


@app.get("/readyz")
async def ready(request: Request):
    return {"status": "ready", "books": len(request.app.state.catalog.books)}


@app.get("/v1/books")
async def books(request: Request):
    return {
        "books": [
            {
                "id": key,
                "title": book.title,
                "edition_sha256": book.edition_sha256,
                "chapter_lengths": book.chapters,
            }
            for key, book in request.app.state.catalog.books.items()
        ]
    }


@app.post("/v1/ask")
async def ask(request: Request, query: Ask):
    book, people, facts = visible_book(request, query)
    return await to_thread.run_sync(
        predict,
        query.question,
        query.dialog,
        people,
        facts,
        request.app.state.passage_indexes[query.book_id],
        reveal_cutoff(query),
        book.sources,
        limiter=request.app.state.predict_limiter,
    )


@app.post("/v1/characters/{character_id}")
async def character(request: Request, character_id: str, scope: Scope):
    book, people, facts = visible_book(request, scope)
    if character_id not in people:
        raise HTTPException(404, "character_not_found")
    return {
        **label(character_id, people),
        "names": [
            {"name": name.text, "source": book.sources[name.source]}
            for name in people[character_id]
        ],
        "facts": [serialize_fact(item) for item in facts if about(item[0], character_id)],
    }


@app.post("/v1/graph")
async def graph(request: Request, scope: Scope):
    _, people, facts = visible_book(request, scope)
    return {
        "nodes": [label(person, people) for person in people],
        "edges": [
            serialize_fact(item)
            for item in facts
            if item[0].kind == "relation" and not item[0].extractive
        ],
    }
