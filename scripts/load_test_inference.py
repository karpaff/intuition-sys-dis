"""Measure a mixed inference workload over HTTP on localhost."""

import argparse
import json
import os
import platform
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.client import HTTPConnection, HTTPException
from importlib.metadata import PackageNotFoundError, version
from math import ceil
from pathlib import Path
from threading import Barrier
from time import perf_counter

HEADERS = {"Content-Type": "application/json"}


def workload(books):
    def scope(book, chapter):
        return {
            "book_id": book,
            "edition_sha256": books[book]["edition_sha256"],
            "position": {"chapter": chapter, "offset": books[book]["chapter_lengths"][chapter - 1]},
        }

    ionych = scope("ionych", 1)
    crime = scope("crime", 2)
    specs = [
        (
            "ask_person",
            "/v1/ask",
            {**ionych, "question": "Кто такой Старцев?"},
            {"status": "answered"},
        ),
        (
            "ask_relation",
            "/v1/ask",
            {**crime, "question": "Кем Соня приходится Мармеладову?"},
            {"status": "answered"},
        ),
        (
            "ask_before_reveal",
            "/v1/ask",
            {**ionych, "question": "Кто такой Ионыч?"},
            {"status": "insufficient_context", "facts": []},
        ),
        (
            "ask_followup",
            "/v1/ask",
            {
                **ionych,
                "question": "Кем Старцев ему приходится?",
                "dialog": [{"role": "user", "text": "Кто такой Туркин?"}],
            },
            {"status": "answered"},
        ),
        ("card_ionych", "/v1/characters/startsev", ionych, {"id": "startsev"}),
        ("card_crime", "/v1/characters/sonya", crime, {"id": "sonya"}),
        ("graph_ionych", "/v1/graph", ionych, {}),
        ("graph_crime", "/v1/graph", crime, {}),
    ]
    return [(key, path, json.dumps(body).encode(), expected) for key, path, body, expected in specs]


def request(connection, case):
    key, path, body, expected = case
    start = perf_counter()
    try:
        connection.request("POST", path, body, HEADERS)
        response = connection.getresponse()
        payload = response.read()
        elapsed = perf_counter() - start
        if response.status != 200:
            return key, elapsed, f"http_{response.status}"
        data = json.loads(payload)
        schema_ok = all(data.get(field) == value for field, value in expected.items())
        if key.startswith("graph"):
            schema_ok = bool(data.get("nodes")) and bool(data.get("edges"))
        return key, elapsed, "ok" if schema_ok else "unexpected_response"
    except (OSError, HTTPException, ValueError):
        connection.close()
        return key, perf_counter() - start, "transport_or_json_error"


def round_trip(port, scenarios, concurrency, count):
    start_barrier = Barrier(concurrency + 1)

    def worker(index):
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            start_barrier.wait()
            return [
                request(connection, scenarios[i % len(scenarios)])
                for i in range(index, count, concurrency)
            ]
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, i) for i in range(concurrency)]
        start = perf_counter()
        start_barrier.wait()
        samples = [sample for future in futures for sample in future.result()]
        duration = perf_counter() - start
    return duration, samples


def summary(samples):
    ordered = sorted(elapsed for _, elapsed, _ in samples)
    counts = Counter(status for _, _, status in samples)
    return {
        "requests": len(samples),
        "successful": counts.pop("ok", 0),
        "errors": dict(counts),
        "over_5s": sum(elapsed > 5 for elapsed in ordered),
        **{
            f"p{p}_ms": round(ordered[ceil(len(ordered) * p / 100) - 1] * 1000, 3)
            for p in (50, 95, 99)
        },
    }


def measure(port, scenarios, concurrency, count, repeats):
    trials = [round_trip(port, scenarios, concurrency, count) for _ in range(repeats)]
    samples = [sample for _, rows in trials for sample in rows]
    return {
        "concurrency": concurrency,
        **summary(samples),
        "requests_per_second": round(len(samples) / sum(duration for duration, _ in trials), 2),
        "runs": [
            {
                "seconds": round(duration, 3),
                "requests_per_second": round(count / duration, 2),
                **summary(rows),
            }
            for duration, rows in trials
        ],
        "scenarios": {
            key: summary([sample for sample in samples if sample[0] == key])
            for key, *_ in scenarios
        },
    }


def package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--requests", type=int, default=1600, help="Requests per run")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.concurrency) < 1 or args.requests < max(8, *args.concurrency) or args.rounds < 1:
        parser.error("use positive concurrency and rounds and enough requests for all scenarios")

    connection = HTTPConnection("127.0.0.1", args.port, timeout=5)
    try:
        connection.request("GET", "/v1/books")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Catalog unavailable: HTTP {response.status}")
        books = {entry["id"]: entry for entry in json.loads(response.read())["books"]}
    finally:
        connection.close()
    scenarios = workload(books)
    _, warmup = round_trip(args.port, scenarios, 4, 64)
    if any(status != "ok" for _, _, status in warmup):
        raise ValueError(f"Invalid warmup results: {summary(warmup)}")
    report = {
        "started_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "client_environment": {
            name: package_version(name) for name in ("fastapi", "uvicorn", "starlette", "pydantic")
        },
        "requests_per_round": args.requests,
        "warmup_requests": len(warmup),
        "levels": [
            measure(args.port, scenarios, value, args.requests, args.rounds)
            for value in args.concurrency
        ],
    }
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    if any(row["errors"] for row in report["levels"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
