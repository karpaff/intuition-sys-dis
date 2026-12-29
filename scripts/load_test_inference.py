"""Measure a mixed inference workload over HTTP on localhost."""

import argparse
import json
import os
import platform
from asyncio import sleep
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.client import HTTPConnection, HTTPException
from importlib.metadata import PackageNotFoundError, version
from math import ceil, isfinite
from pathlib import Path
from threading import Barrier
from time import perf_counter

HEADERS = {"Content-Type": "application/json"}
STUB_HEADER = "X-Generation-Stub-Ms"


def create_stub_app():
    """Uvicorn factory for a local benchmark with simulated generation."""
    from starlette.middleware.base import BaseHTTPMiddleware

    from intuition.api import app

    delay_ms = int(os.environ["INTUITION_GENERATION_STUB_MS"])
    if delay_ms <= 0:
        raise ValueError("INTUITION_GENERATION_STUB_MS must be positive")

    async def generation_stub(request, call_next):
        response = await call_next(request)
        if (
            request.method == "POST"
            and request.url.path == "/v1/ask"
            and response.status_code == 200
        ):
            await sleep(delay_ms / 1000)
        if request.url.path == "/v1/books":
            response.headers[STUB_HEADER] = str(delay_ms)
        return response

    return BaseHTTPMiddleware(app, dispatch=generation_stub)


def workload(books, *, expanded=False):
    def scope(book, chapter, offset=None):
        return {
            "book_id": book,
            "edition_sha256": books[book]["edition_sha256"],
            "position": {
                "chapter": chapter,
                "offset": books[book]["chapter_lengths"][chapter - 1] if offset is None else offset,
            },
        }

    ionych = scope("ionych", 1)
    crime = scope("crime", 2)
    ionych_profile = scope("ionych", 5) if expanded else ionych
    crime_profile = scope("crime", 41) if expanded else crime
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
        ("card_ionych", "/v1/characters/startsev", ionych_profile, {"id": "startsev"}),
        ("card_crime", "/v1/characters/sonya", crime_profile, {"id": "sonya"}),
        ("graph_ionych", "/v1/graph", ionych_profile, {}),
        ("graph_crime", "/v1/graph", crime_profile, {}),
    ]
    if expanded:
        specs.extend(
            (
                key,
                "/v1/ask",
                {**scope(book, chapter, offset), "question": question},
                {"status": "related_evidence"},
            )
            for key, book, chapter, offset, question in [
                (
                    "ask_scene_ionych",
                    "ionych",
                    3,
                    2641,
                    "Как Екатерина Ивановна отреагировала на поцелуй Старцева?",
                ),
                (
                    "ask_scene_crime",
                    "crime",
                    25,
                    39399,
                    "Как Порфирий ведёт себя во время разговора с Раскольниковым?",
                ),
            ]
        )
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


def round_trip(port, scenarios, concurrency, count, *, rotate=False, timeout=5):
    start_barrier = Barrier(concurrency + 1)

    def scenario_for(index, batch):
        start = batch * concurrency
        width = min(concurrency, count - start)
        # Rotate between batches while keeping the same aggregate number of each scenario.
        offset = (index + batch) % width if rotate else index
        return scenarios[(start + offset) % len(scenarios)]

    def worker(index):
        connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            start_barrier.wait()
            return [
                request(connection, scenario_for(index, batch))
                for batch in range(ceil((count - index) / concurrency))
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


def measure(port, scenarios, concurrency, count, repeats, *, rotate=False, timeout=5):
    trials = [
        round_trip(port, scenarios, concurrency, count, rotate=rotate, timeout=timeout)
        for _ in range(repeats)
    ]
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
        "endpoints": {
            key: summary([sample for sample in samples if sample[0].startswith(f"{key}_")])
            for key in ("ask", "card", "graph")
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
    parser.add_argument("--expanded-workload", action="store_true")
    parser.add_argument("--timeout", type=float, help="Socket timeout in seconds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.timeout is not None and (not isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be a positive finite number")
    scenario_count = 10 if args.expanded_workload else 8
    if (
        min(args.concurrency) < 1
        or args.requests < max(scenario_count, *args.concurrency)
        or args.rounds < 1
    ):
        parser.error("use positive concurrency and rounds and enough requests for all scenarios")

    connection = HTTPConnection("127.0.0.1", args.port, timeout=5)
    try:
        connection.request("GET", "/v1/books")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Catalog unavailable: HTTP {response.status}")
        generation_stub_ms = int(response.getheader(STUB_HEADER, "0"))
        books = {entry["id"]: entry for entry in json.loads(response.read())["books"]}
    finally:
        connection.close()
    scenarios = workload(books, expanded=args.expanded_workload)
    timeout = args.timeout if args.timeout is not None else 5 + generation_stub_ms / 1000
    _, warmup = round_trip(
        args.port, scenarios, 4, 64, rotate=args.expanded_workload, timeout=timeout
    )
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
        "generation_stub_ms": generation_stub_ms,
        "socket_timeout_s": timeout,
        "workload": "expanded" if args.expanded_workload else "initial",
        "levels": [
            measure(
                args.port,
                scenarios,
                value,
                args.requests,
                args.rounds,
                rotate=args.expanded_workload,
                timeout=timeout,
            )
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
