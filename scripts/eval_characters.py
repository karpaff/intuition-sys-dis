"""Select window settings on Ionych and evaluate offline extraction on Crime."""

import argparse
import json
import os
import time
from itertools import combinations
from pathlib import Path

from character_extract import (
    CONTEXT_BUDGET,
    MAX_OUTPUT,
    MODEL,
    RELATIONS,
    ROOT,
    YandexChat,
    chapter_blocks,
    digest,
    extract,
    name_key,
    read_json,
    website_windows,
    windows,
)

GOLD = ROOT / "data/eval/extraction.json"
HOLDOUT_GOLD = ROOT / "data/eval/extraction_holdout.json"
DEFAULT_OUT = ROOT / "data/raw/extraction"
CONFIGS = {"epub_3000": (3000, 1), "epub_6000": (6000, 1)}
SYMMETRIC = {"sibling_of", "spouse_of"}


def load_gold(split):
    if split == "holdout":
        return read_json(HOLDOUT_GOLD), HOLDOUT_GOLD
    return read_json(GOLD)["splits"][split], GOLD


def alias_key(name):
    return " ".join(sorted(name_key(name).split()))


def claim_key(subject, predicate, obj):
    if predicate in SYMMETRIC:
        subject, obj = sorted([subject, obj])
    return subject, predicate, obj


def scores(tp, predicted, expected):
    p = tp / predicted if predicted else None
    r = tp / expected if expected else None
    f1 = 2 * tp / (predicted + expected) if predicted + expected else None
    return {
        "tp": tp,
        "predicted": predicted,
        "expected": expected,
        "precision": p,
        "recall": r,
        "f1": f1,
    }


def score(records, gold):
    aliases = {}
    for person, names in gold["characters"].items():
        for name in names:
            key = alias_key(name)
            if aliases.setdefault(key, person) != person:
                raise ValueError(f"Ambiguous evaluation alias: {name}")

    def resolve(name):
        return aliases.get(alias_key(name))

    expected = {claim_key(s, p, o): refs for s, p, o, refs in gold["claims"]}
    gold_pairs = {
        tuple(sorted(map(alias_key, pair)))
        for names in gold["observed_aliases"]
        for pair in combinations(names, 2)
    }
    predicted_pairs = set()
    first_positions = {}
    people = set()
    extras = []
    missing = {}
    inspected = []
    correct = {"fact": set(), "relation": set()}
    supported = {"fact": set(), "relation": set()}
    counts = {"character": 0, "fact": 0, "relation": 0}
    for record in records:
        if record["kind"] == "character":
            counts["character"] += 1
            names = sorted({alias_key(n) for n in [record["name"], *record["aliases"]]})
            predicted_pairs.update(combinations(names, 2))
            # Other generated aliases cannot rescue an invented canonical identity.
            key = resolve(record["name"])
            if key and key not in people:
                people.add(key)
            else:
                extras.append({"name": record["name"], "mapped_to": key})
            continue

        pred = record["predicate"]
        kind = "relation" if pred in RELATIONS else "fact"
        counts[kind] += 1
        subject = resolve(record["subject"])
        obj = resolve(record["object"]) if kind == "relation" else record["object"]
        key = claim_key(subject, pred, obj) if subject and obj else None
        refs = expected.get(key)
        good = bool(refs and key not in correct[kind])
        cited = False
        bundles = [{tuple(span[:2]) for span in spans} for spans in record["evidence_options"]]
        if refs and kind == "fact":
            first_positions.setdefault(key, []).extend(map(max, bundles))
        if good:
            correct[kind].add(key)
            cited = any({tuple(r) for r in group} <= bundle for group in refs for bundle in bundles)
            if cited:
                supported[kind].add(key)
        inspected.append(
            {
                "kind": kind,
                "prediction": [record["subject"], pred, record["object"]],
                "ids": key,
                "matched": good,
                "supported_paragraphs": cited,
                "evidence_options": record["evidence_options"],
            }
        )

    missing["characters"] = sorted(set(gold["characters"]) - people)
    missing["claims"] = sorted(set(expected) - correct["fact"] - correct["relation"])
    metrics = {"characters": scores(len(people), counts["character"], len(gold["characters"]))}
    for kind in ("fact", "relation"):
        total = sum((p in RELATIONS) == (kind == "relation") for _, p, _ in expected)
        metrics[kind] = scores(len(correct[kind]), counts[kind], total)
    matched = sum(map(len, correct.values()))
    gold_supported = sum(map(len, supported.values()))
    metrics["citation"] = {
        "supported": gold_supported,
        "matched": matched,
        "fraction_of_matched": gold_supported / matched if matched else None,
        "fraction_of_all_claims": gold_supported / sum(counts[k] for k in correct)
        if any(counts[k] for k in correct)
        else None,
    }
    metrics["alias_pairs"] = scores(
        len(gold_pairs & predicted_pairs), len(predicted_pairs), len(gold_pairs)
    )
    position_counts = {"early": 0, "exact": 0, "one_paragraph_late": 0, "late": 0, "missing": 0}
    positions = []
    for key, refs in expected.items():
        if key[1] in RELATIONS:
            continue
        reference = min(max(map(tuple, group)) for group in refs)
        predicted = min(first_positions[key]) if key in first_positions else None
        if predicted is None:
            status = "missing"
        elif predicted < reference:
            status = "early"
        elif predicted == reference:
            status = "exact"
        elif predicted == (reference[0], reference[1] + 1):
            status = "one_paragraph_late"
        else:
            status = "late"
        position_counts[status] += 1
        positions.append(
            {"claim": key, "reference": reference, "prediction": predicted, "status": status}
        )
    metrics["reveal_paragraph"] = position_counts
    return metrics, {
        "missing": missing,
        "extra_characters": extras,
        "claims": inspected,
        "reveal_paragraph": positions,
    }


def run(client, key, gold, out, model_key, *, retry_truncated=False):
    chapters = chapter_blocks(gold["book"], gold["chapters"])
    for s, p, o, refs in gold["claims"]:
        if s not in gold["characters"] or (p in RELATIONS and o not in gold["characters"]):
            raise ValueError(f"Unknown gold character: {(s, p, o)}")
        if not refs or any(not 1 <= n <= len(chapters[c]) for group in refs for c, n in group):
            raise ValueError(f"Invalid gold evidence: {(s, p, o)}")
    started = time.monotonic()
    if key == "website":
        packs = website_windows(gold["book"], chapters)
    else:
        limit, overlap = CONFIGS[key]
        packs = (
            ("epub", pack)
            for chapter in chapters.values()
            for pack in windows(chapter, limit, overlap)
        )
    records, usage, manifest = extract(
        client, packs, out / "cache", f"{model_key}:{key}", retry_truncated=retry_truncated
    )
    if not manifest:
        raise ValueError(f"No inputs for {key}")
    metrics, errors = score(records, gold)
    return {
        "metrics": metrics,
        "usage": usage,
        "wall_seconds": round(time.monotonic() - started, 2),
        "manifest": manifest,
        "errors": errors,
        "predictions": records,
    }


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test", "holdout"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        client = YandexChat(os.environ["YANDEX_FOLDER_ID"], os.environ["YANDEX_API_KEY"])
    except KeyError as error:
        parser.error(f"set the {error.args[0]} environment variable for Yandex AI Studio")
    gold, gold_path = load_gold(args.split)
    config = {
        "provider": "yandex_openai",
        "model": MODEL,
        "gold_sha256": digest(gold_path.read_bytes()),
        "implementation_sha256": digest(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("character_extract.py").read_bytes()
        ),
        "context_budget": CONTEXT_BUDGET,
        "max_output_tokens": MAX_OUTPUT,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    decision_path = args.out / "selection.json"

    if args.split == "dev":
        configs = ["website", *CONFIGS]
    elif args.split == "holdout":
        configs = ["website", "epub_6000"]
        config["retry_truncated"] = True
    else:
        decision = read_json(decision_path)
        if decision["configuration"] != config:
            raise ValueError("Test requires exactly the frozen development configuration")
        configs = ["website", decision["selected"]]
    key = f"{MODEL}:{config['implementation_sha256'][:12]}"
    results = {
        k: run(client, k, gold, args.out, key, retry_truncated=args.split == "holdout")
        for k in configs
    }
    model_versions = {call["model"] for run in results.values() for call in run["manifest"]}
    if len(model_versions) != 1:
        raise ValueError("Provider switched model versions during the run")
    (version,) = model_versions
    if args.split == "test" and decision["response_model"] != version:
        raise ValueError("Provider response model differs from the development run")
    if args.split == "dev":

        def order(k):
            result = results[k]
            metrics = result["metrics"]
            macro_f1 = sum(metrics[m]["f1"] for m in ("characters", "fact", "relation")) / 3
            return macro_f1, -result["usage"]["prompt_tokens"]

        write_json(
            decision_path,
            {
                "configuration": config,
                "selected": max(CONFIGS, key=order),
                "response_model": version,
            },
        )
    write_json(
        args.out / f"{args.split}.json",
        {
            "split": args.split,
            "book": gold["book"],
            "chapters": gold["chapters"],
            "configuration": config,
            "response_model": version,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
