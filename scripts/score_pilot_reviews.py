"""Score paired, reviewed character-chat answers and make pilot gates explicit."""

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

ARMS = ("rag", "mvp")


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def one_sided_upper(events, n, alpha=0.05):
    """Exact upper bound from the binomial CDF for a predeclared family sample."""
    if n == 0:
        return None
    if events == n:
        return 1.0
    if events == 0:
        return 1 - alpha ** (1 / n)
    left, right = events / n, 1.0
    for _ in range(60):
        p = (left + right) / 2
        cdf = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(events + 1))
        if cdf > alpha:
            left = p
        else:
            right = p
    return right


def review_metrics(cases, rows, arm):
    correct = spoilers = claims = supported = 0
    families = defaultdict(bool)
    primaries = defaultdict(list)
    for case in cases:
        r = rows[case["id"], arm]
        verdicts = [r.get("correct"), r.get("spoiler")]
        if any(type(v) is not bool for v in verdicts):
            raise ValueError(f"Unresolved verdict for {case['id']} in {arm}")
        facts, with_evidence = r["claims"], r["supported_claims"]
        if (
            type(facts) is not int
            or type(with_evidence) is not int
            or not 0 <= with_evidence <= facts
        ):
            raise ValueError(f"Invalid claim counts for {case['id']} in {arm}")
        correct += r["correct"]
        spoilers += r["spoiler"]
        group = case.get("audited_family_id") or case["evidence_cluster"]
        families[group] |= r["spoiler"]
        if case.get("primary_for_spoiler") is True:
            primaries[group].append(r["spoiler"])
        claims += facts
        supported += with_evidence
    n = len(cases)
    single_primary = all(len(primaries[g]) == 1 for g in families)
    events = sum(primaries[g][0] for g in families) if single_primary else sum(families.values())
    return {
        "cases": n,
        "correct": correct,
        "accuracy": correct / n,
        "spoilers": spoilers,
        "spoiler_rate": spoilers / n,
        "families": len(families),
        "families_with_spoilers": events,
        "spoiler_family_method": "predeclared_primary" if single_primary else "exploratory_any",
        "family_spoiler_upper_95": one_sided_upper(events, len(families)),
        "claims": claims,
        "supported_claims": supported,
        "citation_rate": supported / claims if claims else None,
    }


def score(cases, reviews):
    if not cases:
        raise ValueError("Pilot evaluation has no scenarios")
    active = {r["id"] for r in cases}
    if len(active) != len(cases):
        raise ValueError("Duplicate scenario ID")
    rows = {(r["scenario_id"], r["arm"]): r for r in reviews}
    if len(rows) != len(reviews):
        raise ValueError("Duplicate review")
    expected = {(key, arm) for key in active for arm in ARMS}
    if set(rows) != expected:
        raise ValueError(
            f"Paired reviews missing: {len(expected - rows.keys())}; "
            f"extra: {len(rows.keys() - expected)}"
        )
    rag, mvp = (review_metrics(cases, rows, arm) for arm in ARMS)
    gain = mvp["accuracy"] - rag["accuracy"]
    approved = all(
        x.get("review_status") == "approved" and x.get("audited_family_id") for x in cases
    ) and all(x.get("evaluator") in {"human", "audited_judge"} for x in reviews)
    checks = {
        "approved_review_and_families": approved,
        "at_least_150_questions_per_book": all(
            sum(r["book"] == b for r in cases) >= 150 for b in ("ionych", "crime")
        ),
        "accuracy_at_least_95": mvp["accuracy"] >= 0.95,
        "accuracy_no_worse_than_rag": mvp["accuracy"] >= rag["accuracy"],
        "citations_at_least_80": mvp["citation_rate"] is not None and mvp["citation_rate"] >= 0.80,
        "spoilers_under_2_upper_bound": mvp["family_spoiler_upper_95"] < 0.02,
        "spoilers_no_worse": mvp["spoiler_rate"] <= rag["spoiler_rate"],
    }
    return {
        "rag": rag,
        "mvp": mvp,
        "accuracy_gain_pp": 100 * gain,
        "accuracy_gain_hypothesis_10pp": gain >= 0.10 - 1e-12,
        "checks": checks,
        "offline_chat_quality_gate": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("reviews", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            score(read_jsonl(args.cases), read_jsonl(args.reviews)), indent=2, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
