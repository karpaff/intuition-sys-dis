"""Retrieve verbatim evidence from already visible EPUB passages."""

import math
import re
from bisect import bisect_right
from collections import Counter
from itertools import groupby

from intuition.language import concepts, terms

SCENE_QUESTION = re.compile(
    r"^(?:а )?(?:"
    r"кто (?:это|этот|эта|перед ним|пришел|вошел)|"
    r"(?:что|как|где|куда|зачем|почему) (?:он|она|они|это|этот|эта|ему|ей|тот|та)\b"
    r")"
)
SCENE_REFERENCE = re.compile(
    r"\b(?:в эт(?:от раз|ой сцене|ом разговоре)|только что|после случившегося|"
    r"теперь|(?:в|из) этой комнат[ые]|(?:на|в) этот момент)\b"
)
AGE_EVIDENCE = re.compile(
    r"(?:\b(?:\d{1,3}|[а-яё]+(?:дцать|десят|сот|ь|и|а))\s+(?:лет|год(?:а|ов)?)\b|"
    r"\b[а-яё]+летн[а-яё]+\b)",
    re.IGNORECASE,
)
RELATION_ROLES = concepts(
    {
        "сын",
        "дочь",
        "отец",
        "мать",
        "мачеха",
        "падчерица",
        "сестра",
        "брат",
        "жена",
        "кузен",
        "врач",
        "приятель",
        "друг",
        "жених",
        "невеста",
        "лакей",
        "кучер",
    }
)
MIN_RECENT_RELEVANCE = -1.5
RECENT_REPLACEMENT_MARGIN = 1.0


def passage_text(excerpts):
    paragraphs = groupby(excerpts, key=lambda source: (source.chapter, source.paragraph))
    return "\n\n".join(" ".join(source.quote for source in group) for _, group in paragraphs)


class PassageIndex:
    def __init__(self, passages, rerank=None):
        self.rerank = rerank
        self.passages = sorted(passages, key=lambda source: (*source.position, source.start))
        self.positions = [source.position for source in self.passages]
        self.words = [concepts(terms(source.quote)) for source in self.passages]
        self.paragraphs = [(source.chapter, source.paragraph) for source in self.passages]
        counts = Counter(word for words in self.words for word in words)
        self.idf = {
            word: 1 + math.log((len(self.words) + 1) / (frequency + 1))
            for word, frequency in counts.items()
        }

    def retrieve(self, query, people, cutoff, *, age=False, relation=False, rank_question=None):
        end = len(self.passages) if cutoff is None else bisect_right(self.positions, cutoff)
        if not end:
            return []
        names = [
            concepts(
                terms(" ".join(form for alias in aliases for form in (alias.text, *alias.forms)))
            )
            for aliases in people
        ]
        names = [aliases for aliases in names if aliases]
        keywords = concepts(terms(query)) - set().union(*names)
        if age:
            keywords -= {"год", "лет", "возраст"}
        implicit_scene = bool(SCENE_QUESTION.search(query))
        scene_question = implicit_scene or bool(SCENE_REFERENCE.search(query))
        if not (keywords or implicit_scene or (age or relation) and names):
            return []

        chapter = self.passages[end - 1].chapter
        last_paragraph = self.passages[end - 1].paragraph
        weights = {word: min(self.idf.get(word, 0), 5.0) for word in keywords}
        ranked = []
        for index in range(end):
            words = self.words[index]
            source = self.passages[index]
            overlap = keywords & words
            distance = last_paragraph - source.paragraph if source.chapter == chapter else None
            near = cutoff is not None and distance is not None and distance <= 8
            earlier = self.words[index - 1] if index and self.adjacent(index - 1, index) else set()
            later = (
                self.words[index + 1]
                if index + 1 < end and self.adjacent(index, index + 1)
                else set()
            )
            context = words | earlier | later
            subjects = sum(bool(context & aliases) for aliases in names)
            if age and (
                not AGE_EVIDENCE.search(source.quote)
                or not (names or overlap or (near and implicit_scene))
                or names
                and not subjects
            ):
                continue
            relation_evidence = (
                relation and subjects == len(names) >= 2 and bool(context & RELATION_ROLES)
            )
            indirect = (context & keywords) - overlap
            if not (
                overlap
                or (near and (indirect or (implicit_scene and not keywords)))
                or age
                or relation_evidence
            ):
                continue
            if not near and names and not subjects and len(overlap) < 2 and not age:
                continue
            lexical = sum(weights[word] for word in overlap)
            neighborhood = sum(weights[word] for word in indirect)
            locality = (9 if scene_question else 7) / (1 + distance * 0.13) if near else 0.0
            score = lexical / (1 + len(words) / 145) + 0.55 * neighborhood
            score += 1.25 * subjects + locality
            if relation_evidence:
                score += 3
            ranked.append((score, index))
        if ranked:
            _, best = max(ranked)
            first, last = self.bounds(best, end)
        elif self.rerank and cutoff is not None and not age:
            return self.search_recent(query, end, chapter)
        else:
            return []
        excerpts = self.passages[first:last]
        if self.rerank and cutoff is not None and not age:
            return self.prefer_recent(rank_question or query, excerpts, end)
        return excerpts

    def prefer_recent(self, question, excerpts, end):
        latest = self.passages[end - 1]
        first = end - 1
        while first > max(0, end - 12):
            previous = self.passages[first - 1]
            if previous.chapter != latest.chapter or latest.paragraph - previous.paragraph >= 4:
                break
            first -= 1
        recent = self.passages[first:end]
        if recent == excerpts:
            return excerpts
        old_score, recent_score = self.rerank(
            question, [passage_text(excerpts), passage_text(recent)]
        )
        if recent_score >= max(MIN_RECENT_RELEVANCE, old_score + RECENT_REPLACEMENT_MARGIN):
            return recent
        return excerpts

    def search_recent(self, query, end, chapter):
        windows = list(
            dict.fromkeys(
                self.bounds(index, end)
                for index in range(end - 1, max(-1, end - 9), -3)
                if self.passages[index].chapter == chapter
            )
        )
        scores = self.rerank(
            query, [passage_text(self.passages[first:last]) for first, last in windows]
        )
        score, (first, last) = max(zip(scores, windows, strict=True))
        return self.passages[first:last] if score >= MIN_RECENT_RELEVANCE else []

    def bounds(self, best, end):
        first = best
        while first > max(0, best - 2) and self.adjacent(first - 1, first):
            first -= 1
        last = best + 1
        while last < min(end, best + 5) and self.adjacent(last - 1, last):
            last += 1
        return first, last

    def adjacent(self, left, right):
        chapter, paragraph = self.paragraphs[left]
        next_chapter, next_paragraph = self.paragraphs[right]
        return chapter == next_chapter and next_paragraph - paragraph <= 1
