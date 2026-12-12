"""Retrieve verbatim evidence from already visible EPUB passages."""

import math
import re
from bisect import bisect_right
from collections import Counter

from intuition.language import concepts, terms

SCENE_QUESTION = re.compile(
    r"^(?:а )?(?:"
    r"кто (?:это|этот|эта|перед ним|пришел|вошел)|"
    r"(?:что|как|где|куда|зачем|почему) (?:он|она|они|это|этот|эта|ему|ей|тот|та)\b"
    r")"
)
AGE_EVIDENCE = re.compile(
    r"(?:\b(?:\d{1,3}|[а-яё]+(?:дцать|десят|сот|ь|и|а))\s+(?:лет|год(?:а|ов)?)\b|"
    r"\b[а-яё]+летн[а-яё]+\b)",
    re.IGNORECASE,
)
KINSHIP = concepts(
    {"сын", "дочь", "отец", "мать", "мачеха", "падчерица", "сестра", "брат", "жена", "кузен"}
)


class PassageIndex:
    def __init__(self, passages):
        self.passages = sorted(passages, key=lambda source: (*source.position, source.start))
        self.positions = [source.position for source in self.passages]
        self.words = [concepts(terms(source.quote)) for source in self.passages]
        counts = Counter(word for words in self.words for word in words)
        self.idf = {
            word: 1 + math.log((len(self.words) + 1) / (frequency + 1))
            for word, frequency in counts.items()
        }

    def retrieve(self, query, people, cutoff, *, age=False, relation=False):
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
        local_question = bool(SCENE_QUESTION.search(query))
        if not (keywords or local_question or (age or relation) and names):
            return []

        chapter = self.passages[end - 1].chapter
        last_paragraph = self.passages[end - 1].paragraph
        ranked = []
        for index in range(end):
            words = self.words[index]
            source = self.passages[index]
            overlap = keywords & words
            subjects = sum(bool(words & aliases) for aliases in names)
            distance = last_paragraph - source.paragraph if source.chapter == chapter else None
            near = distance is not None and distance <= 5
            if age and (
                not AGE_EVIDENCE.search(source.quote)
                or not (names or overlap or (near and local_question))
                or names
                and not any(
                    self.words[neighbor] & names[0]
                    for neighbor in range(max(0, index - 1), min(end, index + 2))
                    if self.passages[neighbor].chapter == source.chapter
                )
            ):
                continue
            relation_evidence = relation and subjects == len(names) >= 2 and bool(words & KINSHIP)
            if not (
                overlap or (near and local_question and not keywords) or age or relation_evidence
            ):
                continue
            if not near and names and not subjects and len(overlap) < 2 and not age:
                continue
            lexical = sum(min(self.idf[word], 5.0) for word in overlap)
            # Narrative questions often refer to the ongoing scene. Outside it,
            # the ranking depends on the words and the named characters.
            locality = 4.5 / (1 + distance * 0.18) if near else 0.0
            score = lexical / (1 + len(words) / 180) + 1.3 * subjects + locality
            if relation_evidence:
                score += 3
            ranked.append((score, index))
        if not ranked:
            return []

        _, best = max(ranked)
        anchor = self.passages[best]
        first = best
        while first and first > best - 2:
            earlier = self.passages[first - 1]
            if earlier.chapter != anchor.chapter or earlier.paragraph < anchor.paragraph - 2:
                break
            first -= 1
        last = best + 1
        while last < min(end, best + 3):
            later = self.passages[last]
            if later.chapter != anchor.chapter or later.paragraph > anchor.paragraph + 2:
                break
            last += 1
        return self.passages[first:last]
