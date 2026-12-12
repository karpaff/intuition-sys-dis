"""Position-aware inference over the book catalogue."""

import re
from functools import lru_cache

from pymorphy3 import MorphAnalyzer

RELATION = re.compile(
    r"\b(?:друг другу|приходит\w*ся|родство|родственники|связ\w*|отношен\w*|знаком\w*)\b"
)
KINSHIP = re.compile(r"\b(?:отец|мать|дочь|сын|сестра|брат|супруг\w*|жен[аеуы]|муж)\b")
TIE = re.compile(
    r"\b(?:любов\w*|любит|знаком\w*|родств\w*|невест\w*|приятел\w*|"
    r"друзья|подруг\w*|кредитор\w*|должник\w*)\b"
)
FAMILY = re.compile(r"\b(?:родн\w*|родствен\w*|семь[яеи]|родств\w*)\b")
AGE = re.compile(r"\b(?:возраст|сколько лет|скольких лет)\b")
OCCUPATION = re.compile(r"\b(?:профессия|профессии|кем работает|кем работал|чем занимается)\b")
PROFILE = re.compile(r"^(?:кто (?:такой|такая|такие|он|она|они)|напомни (?:мне )?кто)\b")
OVERVIEW = re.compile(
    r"^(?:расскажи (?:мне )?(?:все )?(?:о|об|про)|что известно (?:о|об|про)|все факты)\b"
)
COREFERENCE = re.compile(r"\b(?:он|она|они|ему|ей|им|его|ее|нем|ней)\b")
STOP = {
    "кто",
    "что",
    "где",
    "как",
    "чем",
    "его",
    "зачем",
    "почему",
    "когда",
    "кого",
    "кому",
    "какой",
    "какая",
    "такой",
    "такое",
    "такая",
    "сколько",
    "быть",
    "есть",
    "стать",
    "факт",
    "друг",
    "рассказать",
    "ответить",
    "известно",
    "этот",
    "время",
    "день",
    "тогда",
}
MORPH = MorphAnalyzer()


def normalize(text: str):
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


@lru_cache(maxsize=8192)
def lemma(word):
    return MORPH.parse(word)[0].normal_form.replace("ё", "е")


@lru_cache(maxsize=4096)
def name_phrase(form):
    return " ".join(lemma(word) for word in normalize(form).split())


def resolve(text, people):
    normalized = normalize(text)
    query = f" {normalized} "
    inflected = " " + " ".join(lemma(word) for word in normalized.split()) + " "
    return [
        person
        for person, aliases in people.items()
        if any(
            f" {phrase} " in query or f" {name_phrase(form)} " in inflected
            for alias in aliases
            for form in (alias.text, *alias.forms)
            if (phrase := normalize(form))
        )
    ]


def label(person, people):
    return {"id": person, "name": people[person][0].text}


def serialize_fact(item):
    fact, sources = item
    return {**fact.model_dump(exclude={"evidence", "topics"}), "sources": sources}


def about(fact, person):
    return person in (fact.subject, fact.target)


def terms(text):
    return {lemma(word) for word in normalize(text).split() if len(word) >= 3} - STOP


def related_passages(query, person, names, candidates):
    aliases = {
        term for alias in names for form in (alias.text, *alias.forms) for term in terms(form)
    }
    keywords = terms(query) - aliases
    if "жить" in keywords:
        keywords |= {"жилье", "квартира", "каморка", "комната", "адрес"}
    ranked = []
    for item in candidates:
        fact = item[0]
        score = len(keywords & terms(" ".join([fact.text, *fact.topics])))
        if score:
            ranked.append((score, fact.subject == person, not fact.extractive, item))
    ranked.sort(key=lambda row: row[:3], reverse=True)
    return [item for _, _, _, item in ranked[:3]]


def describe(candidates, person):
    profiles = [
        item
        for item in candidates
        if item[0].subject == person and item[0].kind in {"identity", "occupation"}
    ]
    if curated := [item for item in profiles if not item[0].extractive]:
        return curated[:2]
    if profiles:
        return sorted(profiles, key=lambda item: item[0].kind != "identity")[:2]
    return [
        item
        for item in candidates
        if item[0].kind == "relation"
        and not item[0].extractive
        and KINSHIP.search(normalize(item[0].text))
    ][:1]


def pair_facts(facts, matches):
    pair = set(matches)
    candidates = [
        item
        for item in facts
        if item[0].kind == "relation" and {item[0].subject, item[0].target} == pair
    ]
    curated = [item for item in candidates if not item[0].extractive]
    if family := [item for item in curated if KINSHIP.search(normalize(item[0].text))]:
        return family[:2]
    if curated:
        return curated[:3]
    return [
        item
        for item in candidates
        if KINSHIP.search(normalize(item[0].text)) or TIE.search(normalize(item[0].text))
    ][:3]


def select_facts(query, matches, available, people, relation, overview):
    if relation and len(matches) == 2:
        output = pair_facts(available, matches)
        status = "related_evidence" if output and output[0][0].extractive else "answered"
        return output, status
    if len(matches) != 1:
        return [], "answered"
    person = matches[0]
    candidates = [item for item in available if about(item[0], person)]
    if AGE.search(query) or OCCUPATION.search(query):
        kind = "age" if AGE.search(query) else "occupation"
        return [item for item in candidates if item[0].kind == kind][:3], "answered"
    if PROFILE.search(query) or any(
        query.removeprefix("кто ") == normalize(form)
        for alias in people[person]
        for form in (alias.text, *alias.forms)
    ):
        return describe(candidates, person), "answered"
    if overview:
        return candidates, "answered"
    if FAMILY.search(query):
        return [
            item
            for item in candidates
            if item[0].kind == "relation" and KINSHIP.search(normalize(item[0].text))
        ][:5], "answered"
    if relation:
        return [], "answered"
    return related_passages(query, person, people[person], candidates), "related_evidence"


def predict(question, dialog, people, facts):
    query = normalize(question)
    matches = resolve(query, people)
    relation = bool(RELATION.search(query))
    if COREFERENCE.search(query) and len(matches) < 2:
        for turn in reversed(dialog):
            if turn.role != "user":
                continue
            previous = resolve(turn.text, people)
            if previous:
                if len(previous) == 1 and previous[0] not in matches:
                    matches.extend(previous)
                break

    overview = bool(OVERVIEW.search(query))
    output, status = select_facts(query, matches, facts, people, relation, overview)
    if output:
        primary = output[:3]
        answer = " ".join(fact.text for fact, _ in primary)
        if overview and len(output) > len(primary):
            answer += (
                f" Другие доступные сведения ({len(output) - len(primary)}) есть в поле facts."
            )
        if status == "related_evidence":
            answer = f"Подходящие фрагменты: {answer}"
        chars = dict.fromkeys(p for fact, _ in primary for p in (fact.subject, fact.target) if p)
        return {
            "status": status,
            "answer": answer,
            "characters": [label(person, people) for person in chars],
            "facts": [serialize_fact(item) for item in output],
        }
    clarify = (len(matches) > 1 and not relation) or (relation and len(matches) != 2)
    return {
        "status": "clarify" if clarify else "insufficient_context",
        "answer": (
            "Уточните, о каких персонажах вы спрашиваете."
            if clarify
            else "В доступных фрагментах нет подтверждённого ответа."
        ),
        "characters": [label(person, people) for person in matches] if clarify else [],
        "facts": [],
    }
