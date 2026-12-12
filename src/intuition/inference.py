"""Position-aware inference over the demonstration book catalogue."""

import re

RELATION = re.compile(r"\b(?:приходится|родство|родственники|связ\w*|отношен\w*|супруг\w*)\b")
AGE = re.compile(r"\b(?:возраст|сколько лет|скольких лет)\b")
OCCUPATION = re.compile(r"\b(?:профессия|профессии|кем работает|кем работал|чем занимается)\b")
OVERVIEW = re.compile(
    r"^(?:кто (?:такой|такая|такие|он|она|они)|расскажи (?:мне )?о|"
    r"что известно (?:о|об)|напомни (?:мне )?кто)\b"
)
COREFERENCE = re.compile(r"\b(?:он|она|они|ему|ей|им|его|ее|нем|ней)\b")


def normalize(text: str):
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


def resolve(text, people):
    query = f" {normalize(text)} "
    return [
        person
        for person, aliases in people.items()
        if any(
            f" {phrase} " in query
            for alias in aliases
            for form in (alias.text, *alias.forms)
            if (phrase := normalize(form))
        )
    ]


def label(person, people):
    return {"id": person, "name": people[person][0].text}


def serialize_fact(item):
    fact, sources = item
    return {**fact.model_dump(exclude={"evidence"}), "sources": sources}


def about(fact, person):
    return person in (fact.subject, fact.target)


def predict(question, dialog, people, facts):
    query = normalize(question)
    matches = resolve(query, people)
    if COREFERENCE.search(query) and len(matches) < 2:
        for turn in reversed(dialog):
            if turn.role != "user":
                continue
            previous = resolve(turn.text, people)
            if previous:
                if len(previous) == 1 and previous[0] not in matches:
                    matches.extend(previous)
                break

    output = []
    if RELATION.search(query) and len(matches) == 2:
        output = [
            item
            for item in facts
            if item[0].kind == "relation" and {item[0].subject, item[0].target} == set(matches)
        ]
    elif len(matches) == 1 and not RELATION.search(query):
        kind = "age" if AGE.search(query) else "occupation" if OCCUPATION.search(query) else None
        if (
            kind
            or OVERVIEW.search(query)
            or any(
                query == normalize(form)
                for alias in people[matches[0]]
                for form in (alias.text, *alias.forms)
            )
        ):
            output = [
                item
                for item in facts
                if about(item[0], matches[0]) and (kind is None or item[0].kind == kind)
            ]

    if output:
        items = output[:3]
        chars = dict.fromkeys(p for fact, _ in items for p in (fact.subject, fact.target) if p)
        return {
            "status": "answered",
            "answer": " ".join(fact.text for fact, _ in items),
            "characters": [label(person, people) for person in chars],
            "facts": [serialize_fact(item) for item in items],
        }
    clarify = (len(matches) > 1 and not RELATION.search(query)) or (
        RELATION.search(query) and len(matches) != 2
    )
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
