"""Position-aware inference over the book catalogue."""

import re

from intuition.language import MORPH, concepts, lemma, name_phrase, normalize, terms
from intuition.retrieval import passage_text

RELATION = re.compile(
    r"\b(?:друг другу|приходит\w*ся|родство|родственники|"
    r"какая связь|какие отношения|как связаны|кем доводится|по отношению к)\b"
)
KINSHIP = re.compile(r"\b(?:отец|мать|дочь|сын|сестра|брат|супруг\w*|жен[аеуы]|муж)\b")
TIE = re.compile(
    r"\b(?:любов\w*|любит|знаком\w*|родств\w*|невест\w*|приятел\w*|"
    r"друзья|подруг\w*|кредитор\w*|должник\w*)\b"
)
FAMILY = re.compile(r"\b(?:кто в семье|кто входит в семью|кто из родных|кто родственники)\b")
AGE = re.compile(r"\b(?:возраст|сколько лет|скольких лет)\b")
OCCUPATION = re.compile(
    r"\b(?:профессия|профессии|кем работает|кем работал|зарабатывает на жизнь)\b"
)
PROFILE = re.compile(r"^(?:кто (?:такой|такая|такие|он|она|они)|напомни (?:мне )?кто)\b")
OVERVIEW = re.compile(
    r"^(?:расскажи (?:мне )?(?:все )?(?:о|об|про)|что известно (?:о|об|про)|все факты)\b"
)
COREFERENCE = re.compile(r"\b(?:он|она|они|ему|ей|им|его|ее|нем|ней)\b")
NAME_REQUEST = re.compile(
    r"^как (?:по имени (?:и )?отчеству (?:зовут|называют)|"
    r"(?:зовут|называют) .+ по имени (?:и )?отчеству)\b"
)
PATRONYMIC = re.compile(r"(?:[иеы]ч|вна|чна)$")


def match_names(text, people):
    words = tuple(normalize(text).split())
    inflected = tuple(map(lemma, words))
    spans = {}
    for person, aliases in people.items():
        for alias in aliases:
            for form in (alias.text, *alias.forms):
                literal = tuple(normalize(form).split())
                if not any(len(word) >= 3 for word in literal):
                    continue
                normal = name_phrase(form)
                for start in range(len(words) - len(literal) + 1):
                    end = start + len(literal)
                    exact = words[start:end] == literal
                    if exact or inflected[start:end] == normal:
                        candidates = spans.setdefault((start, end), {})
                        candidates[person] = exact or candidates.get(person, False)

    used = set()
    resolved = {}
    ambiguous = set()
    for (start, end), candidates in sorted(
        spans.items(), key=lambda item: (item[0][0] - item[0][1], item[0][0])
    ):
        indices = set(range(start, end))
        if indices & used:
            continue
        used.update(indices)
        best = max(candidates.values())
        matched = [person for person, exact in candidates.items() if exact == best]
        if len(matched) == 1:
            resolved.setdefault(matched[0], start)
        else:
            ambiguous.update(matched)
    return sorted(resolved, key=resolved.__getitem__), sorted(ambiguous)


def label(person, people):
    return {"id": person, "name": people[person][0].text}


def serialize_fact(item):
    fact, sources = item
    return {**fact.model_dump(exclude={"evidence", "topics"}), "sources": sources}


def about(fact, person):
    return person in (fact.subject, fact.target)


def name_and_patronymic(person, people, sources):
    for alias in people[person]:
        source = sources[alias.source]
        source_names = name_phrase(source.quote)
        for form in (alias.text, *alias.forms):
            parts = re.findall(r"[^\W_]+", form)
            if len(parts) < 2 or not PATRONYMIC.search(parts[1].casefold()):
                continue
            if not any({"Name", "nomn"} in parsed.tag for parsed in MORPH.parse(parts[0])):
                continue
            name = name_phrase(" ".join(parts[:2]))
            if not any(name == source_names[i : i + 2] for i in range(len(source_names) - 1)):
                continue
            return {
                "status": "answered",
                "answer": " ".join(parts[:2]) + ".",
                "characters": [label(person, people)],
                "facts": [],
                "passages": [source.model_dump()],
            }
    return None


def related_facts(query, names, candidates):
    aliases = {
        term for alias in names for form in (alias.text, *alias.forms) for term in terms(form)
    }
    keywords = concepts(terms(query) - aliases)
    ranked = []
    for item in candidates:
        fact = item[0]
        score = len(keywords & concepts(terms(" ".join([fact.text, *fact.topics]))))
        if score:
            ranked.append((score, not fact.extractive, item))
    ranked.sort(key=lambda row: row[:2], reverse=True)
    return [item for _, _, item in ranked[:3]]


def curated_answer(query, names, candidates):
    aliases = {
        word for alias in names for form in (alias.text, *alias.forms) for word in terms(form)
    }
    keywords = concepts(terms(query) - aliases)
    if len(keywords) < 2:
        return []
    return [
        item
        for item in candidates
        if not item[0].extractive and keywords <= concepts(terms(item[0].text))
    ][:1]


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
        return [], "related_evidence"
    person = matches[0]
    candidates = [item for item in available if about(item[0], person)]
    if AGE.search(query) or OCCUPATION.search(query):
        kind = "age" if AGE.search(query) else "occupation"
        return [item for item in candidates if item[0].kind == kind][:3], "answered"
    if any(
        name_phrase(PROFILE.sub("", query).removeprefix("кто ")) == name_phrase(form)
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
    return [], "related_evidence"


def prospective(query):
    for word in query.split():
        parsed = MORPH.parse(word)[0].tag
        if parsed.POS == "VERB":
            return parsed.tense == "futr"
    return False


def predict(question, dialog, people, facts, passages, cutoff, sources):
    query = normalize(question)
    matches, ambiguous = match_names(query, people)
    relation = bool(RELATION.search(query))
    if COREFERENCE.search(query) and len(matches) < 2:
        for turn in reversed(dialog):
            if turn.role != "user":
                continue
            previous, _ = match_names(turn.text, people)
            if previous:
                if len(previous) == 1 and previous[0] not in matches:
                    matches.extend(previous)
                break

    overview = bool(OVERVIEW.search(query))
    if (
        len(matches) == 1
        and NAME_REQUEST.search(query)
        and (result := name_and_patronymic(matches[0], people, sources))
    ):
        return result
    output, status = select_facts(query, matches, facts, people, relation, overview)
    if not matches and ambiguous and (PROFILE.search(query) or overview):
        return {
            "status": "clarify",
            "answer": "Уточните, о ком из персонажей вы спрашиваете.",
            "characters": [label(person, people) for person in ambiguous],
            "facts": [],
        }
    if (
        not output
        and not overview
        and not (relation and "друг другу" in query)
        and not (PROFILE.search(query) and not matches and len(query.split()) <= 3)
        and not (cutoff is not None and prospective(query))
    ):
        if len(matches) == 1 and not relation:
            person = matches[0]
            candidates = [item for item in facts if about(item[0], person)]
            output = curated_answer(query, people[person], candidates)
            if output:
                status = "answered"
        excerpts = (
            passages.retrieve(
                query,
                [people[person] for person in matches],
                cutoff,
                age=bool(AGE.search(query)),
                relation=relation,
            )
            if not output
            else []
        )
        if excerpts:
            return {
                "status": "related_evidence",
                "answer": f"Фрагмент книги:\n\n«{passage_text(excerpts)}»",
                "characters": [],
                "facts": [],
                "passages": [source.model_dump() for source in excerpts],
            }
        if not output and not passages.passages and len(matches) == 1 and not relation:
            output = related_facts(query, people[person], candidates)
            status = "related_evidence"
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
    return {
        "status": "insufficient_context",
        "answer": "В доступных фрагментах нет подтверждённого ответа.",
        "characters": [],
        "facts": [],
    }
