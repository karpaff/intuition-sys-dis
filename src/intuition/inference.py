"""Position-aware inference over the book catalogue."""

import re

from intuition.language import MORPH, concepts, lemma, name_phrase, normalize, terms
from intuition.retrieval import passage_text

RELATION = re.compile(
    r"\b(?:друг другу|приходит\w*ся|родство|родственники|"
    r"какая связь|какие отношения|как связаны|кем доводится|по отношению к|кто у)\b"
)
KINSHIP = re.compile(r"\b(?:отец|мать|дочь|сын|сестра|брат|супруг\w*|жен[аеуы]|муж)\b")
TIE = re.compile(
    r"\b(?:любов\w*|любит|знаком\w*|родств\w*|невест\w*|приятел\w*|"
    r"друзья|подруг\w*|кредитор\w*|должник\w*|помолв\w*)\b"
)
FAMILY_TIES = {
    "parent_of",
    "step_parent_of",
    "sibling_of",
    "step_sibling_of",
    "spouse_of",
    "relative_of",
}
FAMILY = re.compile(r"\b(?:кто в семье|кто входит в семью|кто из родных|кто родственник\w*)\b")
AGE = re.compile(
    r"^(?:а |напомни (?:мне )?)?(?:возраст\b|какого возраста\b|"
    r"сколько (?:\w+ ){0,4}лет\b|скольких лет\b)"
)
AGE_CONTEXT = re.compile(r"\b(?:при знакомстве|в разговоре|по словам|когда)\b")
OCCUPATION = re.compile(
    r"\b(?:профессия|профессии|кем работает|кем работал|"
    r"зарабатывает на жизнь|чем (?:\w+ ){0,4}зарабатыва\w*)\b"
)
PROFILE = re.compile(r"^(?:кто (?:такой|такая|такие|он|она|они)|напомни (?:мне )?кто)\b")
TAIL_PROFILE = re.compile(r"^(?:а )?(\w+(?: \w+){0,2}) (?:это )?кто$")
OVERVIEW = re.compile(
    r"^(?:расскажи (?:мне )?(?:все )?(?:о|об|про)|что известно (?:о|об|про)|все факты)\b"
)
COREFERENCE = re.compile(r"\b(?:он|она|они|ему|ей|им|его|ее|нем|ней)\b")
NAME_REQUEST = re.compile(
    r"^как (?:по имени (?:и )?отчеству (?:зовут|называют)|"
    r"(?:зовут|называют) .+ по имени (?:и )?отчеству)\b"
)
HOUSEHOLD = re.compile(r"\b(?:дома|домашние|в семье)\b")
CALLING = re.compile(r"\b(?:называют|зовут|звали|кличут)\b")
IDENTITY_QUESTION = re.compile(
    r"^(?:а )?(?:"
    r"(?P<first>.+?) и (?P<other>.+?) (?:это )?(?:один(?: и тот же)?|одна(?: и та же)?) "
    r"(?:человек|персонаж)|(?P<left>.+?) это (?P<right>.+))$"
)
PATRONYMIC = re.compile(r"(?:[иеы]ч|вна|чна)$")
ROLE_QUESTION = re.compile(r"^(?:кто|кем|чей|чья|чьи)\b")
ACTION_QUESTION = re.compile(r"^(?:как|где|когда|что|зачем|почему|сколько)\b")
GROUP_RELATION = re.compile(r"\b(?:детям|детей|всей семье|всем родственникам)\b")
INCOME = re.compile(r"\b(?:зарабатыва\w*|заработ\w*)\b")
ROLES = {
    "мать": ("parent_of", "subject", "femn"),
    "отец": ("parent_of", "subject", "masc"),
    "мачеха": ("step_parent_of", "subject", "femn"),
    "отчим": ("step_parent_of", "subject", "masc"),
    "дочь": ("parent_of", "target", "femn"),
    "сын": ("parent_of", "target", "masc"),
    "сестра": ("sibling_of", None, "femn"),
    "брат": ("sibling_of", None, "masc"),
    "муж": ("spouse_of", None, "masc"),
    "жена": ("spouse_of", None, "femn"),
    "жених": ("fiance_of", "subject", "masc"),
    "невеста": ("fiance_of", "target", "femn"),
    "кучер": ("coach_of", "subject", "masc"),
    "хозяйка": ("landlord_of", "subject", "femn"),
    "следователь": ("investigates_case_of", "subject", None),
    "врач": ("doctor_of", "subject", None),
    "друг": ("friend_of", None, None),
    "приятель": ("friend_of", None, None),
}
TIE_PREDICATES = {
    "любить": "loves",
    "влюбиться": "loves",
    "помолвить": "fiance_of",
    "помолвка": "fiance_of",
    "помолвленный": "fiance_of",
}
FACET_QUESTIONS = {
    "health": r"(?:как(?:ая|ой|им|ую) (?:\w+ )?(?:болезн|недуг)|чем боле|чем страда)",
    "rank": r"(?:какой (?:у \w+ )?чин\b|в каком чине\b)",
    "origin": r"\b(?:сослови\w+|происхождени\w+)\b",
    "education": r"(?:где (?:\w+ ){0,3}учил\w+|чему (?:\w+ ){0,4}учил\w+|какое образование\b)",
    "appearance": r"(?:как (?:\w+ ){0,3}(?:выгляд|изменил)\w+|какого роста\b|"
    r"какая внешность\b|какое телосложение\b)",
    "address": r"(?:где жил\w*\b|на какой (?:улице|площади)\b|по какому адресу\b)",
    "instrument": r"(?:на (?:чем|каком инструменте) (?:\w+ ){0,3}игра\w+)",
    "literary_genres": r"(?:какие (?:литературные )?жанры\b|что (?:\w+ ){0,3}пишет\b)",
    "theatrical_role": r"(?:кого (?:\w+ ){0,2}(?:игра|сыгра)\w+ (?:\w+ ){0,5}"
    r"(?:спектакл|постанов|сцен)|какую роль (?:\w+ ){0,3}(?:игра|сыгра)\w+)",
    "savings": r"(?:куда (?:\w+ ){0,3}(?:относ|отвоз|складыва|клал|помеща)\w* .*"
    r"(?:денег|деньги|сбережения|накоплен)|где (?:\w+ ){0,3}храни\w* (?:деньги|сбережения))",
    "keeps_job": r"(?:занима\w+ земское место|брос\w+ (?:свою )?работу|"
    r"сохрани\w+ (?:земское место|должность|работу))",
}
FACETS = {facet: re.compile(pattern) for facet, pattern in FACET_QUESTIONS.items()}
RENT_QUESTION = re.compile(r"\b(?:снима\w+|нанима\w+)\b.*\b(?:жилье|каморк\w*|комнат\w*)\b")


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
    excluded = {"evidence", "topics", "facet"}
    if fact.predicate is None:
        excluded.add("predicate")
    return {**fact.model_dump(exclude=excluded), "sources": sources}


def about(fact, person):
    return person in (fact.subject, fact.target)


def family_tie(fact):
    return fact.kind == "relation" and (
        fact.predicate in FAMILY_TIES
        or fact.predicate is None
        and bool(KINSHIP.search(normalize(fact.text)))
    )


def matching_alias(text, aliases):
    phrase = name_phrase(text)
    return next(
        (
            alias
            for alias in aliases
            if any(phrase == name_phrase(form) for form in (alias.text, *alias.forms))
        ),
        None,
    )


def identity_answer(query, people, facts, sources):
    question = IDENTITY_QUESTION.fullmatch(query)
    if question is None:
        return None
    left = question["first"] or question["left"]
    right = question["other"] or question["right"]
    if len(left.split()) > 4 or len(right.split()) > 4:
        return None
    named = [
        [
            (person, alias)
            for person, names in people.items()
            if (alias := matching_alias(text, names))
        ]
        for text in (left, right)
    ]
    if any(len(options) != 1 for options in named):
        return None
    (first, first_alias), (second, second_alias) = (options[0] for options in named)
    if first == second:
        if not (first_alias.nickname or second_alias.nickname):
            return None
        names = ", ".join(dict.fromkeys(alias.text for alias in (first_alias, second_alias)))
        return {
            "status": "answered",
            "answer": f"Да. {names} — имена одного персонажа.",
            "characters": [label(first, people)],
            "facts": [],
            "passages": [
                sources[key].model_dump()
                for key in dict.fromkeys((first_alias.source, second_alias.source))
            ],
        }
    if related := [item for item in pair_facts(facts, [first, second]) if not item[0].extractive]:
        return {
            "status": "answered",
            "answer": f"Нет, это разные персонажи. {related[0][0].text}",
            "characters": [label(first, people), label(second, people)],
            "facts": [serialize_fact(related[0])],
        }
    return None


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


def related_facts(query, names, candidates, *, minimum=1):
    aliases = {
        term for alias in names for form in (alias.text, *alias.forms) for term in terms(form)
    }
    keywords = concepts(terms(query) - aliases)
    ranked = []
    for item in candidates:
        fact = item[0]
        score = len(keywords & concepts(terms(" ".join([fact.text, *fact.topics]))))
        if score >= minimum:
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
    return [item for item in candidates if not item[0].extractive and family_tie(item[0])][:1]


def pair_facts(facts, matches, roles=()):
    pair = set(matches)
    candidates = [
        item
        for item in facts
        if item[0].kind == "relation" and {item[0].subject, item[0].target} == pair
    ]
    curated = [item for item in candidates if not item[0].extractive]
    if roles and curated:
        predicates = {predicate for predicate, _, _ in roles}
        if "fiance_of" in predicates:
            predicates.add("ends_engagement_with")
        if "spouse_of" in predicates:
            predicates.update(
                {"proposal_to", "rejects_proposal_from", "fiance_of", "ends_engagement_with"}
            )
        records = [item for item in curated if item[0].predicate in predicates]
        return sorted(records, key=lambda item: max(s.position for s in item[1]), reverse=True)[:3]
    if family := [item for item in curated if family_tie(item[0])]:
        return family[:2]
    if curated:
        return sorted(curated, key=lambda item: max(s.position for s in item[1]), reverse=True)[:3]
    return [
        item
        for item in candidates
        if KINSHIP.search(normalize(item[0].text)) or TIE.search(normalize(item[0].text))
    ][:3]


def role_facts(person, roles, available, people):
    ended_engagements = {
        (fact.target, fact.subject): (fact, evidence)
        for fact, evidence in available
        if fact.predicate == "ends_engagement_with"
    }
    results = []
    for fact, sources in available:
        if fact.extractive or not about(fact, person) or not fact.predicate:
            continue
        other_side = "target" if fact.subject == person else "subject"
        other = getattr(fact, other_side)
        name = people[other][0].text.split()[0]
        gender = MORPH.parse(name)[0].tag.gender
        if any(
            (
                fact.predicate == predicate
                or predicate == "sibling_of"
                and fact.predicate == "step_sibling_of"
            )
            and (side is None or side == other_side)
            and (wanted_gender is None or wanted_gender == gender)
            for predicate, side, wanted_gender in roles
        ):
            breakup = ended_engagements.get((fact.subject, fact.target))
            if (
                fact.predicate == "fiance_of"
                and breakup
                and max(source.position for source in breakup[1])
                >= max(source.position for source in sources)
            ):
                results.append(breakup)
            else:
                results.append((fact, sources))
    return results[:3]


def facet_facts(query, matches, facts, people, roles):
    facet = next((value for value, pattern in FACETS.items() if pattern.search(query)), None)
    if not facet or not matches:
        return []
    person = matches[0]

    def latest_value(entity):
        values = [
            item
            for item in facts
            if item[0].subject == entity and item[0].facet == facet and not item[0].extractive
        ]
        return sorted(values, key=lambda item: max(s.position for s in item[1]), reverse=True)[:1]

    if selected := latest_value(person):
        return selected
    if len(matches) == 1 and roles:
        relatives = {
            fact.target if fact.subject == person else fact.subject
            for fact, _ in role_facts(person, roles, facts, people)
            if fact.predicate in FAMILY_TIES
        }
        if len(relatives) == 1:
            return latest_value(relatives.pop())
    return []


def select_facts(query, matches, available, people, relation, overview, roles=()):
    if relation and len(matches) == 2:
        output = pair_facts(available, matches, roles)
        status = "related_evidence" if output and output[0][0].extractive else "answered"
        return output, status
    if selected := facet_facts(query, matches, available, people, roles):
        return selected, "answered"
    contextual_age = matches and AGE.search(query) and AGE_CONTEXT.search(query)
    if len(matches) != 1 and not contextual_age:
        return [], "related_evidence"
    person = matches[0]
    candidates = [item for item in available if about(item[0], person)]
    if (
        roles
        and ROLE_QUESTION.search(query)
        and (related := role_facts(person, roles, candidates, people))
    ):
        return related, "answered"
    if AGE.search(query) or OCCUPATION.search(query):
        kind = "age" if AGE.search(query) else "occupation"
        selected = [item for item in candidates if item[0].kind == kind]
        curated = [item for item in selected if not item[0].extractive]
        if kind == "occupation" and INCOME.search(query):
            income = [item for item in curated if "заработок" in item[0].topics]
            if income:
                return income[:2], "answered"
        return (curated or selected)[:3], "answered" if curated else "related_evidence"
    tail = TAIL_PROFILE.match(query)
    profile_name = tail[1] if tail else PROFILE.sub("", query).removeprefix("кто ")
    if any(
        name_phrase(profile_name) == name_phrase(form)
        for alias in people[person]
        for form in (alias.text, *alias.forms)
    ):
        return describe(candidates, person), "answered"
    if overview:
        return candidates, "answered"
    if FAMILY.search(query):
        return [item for item in candidates if not item[0].extractive and family_tie(item[0])][
            :5
        ], "answered"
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
    tags = tuple(dict.fromkeys(map(lemma, query.replace("друг другу", "").split())))
    roles = tuple(ROLES[tag] for tag in tags if tag in ROLES)
    if COREFERENCE.search(query) and len(matches) < 2:
        for turn in reversed(dialog):
            if turn.role != "user":
                continue
            previous, _ = match_names(turn.text, people)
            if previous:
                if len(previous) == 1 and previous[0] not in matches:
                    matches.extend(previous)
                break

    pair_question = len(matches) == 2 and not (ACTION_QUESTION.search(query) or AGE.search(query))
    if pair_question:
        roles += tuple((TIE_PREDICATES[tag], None, None) for tag in tags if tag in TIE_PREDICATES)
    rental_pair = len(matches) == 2 and bool(RENT_QUESTION.search(query))
    if rental_pair:
        roles += (("landlord_of", "subject", None),)
    relation = (
        bool(RELATION.search(query))
        or pair_question
        and (bool(roles) or bool(TIE.search(query)))
        or rental_pair
    )
    compound_relation = relation and bool(GROUP_RELATION.search(query))

    overview = bool(OVERVIEW.search(query))
    if result := identity_answer(query, people, facts, sources):
        return result
    household = query.startswith("как ") and HOUSEHOLD.search(query) and CALLING.search(query)
    if len(matches) == 1 and (household or query.startswith("какое прозвище ")):
        person = matches[0]
        names = [
            name
            for name in people[person]
            if name.nickname and (not household or name.nickname == "household")
        ]
        if names:
            return {
                "status": "answered",
                "answer": ", ".join(dict.fromkeys(name.text for name in names)) + ".",
                "characters": [label(person, people)],
                "facts": [],
                "passages": [
                    sources[key].model_dump()
                    for key in dict.fromkeys(name.source for name in names)
                ],
            }
    if (
        len(matches) == 1
        and NAME_REQUEST.search(query)
        and (result := name_and_patronymic(matches[0], people, sources))
    ):
        return result
    output, status = select_facts(
        query, matches, facts, people, relation and not compound_relation, overview, roles
    )
    if (
        not matches
        and ambiguous
        and (PROFILE.search(query) or TAIL_PROFILE.match(query) or overview)
    ):
        return {
            "status": "clarify",
            "answer": "Уточните, о ком из персонажей вы спрашиваете.",
            "characters": [label(person, people) for person in ambiguous],
            "facts": [],
        }
    explicit_pair_role = relation and bool(roles) and len(matches) == 2
    if (
        not output
        and not overview
        and not explicit_pair_role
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
        aliases = [people[person] for person in matches]
        options = {"age": bool(AGE.search(query)), "relation": relation}
        excerpts = (
            passages.retrieve(query, aliases, cutoff, rank_question=question, **options)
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
        if not output and len(matches) == 1 and not relation:
            output = related_facts(
                query, people[person], candidates, minimum=2 if passages.passages else 1
            )
            status = "related_evidence"
    if output:
        primary = output[:3]
        answer = " ".join(fact.text for fact, _ in primary)
        if (
            explicit_pair_role
            and any(predicate == "spouse_of" for predicate, _, _ in roles)
            and not any(fact.predicate == "spouse_of" for fact, _ in primary)
        ):
            answer = "К этому месту брак не подтверждён. " + answer
        if overview and len(output) > len(primary):
            answer += (
                f" Другие доступные сведения ({len(output) - len(primary)}) есть в поле facts."
            )
        if status == "related_evidence":
            answer = f"Подходящие фрагменты: {answer}"
        chars = dict.fromkeys(p for fact, _ in primary for p in (fact.subject, fact.target) if p)
        response = {
            "status": status,
            "answer": answer,
            "characters": [label(person, people) for person in chars],
            "facts": [serialize_fact(item) for item in output],
        }
        if relation and status == "answered":
            words = tuple(map(lemma, query.split()))
            aliases = {}
            for person in matches:
                for name in people[person]:
                    if name.nickname and any(
                        phrase == words[index : index + len(phrase)]
                        for form in (name.text, *name.forms)
                        if (phrase := name_phrase(form))
                        for index in range(len(words) - len(phrase) + 1)
                    ):
                        aliases[name.source] = sources[name.source].model_dump()
            if aliases:
                response["passages"] = list(aliases.values())
        return response
    return insufficient_context()


def insufficient_context():
    return {
        "status": "insufficient_context",
        "answer": "В доступных фрагментах нет подтверждённого ответа.",
        "characters": [],
        "facts": [],
    }
