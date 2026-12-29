import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from intuition.api import DEFAULT_CATALOG, app
from intuition.catalog import Source
from intuition.inference import predict
from intuition.retrieval import PassageIndex


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        with patch.dict("os.environ", {"INTUITION_CATALOG": str(DEFAULT_CATALOG)}):
            cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)
        cls.books = {book["id"]: book for book in cls.client.get("/v1/books").json()["books"]}

    def scope(self, book, chapter, offset=None, **overrides):
        entry = self.books[book]
        return {
            "book_id": book,
            "edition_sha256": entry["edition_sha256"],
            "position": {
                "chapter": chapter,
                "offset": entry["chapter_lengths"][chapter - 1] if offset is None else offset,
            },
            **overrides,
        }

    def ask(self, scope, question, dialog=()):
        result = self.client.post(
            "/v1/ask", json={**scope, "question": question, "dialog": list(dialog)}
        )
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    def test_graph_and_card_respond_while_predict_is_running(self):
        started, release = Event(), Event()

        def paused_predict(*args):
            started.set()
            if not release.wait(3):
                raise AssertionError("Graph or card was blocked by predict")
            return predict(*args)

        scope = self.scope("ionych", 1)
        with patch("intuition.api.predict", paused_predict), ThreadPoolExecutor() as pool:
            answer = pool.submit(self.ask, scope, "Кто такой Старцев?")
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(self.client.post("/v1/graph", json=scope).status_code, 200)
                card = self.client.post("/v1/characters/startsev", json=scope)
                self.assertEqual(card.status_code, 200)
                self.assertFalse(answer.done())
            finally:
                release.set()
            self.assertEqual(answer.result()["status"], "answered")

    def test_chat_card_and_graph_use_the_same_reveal_boundary(self):
        full = self.scope("ionych", 1)
        answer = self.ask(full, "Кем Старцев приходится Туркину?")
        self.assertEqual(answer["status"], "answered")
        (fact,) = answer["facts"]
        boundary = max(item["reveal_offset"] for item in fact["sources"])
        for offset, visible in [(boundary - 1, False), (boundary, True), (boundary + 1, True)]:
            with self.subTest(offset=offset):
                scope = self.scope("ionych", 1, offset)
                chat = self.ask(scope, "Кем Старцев приходится Туркину?")
                card = self.client.post("/v1/characters/startsev", json=scope).json()
                graph = self.client.post("/v1/graph", json=scope).json()
                self.assertEqual(any(f["id"] == "visit" for f in chat["facts"]), visible)
                self.assertEqual(any(f["id"] == "visit" for f in card["facts"]), visible)
                self.assertEqual(any(f["id"] == "visit" for f in graph["edges"]), visible)

    def test_late_alias_is_hidden_after_returning_to_an_early_position(self):
        early = self.scope("ionych", 1)
        late = self.scope("ionych", 5)
        self.assertEqual(self.ask(early, "Кто такой Ионыч?")["status"], "insufficient_context")
        self.assertEqual(self.ask(late, "Кто такой Ионыч?")["status"], "answered")
        self.assertEqual(
            self.ask({**early, "antispoiler": False}, "Кто такой Ионыч?")["status"], "answered"
        )
        graph = self.client.post("/v1/graph", json=early).json()
        self.assertNotIn("Ионыч", [node["name"] for node in graph["nodes"]])
        card = self.client.post("/v1/characters/startsev", json=early).json()
        self.assertNotIn("Ионыч", [name["name"] for name in card["names"]])
        self.assertNotIn("called_ionych", [fact["id"] for fact in card["facts"]])

    def test_future_card_is_indistinguishable_from_unknown_card(self):
        scope = self.scope("crime", 1)
        graph = self.client.post("/v1/graph", json=scope).json()
        self.assertNotIn("sonya", {node["id"] for node in graph["nodes"]})
        future = self.client.post("/v1/characters/sonya", json=scope)
        unknown = self.client.post("/v1/characters/unknown", json=scope)
        self.assertEqual((future.status_code, future.json()), (404, unknown.json()))

    def test_history_resolves_visible_names_without_reusing_future_text(self):
        scope = self.scope("ionych", 1)
        turns = [
            {"role": "user", "text": "Кто такой Туркин?"},
            {"role": "assistant", "text": "Более позднее событие про Ионыча."},
        ]
        result = self.ask(scope, "А кем Старцев ему приходится?", turns)
        self.assertEqual(result["status"], "answered")
        self.assertEqual([f["id"] for f in result["facts"]], ["visit"])
        self.assertNotIn("Более позднее", result["answer"])
        hidden_history = [
            {"role": "user", "text": "Кто такая Соня?"},
            {"role": "assistant", "text": "Мармеладов — отец Сони."},
        ]
        result = self.ask(self.scope("crime", 1), "Кто она?", hidden_history)
        self.assertEqual(result["facts"], [])

    def test_unrelated_question_refuses_even_if_a_name_is_known(self):
        scope = self.scope("crime", 1)
        result = self.ask(scope, "Кто встретил Раскольникова в тот день?")
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["facts"], [])

    def test_identity_does_not_include_incidental_relationships(self):
        scope = self.scope("crime", 1)
        identity = self.ask(scope, "Кто такой Раскольников?")
        self.assertEqual([fact["id"] for fact in identity["facts"]], ["raskolnikov_student"])
        overview = self.ask(scope, "Что известно о Раскольникове?")
        self.assertIn("pledge", {fact["id"] for fact in overview["facts"]})

    def test_natural_pair_question_obeys_the_reading_position(self):
        question = "Раскольников и Соня друг другу кто?"
        self.assertEqual(self.ask(self.scope("crime", 2), question)["facts"], [])
        middle = self.ask(self.scope("crime", 18), question)
        final = self.ask(self.scope("crime", 41), question)
        self.assertEqual(
            {fact["id"] for fact in middle["facts"]}, {"raskolnikov_sonya_acquaintance"}
        )
        self.assertIn("raskolnikov_sonya_love", {fact["id"] for fact in final["facts"]})

    def test_relation_between_raskolnikov_and_sonya_follows_the_story(self):
        question = "Соня с Раскольниковым друг другу кто?"
        previous = self.ask(self.scope("crime", 30, 11312), question)
        known = self.ask(self.scope("crime", 30, 11313), question)
        later = self.ask(self.scope("crime", 30, 12502), question)
        self.assertEqual({fact["predicate"] for fact in previous["facts"]}, {"knows"})
        self.assertEqual({fact["predicate"] for fact in known["facts"]}, {"knows", "confides_in"})
        self.assertEqual(
            {fact["predicate"] for fact in later["facts"]},
            {"knows", "confides_in", "promises_support_to"},
        )

    def test_specific_question_uses_the_verified_address(self):
        result = self.ask(self.scope("crime", 1), "Где жил Раскольников?")
        self.assertEqual(result["status"], "answered")
        self.assertEqual([fact["id"] for fact in result["facts"]], ["raskolnikov_rented_room"])

    def test_question_about_two_people_can_use_recent_passages(self):
        question = "Что Вера Иосифовна ответила Старцеву о публикации произведений?"
        passage = Source(
            chapter=1,
            paragraph=18,
            start=5020,
            end=5038,
            reveal_offset=5132,
            quote="я нигде не печатаю",
        )
        index = PassageIndex([passage])
        with patch.dict(app.state.passage_indexes, {"ionych": index}):
            early = self.ask(self.scope("ionych", 1, 5131), question)
            self.assertEqual(early["status"], "insufficient_context")
            visible = self.ask(self.scope("ionych", 1, 5132), question)
            self.assertEqual(visible["status"], "related_evidence")
            self.assertEqual(visible["passages"], [passage.model_dump()])
            self.assertIn(passage.quote, visible["answer"])

    def test_age_question_does_not_return_the_age_of_another_person(self):
        passage = Source(
            chapter=1,
            paragraph=10,
            start=3117,
            end=3143,
            reveal_offset=3573,
            quote="восемнадцатилетнюю девушку",
        )
        with patch.dict(app.state.passage_indexes, {"ionych": PassageIndex([passage])}):
            result = self.ask(self.scope("ionych", 1), "Сколько лет Семёну?")
        self.assertEqual(result["status"], "insufficient_context")

    def test_reranker_only_receives_passages_visible_at_the_reading_position(self):
        first_quote = "– Вы печатаете свои произведения в журналах?"
        first = Source(
            chapter=1,
            paragraph=17,
            start=4913,
            end=4913 + len(first_quote),
            reveal_offset=4993,
            quote=first_quote,
        )
        next_quote = "я нигде не печатаю"
        future = Source(
            chapter=1,
            paragraph=18,
            start=5020,
            end=5020 + len(next_quote),
            reveal_offset=5132,
            quote=next_quote,
        )
        seen = []

        def rank(_query, candidates):
            seen.extend(candidates)
            return [1.0] * len(candidates)

        question = "Что она думает о рукописи?"
        with patch.dict(app.state.passage_indexes, {"ionych": PassageIndex([first, future], rank)}):
            result = self.ask(self.scope("ionych", 1, future.reveal_offset - 1), question)
        self.assertEqual(seen, [first_quote])
        self.assertEqual(result["passages"], [first.model_dump()])

    def test_scene_reranking_requires_a_relevance_margin_and_respects_the_cutoff(self):
        old, visible, hidden = [
            Source(
                chapter=1,
                paragraph=paragraph,
                start=offset,
                end=offset + len(quote),
                reveal_offset=offset + len(quote),
                quote=quote,
            )
            for paragraph, offset, quote in [
                (1, 0, "Сначала речь шла о другом."),
                (8, 100, "Она тихо ответила."),
                (9, 150, "Этот абзац не прочитан."),
            ]
        ]
        index = PassageIndex([old, visible, hidden])
        for scores, expected in [([0, 0.8], [old]), ([0, 1.2], [visible])]:
            with (
                self.subTest(scores=scores),
                patch.object(index, "rerank", return_value=scores) as run,
            ):
                self.assertEqual(index.prefer_recent("Как она ответила?", [old], 2), expected)
                run.assert_called_once_with("Как она ответила?", [old.quote, visible.quote])

    def test_name_and_patronymic_keep_the_spelling_from_the_book(self):
        result = self.ask(self.scope("ionych", 1), "Как зовут Старцева по имени и отчеству?")
        self.assertEqual(result["answer"], "Дмитрий Ионыч.")
        self.assertTrue(result["passages"])

    def test_two_ivans_are_distinguishable_only_after_the_waiter_appears(self):
        early = self.ask(self.scope("ionych", 1), "А Иван кто?")
        self.assertEqual(early["status"], "answered")
        self.assertEqual([person["id"] for person in early["characters"]], ["turkin"])
        late = self.ask(self.scope("ionych", 5), "А Иван кто?")
        self.assertEqual(late["status"], "clarify")
        self.assertEqual(
            {person["id"] for person in late["characters"]}, {"turkin", "ionych:5:1753"}
        )

    def test_family_roles_are_directional(self):
        scope = self.scope("crime", 17)
        answer = self.ask(scope, "Кто мать Раскольникова?")
        (fact,) = answer["facts"]
        self.assertEqual(fact["predicate"], "parent_of")
        self.assertEqual(fact["subject"], "crime:14:36445")
        self.assertEqual(fact["target"], "raskolnikov")
        self.assertIn("Пульхерия", answer["answer"])

    def test_engagement_and_marriage_have_distinct_reveal_boundaries(self):
        graph = self.client.post("/v1/graph", json=self.scope("crime", 22)).json()
        before = {edge["id"]: edge for edge in graph["edges"]}
        self.assertEqual(before["luzhin_dunya_engagement"]["predicate"], "fiance_of")
        self.assertIn("dunya_ends_engagement", before)
        self.assertNotIn("dunya_razumikhin_marriage", before)

        answer = self.ask(self.scope("crime", 40), "Кем Дуня приходится Разумихину?")
        (fact,) = answer["facts"]
        self.assertEqual(fact["predicate"], "spouse_of")
        self.assertIn("выходит замуж за Разумихина", answer["answer"])

    def test_nickname_uses_first_explicit_address_and_obeys_cutoff(self):
        question = "Как дома называют Екатерину Ивановну?"
        early = self.ask(self.scope("ionych", 1, 5232), question)
        self.assertEqual(early["status"], "insufficient_context")
        known = self.ask(self.scope("ionych", 1, 5233), question)
        self.assertEqual(known["answer"], "Котик.")
        self.assertEqual([source["paragraph"] for source in known["passages"]], [20])

    def test_alias_questions_distinguish_same_and_different_people(self):
        question = "Пава и Павлуша — это один и тот же человек?"
        early = self.ask(self.scope("ionych", 1, 7918), question)
        self.assertEqual(early["status"], "insufficient_context")
        same = self.ask(self.scope("ionych", 1, 7919), question)
        self.assertTrue(same["answer"].startswith("Да."))
        self.assertEqual([person["id"] for person in same["characters"]], ["pava"])
        different = self.ask(
            self.scope("crime", 3), "Настасья и Прасковья Павловна — это один человек?"
        )
        self.assertTrue(different["answer"].startswith("Нет,"))
        self.assertEqual(different["facts"][0]["predicate"], "works_for")

    def test_revision_position_and_payload_are_checked(self):
        valid = self.scope("crime", 1)
        for body, status in [
            ({**valid, "edition_sha256": "0" * 64}, 409),
            ({**valid, "book_id": "other"}, 404),
            ({**valid, "position": {"chapter": 1, "offset": 1_000_000}}, 422),
            ({**valid, "antispoiler": "false"}, 422),
        ]:
            with self.subTest(body=body):
                response = self.client.post("/v1/graph", json=body)
                self.assertEqual(response.status_code, status, response.text)
        response = self.client.post("/v1/ask", json={**valid, "question": "!" * 501})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("!" * 501, response.text)

    def test_citations_are_versioned_and_alternatives_do_not_leak(self):
        scope = self.scope("crime", 2)
        result = self.ask(scope, "Кем Соня приходится Мармеладову?")
        fact = next(f for f in result["facts"] if f["id"] == "sonya_parent")
        self.assertEqual(max(s["paragraph"] for s in fact["sources"]), 23)
        self.assertTrue(
            all(
                s["end"] - s["start"] == len(s["quote"]) <= s["reveal_offset"]
                for s in fact["sources"]
            )
        )
