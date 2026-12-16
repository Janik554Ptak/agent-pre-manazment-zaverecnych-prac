"""Tests of the data tools on a synthetic graph and index."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main
from tools.agent_tools import cards, graph, overview
from tools.answers.combined import aggregate_listing, global_question, unfiltered_listing
from tools.crzp.answering.understand import generic_only

KEY = "a" * 64
EVA, JAN, IVO, TAJNY, STAZ = (f"pages/students/{n}/README.md" for n in ("eva", "jan", "ivo", "tajny", "staz"))


def doc(path, author, tags, published=True):
    return {"path": path, "source_url": "https://wiki.test/" + path.split("/")[2], "author": author,
            "tags": tags, "categories": ["dp"], "published": published}


PAYLOAD = {
    "documents": [doc(EVA, "Daniel Hladek", ["nlp", "chatbot", "rasa"]),
                  doc(JAN, "Daniel Hladek", ["nlp", "asr"]),
                  doc(IVO, "Matúš Pleva", ["chatbot", "rasa", "nlp"]),
                  doc(TAJNY, "Daniel Hládek", ["chatbot"], published=False),
                  doc(STAZ, "Daniel Hládek", ["robotika"])],
    "people": [{"id": "p1", "name": "Eva  Nová", "source_document": EVA, "person_kind": "student"},
               {"id": "p2", "name": "Ján Malý", "source_document": JAN, "person_kind": "student"},
               {"id": "p3", "name": "Ivo Dlhý", "source_document": IVO, "person_kind": "student"},
               {"id": "p4", "name": "Tajný Študent", "source_document": TAJNY, "person_kind": "student"},
               {"id": "p5", "name": "Stáž Stážista", "source_document": STAZ, "person_kind": "intern"}],
    "person_documents": [],
    "theses": [{"id": "t1", "heading": "Diplomová práca 2024", "thesis_type": "diploma_thesis",
                "thesis_type_label": "Diplomová práca", "year": 2024, "title": "Chatbot pre **študentov**",
                "source_document": EVA},
               {"id": "t2", "heading": "Bakalárska práca 2022", "thesis_type": "bachelor_thesis",
                "thesis_type_label": "Bakalárska práca", "year": 2022, "title": "Rozpoznávanie reči",
                "source_document": JAN},
               {"id": "t4", "heading": "Diplomová práca 2024", "thesis_type": "diploma_thesis", "year": 2024,
                "title": "Tajná", "source_document": TAJNY}],
    "works": [{"id": "w1", "name": "Diplomový projekt 2023", "work_type": "diploma_project",
               "work_type_label": "Diplomový projekt", "year": 2023, "title": None},
              {"id": "w3", "name": "Bakalárska práca 2021", "work_type": "bachelor_thesis", "year": 2021,
               "title": "Dialógový systém RASA"}],
    "person_theses": [{"person_id": "p1", "thesis_id": "t1"}, {"person_id": "p2", "thesis_id": "t2"},
                      {"person_id": "p4", "thesis_id": "t4"}],
    "person_works": [{"person_id": "p1", "work_id": "w1"}, {"person_id": "p3", "work_id": "w3"}],
}
INDEX = {"units": [
    {"source_path": EVA, "line": 1, "kind": "supervisor", "text": "Vedúci: Ing. Daniel Hládek, PhD."},
    {"source_path": EVA, "line": 2, "kind": "fact", "text": "Rok začiatku štúdia: 2019"},
    {"source_path": EVA, "line": 3, "kind": "meeting", "meeting_id": "m1", "date": "2024-03-01",
     "text": "Stretnutie 1. 3. 2024", "work_label": "Diplomová práca 2024"},
    {"source_path": EVA, "line": 4, "kind": "status", "phase": "result", "meeting_id": "m1", "date": "2024-03-01",
     "text": "- Chatbot dosiahol F1 0,81.", "work_label": "Diplomová práca 2024"},
    {"source_path": EVA, "line": 5, "kind": "status", "phase": "planned", "text": "Doplniť testy.",
     "work_label": "Diplomová práca 2024"},
    {"source_path": JAN, "line": 1, "kind": "status", "phase": "assignment", "text": "Natrénovať model ASR."},
    {"source_path": TAJNY, "line": 1, "kind": "status", "phase": "result", "text": "Tajný výsledok."},
]}


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(cards, "_eligible", lambda unit: True)
    built = cards._build(PAYLOAD, INDEX)
    monkeypatch.setattr(cards, "all_cards", lambda: built)
    import tools.answers.planning.question_plan as question_plan
    import tools.retrieval.person_names as person_names
    monkeypatch.setattr(question_plan, "planning_catalog", lambda *_: [])
    resolved = {"eva nova": EVA, "jan maly": JAN, "ivo dlhy": IVO}

    def resolve(name, catalog):
        path = resolved.get(cards.normalized(name))
        return {"status": "ok", "matches": [{"name": name, "source_document": path}] if path else []}
    monkeypatch.setattr(person_names, "resolve_person_names", resolve)
    return built


def test_cards_hold_only_published_records_with_canonical_supervisors(data):
    assert set(data) == {EVA, JAN, IVO, STAZ}  # the unpublished profile and its result are left out
    eva = data[EVA]
    assert eva["name"] == "Eva Nová" and eva["start_year"] == 2019
    assert [w["label"] for w in eva["works"]] == ["Diplomový projekt 2023", "Diplomová práca 2024"]
    assert eva["works"][1]["title"] == "Chatbot pre študentov"
    assert eva["supervisors"] == ["Daniel Hládek"] and "supervisor_basis" not in eva
    assert [r["text"] for r in eva["result"]] == ["Chatbot dosiahol F1 0,81."]
    assert eva["plan"][0]["text"] == "Doplniť testy." and eva["meetings"][0]["notes"] == ["Chatbot dosiahol F1 0,81."]
    # The profile author is the supervisor, written once with diacritics.
    assert data[JAN]["supervisors"] == ["Daniel Hládek"] and data[JAN]["supervisor_basis"]
    assert data[IVO]["supervisors"] == ["Matúš Pleva"]
    assert data[STAZ]["kind"] == "intern" and data[STAZ]["supervisors"] == []
    assert "Tajný" not in str(data)


def test_students_filters_and_refuses_unknown_work_type(data):
    found = cards.students(tag="chatbot")
    assert [s["name"] for s in found["students"]] == ["Eva Nová", "Ivo Dlhý"] and found["count"] == 2
    assert {"tag": "chatbot", "students": 2} in found["top_tags"]
    assert [s["name"] for s in cards.students(supervisor="Hládka")["students"]] == ["Eva Nová", "Ján Malý"]
    assert [s["name"] for s in cards.students(year=2022)["students"]] == ["Ján Malý"]
    assert [s["name"] for s in cards.students(work_type="bachelor_thesis", text="rasa")["students"]] == ["Ivo Dlhý"]
    assert cards.students(kind=None, tag="robotika")["count"] == 1
    assert cards.students(tag="robotika")["status"] == "no_answer"  # interns only on request
    assert cards.students(work_type="thesis")["reason"] == "invalid_work_type"


def test_student_detail_supervisor_and_unknown_names(data):
    eva = cards.student("Eva Nová")
    assert eva["status"] == "ok" and eva["source_urls"] == ["https://wiki.test/eva"]
    assert eva["student"]["records"]["result"] == 1 and eva["student"]["latest_meetings"][0]["date"] == "2024-03-01"
    boss = cards.student("Daniela Hládka")
    assert boss["status"] == "no_answer" and boss["reason"] == "supervisor_not_student"
    assert boss["options"] == ["Daniel Hládek"]
    typo = cards.student("Eva Novaa")
    assert typo["reason"] == "unknown_person" and typo["options"] == ["Eva Nová"]
    assert cards.student("x")["reason"] == "invalid_name"


def test_graph_operations_are_fixed_and_validated(data):
    assert graph.run("MATCH (n) DETACH DELETE n")["reason"] == "invalid_operation"
    assert graph.run("tag_counts", work_type="phd")["reason"] == "invalid_work_type"
    assert graph.run("tag_counts", year=24)["reason"] == "invalid_year"
    types = graph.run("work_type_counts")
    assert types["works_total"] == 4
    assert {r["work_type"]: r["works"] for r in types["rows"]} == {
        "diploma_project": 1, "diploma_thesis": 1, "bachelor_thesis": 2}
    years = graph.run("works_by_year")
    assert [r["year"] for r in years["rows"]] == [2021, 2022, 2023, 2024]
    pairs = graph.run("shared_tag_pairs", limit=1)
    assert pairs["rows"][0]["students"] == ["Eva Nová", "Ivo Dlhý"]
    assert pairs["rows"][0]["shared_tags"] == ["chatbot", "nlp", "rasa"]
    similar = graph.run("similar_students", student="Eva Nová")
    assert [r["name"] for r in similar["rows"]] == ["Ivo Dlhý", "Ján Malý"]
    assert graph.run("similar_students", student="Daniel Hládek")["reason"] == "supervisor_not_student"
    assert graph.run("similar_students")["reason"] == "missing_student"
    assert graph.run("isolated_students")["rows"][0]["name"] == "Ján Malý"
    related = graph.run("related_tags", tag="chatbot")
    assert related["rows"][0] == {"tag": "nlp", "students": 2} and related["students"] == ["Eva Nová", "Ivo Dlhý"]
    supervisors = graph.run("supervisors")
    assert [(r["name"], r["students"]) for r in supervisors["rows"]] == [("Daniel Hládek", 2), ("Matúš Pleva", 1)]
    assert len(graph.run("tag_counts", limit=500)["rows"]) <= graph.MAX_LIMIT


@pytest.mark.parametrize("question", [
    "Ktorá práca mala podľa teba najväčší prínos?",
    "Ktorá diplomová práca je najlepšie spracovaná?",
    "Ktorá práca by si zaslúžila pokračovanie vo firme?",
    "Ktoré práce zostali nedokončené?",
])
def test_overview_questions(question):
    assert overview.is_overview(question, named=False, context=False)


@pytest.mark.parametrize("question", [
    "Ktorý vedúci viedol najviac prác?",                   # a count, answered by code
    "Ktorá práca dostala podľa teba najlepšiu známku?",    # grades are not in the wiki
    "Ktorá práca v CRZP je najlepšia?",                    # the register, not the wiki
    "Kto má prácu „Návrh a zhodnotenie chatbota“?",        # a quoted title is no evaluation
])
def test_not_overview_questions(question):
    assert not overview.is_overview(question, named=False, context=False)


def test_overview_named_person_or_context_is_never_an_overview():
    question = "Ktorá práca mala podľa teba najväčší prínos?"
    assert not overview.is_overview(question, named=True, context=False)
    assert not overview.is_overview(question, named=False, context=True)


def test_overview_keeps_to_the_topic_and_says_what_the_wiki_lacks(data):
    result = overview.overview("Ktorý chatbot mal podľa teba najlepšie výsledky?")
    assert result["count"] == 2 and result["urls"] == ["https://wiki.test/eva", "https://wiki.test/ivo"]
    assert "2 z 3" in result["text"] and "neobsahuje hodnotenie" in result["text"]
    assert overview.overview("Ktorá práca mala podľa teba najväčší prínos?")["count"] == 3


def test_unfiltered_listing_becomes_a_global_question():
    listing = "Eva Nová má prácu Diplomová práca 2024.\nJán Malý má prácu Bakalárska práca 2022."
    plan = {"intent": "metadata", "presentation": "list"}
    question = "Ktorá téma má najviac študentov?"
    assert unfiltered_listing(plan, {"answer": listing}, None, question)
    assert not unfiltered_listing({**plan, "topic": "chatbot"}, {"answer": listing}, None, question)
    assert not unfiltered_listing({**plan, "presentation": "count"}, {"answer": listing}, None, question)
    assert not unfiltered_listing(plan, {"answer": listing}, "Eva Nová", question)
    assert not unfiltered_listing(plan, {"answer": listing}, None, "Koľko študentov má prácu?")
    empty_work = {"person": None, "work_type": None, "years": [], "labels": [], "excluded_labels": [], "numbers": [],
                  "excluded_numbers": [], "unnumbered": False}
    assert unfiltered_listing({**plan, "works": [empty_work]}, {"answer": listing}, None, question)
    assert not unfiltered_listing({**plan, "works": [{**empty_work, "work_type": "diploma_thesis"}]},
                                  {"answer": listing}, None, question)
    result = global_question(question, "rag", {"index_version": {"version": "v1"}})
    assert result["status"] == "no_answer" and result["reason"] == "global_question"
    assert result["accepted_for_delivery"] is True and result["source_urls"] == []
    assert result["delivery_check"]["layer"] == "planning" and result["delivery_check"]["code"] == "not_applicable"


def test_superlative_over_topics_answered_by_a_people_list_is_a_global_question():
    question = "Ktorá oblasť má najviac diplomových prác a ktorá najviac bakalárskych?"
    people = {"status": "ok", "answer": "Adrián Baláž má diplomovú prácu.\nAndrii Holub má diplomovú prácu."}
    assert aggregate_listing(people, None, question)
    assert aggregate_listing({"status": "no_answer", "answer": "Nenašli sa."}, None,
                             "Ktorá téma má najviac študentov a ktorá je najmenej preskúmaná?")
    counts = {"status": "ok", "answer": "Najčastejšie tagy profilov v ZP Wiki:\n\n- nlp: 61 profilov\n- lm: 11 profilov"}
    assert not aggregate_listing(counts, None, "Ktoré témy sú v ZP Wiki najčastejšie?")
    assert not aggregate_listing(people, "Eva Nová", question)
    assert not aggregate_listing(people, None, "Kto má diplomovú prácu o chatbotoch?")
    assert not aggregate_listing({"status": "no_answer", "reason": "request_out_of_scope"}, None, question)
    result = global_question(question, "graphrag", {}, aggregate=True)
    assert result["reason"] == "global_question" and "počty študentov" in result["answer"]


@pytest.mark.parametrize(("term", "question", "generic"), [
    ("zdokumentovaný postup", None, True),
    ("prínos pre prax", None, True),
    ("výsledky", None, True),
    ("rozpoznávanie reči", None, False),
    ("sumarizácia textu", None, False),
    ("prínos", "Kto má tému prínos digitalizácie?", False),
])
def test_generic_topic_words(term, question, generic):
    assert generic_only(term, question) is generic


@pytest.mark.parametrize("question", [
    "Ktorá práca má najlepšie zdokumentovaný postup a výsledky?",
    "Aké datasety študenti najčastejšie používali?",
    "Ktorá téma má najviac študentov a ktorá je najmenej preskúmaná?",
    "Aké súvisiace témy má téma neurónové siete?",
])
def test_superlatives_and_topic_words_are_not_person_names(question):
    from tools.retrieval.person_names import resolve_person_names
    catalog = [{"kind": "Person", "name": "Adrián Varga", "source_document": "pages/students/2024/0/README.md"}]
    resolution = resolve_person_names(question, catalog)
    assert resolution["status"] == "ok" and not resolution.get("matches")


@pytest.fixture
def api(monkeypatch, data):
    monkeypatch.setattr(main, "embed_query", lambda _: None)
    with TestClient(main.app) as client:
        yield client


def test_agent_endpoints_need_the_key_and_strict_parameters(api):
    assert api.post("/agent/graph", json={"operation": "tag_counts"}).status_code in (401, 403)
    headers = {"X-API-Key": KEY}
    assert api.post("/agent/graph", json={"operation": "cypher"}, headers=headers).status_code == 422
    assert api.post("/agent/graph", json={"operation": "tag_counts", "query": "x"}, headers=headers).status_code == 422
    assert api.post("/agent/graph", json={"operation": "tag_counts", "limit": 99}, headers=headers).status_code == 422
    assert api.post("/agent/students", json={"work_type": "phd"}, headers=headers).status_code == 422
    ok = api.post("/agent/graph", json={"operation": "supervisors"}, headers=headers).json()
    assert ok["status"] == "ok" and ok["rows"][0]["name"] == "Daniel Hládek"
    assert api.post("/agent/students", json={"tag": "asr"}, headers=headers).json()["count"] == 1
    assert api.post("/agent/student", json={"name": "Eva Nová"}, headers=headers).json()["status"] == "ok"


def test_agent_tool_failure_is_an_honest_error(api, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("index is being rebuilt")
    monkeypatch.setattr(graph, "run", broken)
    result = api.post("/agent/graph", json={"operation": "tag_counts"}, headers={"X-API-Key": KEY}).json()
    assert result == {"status": "error", "reason": "tool_unavailable", "message": result["message"]}


def test_agent_search_returns_published_passages_with_urls(api, monkeypatch):
    import tools.rag.search_utils as search_utils
    rows = [{"title": "Eva Nová", "source_url": "https://wiki.test/eva", "heading_paths": [["DP 2024", "Výsledky"]],
             "tags": ["chatbot"], "score": 0.9, "text": "**F1** 0,81"},
            {"title": "Tajné", "source_url": "https://wiki.test/tajny", "published": False, "text": "x"}]
    seen = {}

    def search(db, query, limit, **kwargs):
        seen.update(kwargs)
        return {"results": rows}
    monkeypatch.setattr(search_utils, "search_database", search)
    result = api.post("/agent/search", json={"query": "F1 chatbot"}, headers={"X-API-Key": KEY}).json()
    assert seen["published_only"] is True
    assert result["count"] == 1 and result["source_urls"] == ["https://wiki.test/eva"]
    assert result["passages"][0]["heading"] == "DP 2024 > Výsledky" and result["passages"][0]["text"] == "F1 0,81"


def test_client_agent_request_whitelists_fields_and_endpoints(monkeypatch):
    from packages.claude import client
    sent = []

    def fake(config, endpoint, body):
        sent.append((endpoint, body))
        return {"status": "ok", "rows": [1], "source_urls": ["https://wiki.test/eva"], "debug": "PRIVATE"}
    monkeypatch.setattr(client, "request_json", fake)
    monkeypatch.setattr(client.Config, "load", classmethod(lambda cls: object()))
    result = client.agent_request("/agent/graph", {"operation": "tag_counts"})
    assert result == {"status": "ok", "rows": [1], "source_urls": ["https://wiki.test/eva"]}
    refused = client.agent_request("/answer", {"query": "x"})
    assert refused["status"] == "error" and len(sent) == 1
    monkeypatch.setattr(client, "request_json", lambda *a: {"status": "ok", "source_urls": "https://x"})
    assert client.agent_request("/agent/graph", {"operation": "tag_counts"})["status"] == "error"


def test_crzp_works_returns_people_of_several_works_in_the_given_order(api, monkeypatch):
    from tools.crzp import fetch
    first, second = "7337" + "A" * 24, "EC79" + "B" * 24
    asked = []

    def works(sids):
        asked.append(sids)
        return ({second: {"sid": second, "title": "Technológie Deep Learning", "authors": ["Olenych, Ivan"],
                          "year": 2024, "work_type": "diploma_thesis", "school": "Technická univerzita v Košiciach",
                          "supervisors": ["Szabó, Peter"], "opponents": ["Galanda, Jozef"], "keywords": ["CNN"]},
                 first: {"sid": first, "title": "Bez oponenta", "authors": ["Nová, Eva"], "supervisors": ["Novák, Peter"],
                         "url": "https://opac.crzp.sk/?fn=detailBiblioForm&sid=" + first}}, {})
    monkeypatch.setattr(fetch, "works", works)
    headers = {"X-API-Key": KEY}
    body = {"works": ["https://opac.crzp.sk/?fn=detailBiblioForm&sid=" + second, first.lower(), "nie je odkaz"]}
    result = api.post("/agent/crzp/works", json=body, headers=headers).json()
    assert asked == [[second, first]]
    assert [w["title"] for w in result["works"]] == ["Technológie Deep Learning", "Bez oponenta"]
    deep = result["works"][0]
    assert deep["supervisors"] == ["Peter Szabó"] and deep["opponents"] == ["Jozef Galanda"]
    assert deep["work_type"] == "diplomová práca" and deep["url"].endswith("sid=" + second)
    assert result["works"][1]["opponents"] == [] and result["missing"] == [{"work": "nie je odkaz", "reason": "invalid_id"}]
    assert result["status"] == "ok" and result["count"] == 2 and len(result["source_urls"]) == 2
    assert api.post("/agent/crzp/works", json={"works": []}, headers=headers).status_code == 422
    assert api.post("/agent/crzp/works", json={"works": ["x"] * 21}, headers=headers).status_code == 422
    assert api.post("/agent/crzp/works", json={"works": [first], "extra": 1}, headers=headers).status_code == 422


def test_crzp_works_not_read_in_time_are_named_with_a_hint(api, monkeypatch):
    from tools.crzp import fetch
    first, second = "7337" + "A" * 24, "EC79" + "B" * 24
    monkeypatch.setattr(fetch, "works", lambda sids: ({first: {"sid": first, "title": "Prvá"}}, {second: "crzp_slow"}))
    result = api.post("/agent/crzp/works", json={"works": [first, second]}, headers={"X-API-Key": KEY}).json()
    assert result["status"] == "ok" and [w["title"] for w in result["works"]] == ["Prvá"]
    assert result["missing"] == [{"work": second, "reason": "crzp_slow"}] and "jednom ďalšom volaní" in result["note"]


def test_mcp_shows_a_rejected_answer_as_no_answer_not_as_a_failed_call(monkeypatch):
    # A verification rejection must not show as a failed call.
    import asyncio
    from packages.claude import client, mcp_server
    rejected = client.error_result("answer_rejected")
    monkeypatch.setattr(mcp_server, "query_backend", lambda *a, **kw: dict(rejected))
    result = asyncio.run(mcp_server.zpwiki_graphrag("A bola tá práca dobrá?"))
    assert not result.isError and result.structuredContent["status"] == "no_answer"
    assert result.structuredContent["reason"] == "answer_rejected" and "zpwiki_student" in result.structuredContent["answer"]
    monkeypatch.setattr(mcp_server, "query_backend", lambda *a, **kw: client.error_result("crzp_unavailable"))
    failed = asyncio.run(mcp_server.zpwiki_crzp("Práce o sieťach"))
    assert failed.isError and failed.structuredContent["status"] == "error"  # a real failure stays one


def test_mcp_instructions_ask_for_short_replies_to_short_questions():
    from packages.claude import mcp_server
    policy = mcp_server.ANSWER_PRESENTATION_POLICY
    assert "Match the length to the question" in policy and "answer_rejected" in policy


def test_client_lets_the_crzp_works_fields_through(monkeypatch):
    from packages.claude import client
    monkeypatch.setattr(client, "request_json", lambda *a: {"status": "ok", "works": [{"title": "X"}],
                                                            "missing": [], "source_urls": [], "debug": "PRIVATE"})
    monkeypatch.setattr(client.Config, "load", classmethod(lambda cls: object()))
    result = client.agent_request("/agent/crzp/works", {"works": ["A" * 20]})
    assert result == {"status": "ok", "works": [{"title": "X"}], "missing": [], "source_urls": []}


def test_mcp_clamps_a_limit_over_20_instead_of_refusing(monkeypatch):
    import asyncio
    from packages.claude import mcp_server
    sent = []
    monkeypatch.setattr(mcp_server, "query_backend", lambda query, engine, **kw: sent.append(kw["limit"]) or
                        {"status": "error", "reason": "x"})
    monkeypatch.setattr(mcp_server, "answer_for_presentation", lambda value: value)
    asyncio.run(mcp_server.zpwiki_crzp("Práce o sieťach", limit=50))
    asyncio.run(mcp_server.zpwiki_rag("Kto robil ASR?", limit=0))
    assert sent == [20, 1]


def test_client_crzp_engine_is_answer_mode_only():
    from packages.claude import client
    assert client.query_backend("Práce o rozpoznávaní reči", "crzp", mode="retrieve")["status"] == "error"
    assert client.query_backend("Práce", "neo4j")["status"] == "error"
