"""CRZP under load and fixes of the browser test, without network or model."""
import threading
import time

import pytest

from tools.crzp import fetch
from tools.crzp.answering import answer as A
from tools.crzp.answering.understand import CrzpQuery, Person, understand
from tools.crzp.source.client import CrzpUnavailable
from tools.crzp.storage.cache import CrzpStore
from test_crzp import DETAIL, crzp, found, model_reply, page, row  # noqa: F401 (crzp: fixture)


# ---------------------------------------------------------------- reading CRZP

def test_at_most_parallel_live_reads_run_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_slots", threading.BoundedSemaphore(2))
    state = {"now": 0, "most": 0}
    lock = threading.Lock()

    class Session:
        def __enter__(self): return self
        def __exit__(self, *exc): pass

        def detail_by_sid(self, sid):
            with lock:
                state["now"] += 1
                state["most"] = max(state["most"], state["now"])
            time.sleep(0.08)
            with lock:
                state["now"] -= 1
            return DETAIL.replace("C2187721", sid)

    cache = CrzpStore(tmp_path / "crzp.sqlite")
    sids = [f"{i:X}" * 16 for i in range(1, 7)]
    threads = [threading.Thread(target=fetch.detail, args=(sid,), kwargs={"session_factory": Session, "cache": cache})
               for sid in sids]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert state["most"] == 2 and all(cache.get_detail(sid) for sid in sids)  # all six read, never three at once


def test_the_same_search_asked_twice_at_once_is_read_once(tmp_path):
    sessions = []

    class Session:
        def __init__(self): sessions.append(1)
        def __enter__(self): return self
        def __exit__(self, *exc): pass

        def search(self, text, **filters):
            time.sleep(0.3)
            return page([row("Prvá")])

        def rss_links(self):
            return '<item><title>Prvá</title><link>https://opac.crzp.sk/?fn=detailBiblioForm&amp;sid=AB12</link></item>'

    cache = CrzpStore(tmp_path / "crzp.sqlite")
    results = []

    def ask():
        results.append(fetch.search("Peter Novák", session_factory=Session, cache=cache))
    first = threading.Thread(target=ask)
    first.start()
    time.sleep(0.05)  # the second question comes while the first one reads
    second = threading.Thread(target=ask)
    second.start()
    first.join()
    second.join()
    assert len(sessions) == 1 and not fetch._inflight
    assert sorted(r["cached"] for r in results) == [False, True]
    assert all(r["rows"][0]["sid"] == "AB12" for r in results)


def test_a_failed_read_wakes_the_waiting_question_which_reads_itself(tmp_path):
    calls = []

    class Session:
        def __enter__(self): return self
        def __exit__(self, *exc): pass

        def search(self, text, **filters):
            calls.append(1)
            if len(calls) == 1:
                time.sleep(0.2)
                raise CrzpUnavailable("rate_limited")
            return page([row("Prvá")])

        def rss_links(self):
            return ""

    cache = CrzpStore(tmp_path / "crzp.sqlite")
    outcome = {}

    def ask(name):
        try:
            outcome[name] = fetch.search("Peter Novák", session_factory=Session, cache=cache)["rows"][0]["title"]
        except CrzpUnavailable:
            outcome[name] = "unavailable"
    first = threading.Thread(target=ask, args=("first",))
    first.start()
    time.sleep(0.05)
    second = threading.Thread(target=ask, args=("second",))
    second.start()
    first.join()
    second.join(5)
    assert outcome == {"first": "unavailable", "second": "Prvá"} and len(calls) == 2 and not fetch._inflight


def test_only_one_background_home_page_load_runs_at_once(monkeypatch):
    monkeypatch.setenv("CRZP_PREPARE", "1")
    release, made = threading.Event(), []

    class Session:
        def __init__(self): made.append(self)
        def load_home(self): release.wait(5)
        def close(self): pass

    monkeypatch.setattr(fetch, "CrzpSession", Session)
    monkeypatch.setattr(fetch, "_prepared", [])
    monkeypatch.setattr(fetch, "_preparing", {"on": False})
    for _ in range(5):  # a burst of questions
        fetch.prepare()
    time.sleep(0.05)
    assert len(made) == 1
    release.set()
    for _ in range(100):
        if fetch._prepared:
            break
        time.sleep(0.01)
    assert len(fetch._prepared) == 1 and fetch._preparing["on"] is False
    fetch.prepare()  # a fresh prepared session: nothing more to load
    assert len(made) == 1


# ---------------------------------------------------------------- several works at once

A_SID, B_SID, C_SID, D_SID, E_SID = ("A" * 20, "B" * 20, "C" * 20, "D" * 20, "E" * 20)


def test_works_come_from_details_then_newest_searches_then_crzp(tmp_path):
    cache = CrzpStore(tmp_path / "crzp.sqlite")
    cache.put_detail(A_SID, {"sid": A_SID, "title": "Z detailu", "supervisors": ["Novák, Peter"]})
    cache.put_search("starší", {"rows": [{"sid": B_SID, "title": "Staršie hľadanie", "supervisors": []}], "total": 1})
    time.sleep(0.01)
    cache.put_search("novší", {"rows": [{"sid": B_SID, "title": "Zo zoznamu", "supervisors": ["Novák, Peter"],
                                         "opponents": ["Malý, Igor"]}], "total": 1})
    read = []

    class Session:
        def __enter__(self): return self
        def __exit__(self, *exc): pass

        def detail_by_sid(self, sid):
            read.append(sid)
            return DETAIL.replace("C2187721", sid)

    found_works, missing = fetch.works([A_SID, B_SID, C_SID, "zlé", A_SID], cache=cache, session_factory=Session)
    assert found_works[A_SID]["title"] == "Z detailu"
    assert found_works[B_SID]["title"] == "Zo zoznamu" and found_works[B_SID]["opponents"] == ["Malý, Igor"]
    assert found_works[C_SID]["opponents"] == ["Malý, Igor"] and read == [C_SID]  # only the unknown one from CRZP
    assert missing == {"zlé": "invalid_id"}
    assert cache.get_detail(C_SID) is not None  # kept for the next time


def test_crzp_refusing_stops_reading_the_remaining_works(tmp_path):
    read = []

    class Session:
        def __enter__(self): return self
        def __exit__(self, *exc): pass

        def detail_by_sid(self, sid):
            read.append(sid)
            raise CrzpUnavailable("rate_limited")

    found_works, missing = fetch.works([D_SID, E_SID], cache=CrzpStore(tmp_path / "crzp.sqlite"),
                                       session_factory=Session)
    assert not found_works and missing == {D_SID: "crzp_unavailable", E_SID: "crzp_unavailable"} and read == [D_SID]


def test_works_end_within_their_time_budget_and_name_the_rest(tmp_path):
    # Three works calls at once after an HTTP 429 must not outlast the MCP limit.
    read = []

    class Slow:
        def __enter__(self): return self
        def __exit__(self, *exc): pass

        def detail_by_sid(self, sid):
            read.append(sid)
            time.sleep(0.15)
            return DETAIL.replace("C2187721", sid)

    began = time.monotonic()
    found_works, missing = fetch.works([A_SID, B_SID, C_SID, D_SID, E_SID], cache=CrzpStore(tmp_path / "crzp.sqlite"),
                                       session_factory=Slow, budget=0.35)
    assert time.monotonic() - began < 1.0
    assert 1 <= len(found_works) < 5 and set(found_works) == set(read)
    assert set(missing) == {A_SID, B_SID, C_SID, D_SID, E_SID} - set(found_works)
    assert set(missing.values()) == {"crzp_slow"}


def test_a_wait_for_a_read_slot_ends_at_the_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(fetch, "_status", dict(fetch._status))
    fetch._slots.acquire()  # every slot busy with other reads
    try:
        began = time.monotonic()
        with pytest.raises(CrzpUnavailable, match="deadline"):
            fetch.detail(A_SID, cache=CrzpStore(tmp_path / "crzp.sqlite"), deadline=time.monotonic() + 0.2,
                         session_factory=lambda: pytest.fail("no read without a slot"))
        assert 0.15 <= time.monotonic() - began < 1.0
    finally:
        fetch._slots.release()
    assert fetch._status["last_reason"] != "deadline"  # the caller's budget is no CRZP failure


def test_a_session_past_its_deadline_sends_no_request():
    from tools.crzp.source.client import CrzpSession
    session = CrzpSession()
    session.http.request = lambda *a, **kw: pytest.fail("request after the deadline")
    session.deadline = time.monotonic() - 1
    with pytest.raises(CrzpUnavailable, match="deadline"):
        session.detail_by_sid(A_SID)
    session.close()


def test_a_slow_answer_says_the_search_is_still_running_and_goes_on(monkeypatch):
    finished = threading.Event()

    def slow(question, **kwargs):
        time.sleep(0.4)
        finished.set()
        return A._result(question, "ok", "Hotovo.")
    monkeypatch.setattr(A, "answer", slow)
    began = time.monotonic()
    result = A.answer_in_time("Koľko prác o LLM?", seconds=0.1)
    assert time.monotonic() - began < 0.3  # under the MCP client's limit, not after the whole search
    assert (result["status"], result["reason"], result["accepted_for_delivery"]) == ("no_answer", "crzp_pending", True)
    assert "ešte prebieha" in result["answer"]
    assert result["delivery_check"]["code"] == "unavailable"  # not evidence_not_found: the search goes on
    assert finished.wait(2)  # The answer itself still ends and is cached for the repeated question.


def test_an_answer_in_time_is_returned_as_it_is(monkeypatch):
    monkeypatch.setattr(A, "answer", lambda question, **kwargs: A._result(question, "ok", "Hotovo."))
    assert A.answer_in_time("Koľko prác o LLM?", seconds=1)["answer"] == "Hotovo."


# ---------------------------------------------------------------- understanding and wording

@pytest.mark.parametrize("question,school", [
    ("Koľko prác o LLM vzniklo na Technickej univerzite v Košiciach v roku 2025?", "tuke"),
    ("Koľko prác o LLM je z Technickej univerzity Košice?", "tuke"),
    ("Koľko prác o LLM bolo na Žilinskej univerzite v roku 2025?", "zu"),
    ("Koľko prác o strojovom preklade bolo na Univerzite Konštantína Filozofa v Nitre?", "ukf"),
    ("Práce o sieťach na Slovenskej technickej univerzite", "stu"),
    ("Práce o dreve na Technickej univerzite vo Zvolene", "tuzvo"),
    ("Práce o biológii na Univerzite Pavla Jozefa Šafárika", "upjs"),
    ("Koľko prác o LLM vzniklo na TUKE v roku 2025?", "tuke"),
    ("Koľko prác o LLM vzniklo v roku 2025?", None),
])
def test_a_school_is_recognized_by_its_full_name_in_any_case(question, school):
    # A named school limits the count, it must not fall back to a national one.
    assert understand(question, use_model=False).school == school


def test_a_full_school_name_is_neither_a_person_nor_a_topic():
    query = understand("Koľko prác o LLM vzniklo na Technickej univerzite v Košiciach v roku 2025?", use_model=False)
    assert query.people == [] and "llm" in query.topics
    assert not any(part in t for t in query.topics for part in ("techn", "univerzit", "kosic"))


def test_the_preposition_ku_is_no_school_but_capital_ku_is():
    assert understand("vypíš mi 10 ku každému roku", use_model=False).school is None
    assert understand("Koľko bakalárskych prác je z KU v roku 2020?", use_model=False).school == "ku"


def test_a_role_word_from_the_model_is_no_person():
    reply = {"people": [{"name": "autor", "role": "author"}], "topics": [], "title": "Meranie teploty",
             "target_role": "author", "intent": "relation"}
    query = understand("Kto je autor práce „Meranie teploty“ z roku 2019?", complete=model_reply(reply))
    assert query.people == [] and query.title == "Meranie teploty"


def test_a_missing_opponent_is_written_in_the_genitive(crzp, signed):
    crzp["result"] = found([row("Meranie teploty cez MQTT", opponents=())])
    result = A._answer("Kto bol oponent práce „Meranie teploty cez MQTT“?", complete=crzp["no_model"])
    assert "CRZP oponenta neuvádza" in result["answer"] and "oponentho" not in result["answer"]


def test_supervisor_and_opponent_asked_together_are_answered_together(crzp, signed):
    crzp["result"] = found([row("Meranie teploty cez MQTT", opponents=("Malý, Igor",))])
    both = A._answer("Kto bol vedúci a oponent práce „Meranie teploty cez MQTT“?", complete=crzp["no_model"])
    assert "Peter Novák" in both["answer"] and "Oponentom" in both["answer"] and "Igor Malý" in both["answer"]
    A._cache.clear()
    one = A._answer("Kto bol vedúci práce „Meranie teploty cez MQTT“?", complete=crzp["no_model"])
    assert "Peter Novák" in one["answer"] and "Igor Malý" not in one["answer"]


@pytest.fixture
def signed(monkeypatch):
    monkeypatch.setenv("SEARCH_API_KEY", "test-key")


def test_similar_works_of_a_supervisor_are_chosen_among_the_works_he_supervised(crzp, monkeypatch):
    from tools.retrieval import rerank
    listed = found([row("Webová aplikácia pre knižnicu", keywords=("web",)),
                    row("Konfigurácia sieťových zariadení", keywords=("siete", "ansible")),
                    row("Monitorovanie počítačových sietí", keywords=("siete", "snmp"), author="Biela, Eva"),
                    row("Siete u iného vedúceho", keywords=("siete",), supervisor="Iný, Karol")])
    asked = []
    monkeypatch.setattr(fetch, "search_deep", lambda text, **kw: asked.append((text, kw)) or listed)
    monkeypatch.setattr(rerank, "scores", lambda question, texts: [float("siet" in t.lower()) for t in texts])
    query = CrzpQuery(intent="similar", people=[Person(name="Peter Novák", role="supervisor")],
                      topics=["počítačové siete"])
    text, used = A._similar("5 najpodobnejších prác o počítačových sieťach, kde bol školiteľ Peter Novák",
                            query, found([]), [])
    lines = [line for line in text.splitlines() if line.startswith("- ")]
    assert asked[0][0] == "Peter Novák" and asked[0][1]["links"] is True
    assert "sieťových zariadení" in lines[0] or "sietí" in lines[0]
    assert len(lines) == 3 and "u iného vedúceho" not in text  # only works he supervised
    assert "viedol Peter Novák" in text and "porovnaných 3 prác" in text
