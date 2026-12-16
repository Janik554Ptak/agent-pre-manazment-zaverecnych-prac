"""Conversation steps stored on the server under a short token."""
import sqlite3
import time

import pytest

from tools.answers import combined as C
from tools.answers import context_store as S
from test_combined_answers import LIST, WIKI, ask, combo  # noqa: F401 (the fixture)


@pytest.fixture(autouse=True)
def own_store(monkeypatch, tmp_path):
    monkeypatch.setenv("ANSWER_CONTEXT_FILE", str(tmp_path / "conversation_pages.sqlite"))
    monkeypatch.setenv("ANSWER_CONTEXT_STORE", "1")
    monkeypatch.setenv("SEARCH_API_KEY", "store-test-key")
    return tmp_path / "conversation_pages.sqlite"


def token(result):
    return result["conversation_context"]["token"]


def test_the_token_is_short_signed_and_the_context_stays_on_the_server():
    sealed = C.seal({"wiki": "w" * 20000, "entities": [{"n": 1, "name": "Ján Pták"}], "question": "Kto?"})
    assert sealed.startswith("zc3.") and len(sealed) <= 40
    value = C.unseal(sealed)
    assert value["wiki"] == "w" * 20000 and value["entities"][0]["name"] == "Ján Pták" and value["_step"]
    assert C.unseal(sealed[:-2] + ("aa" if not sealed.endswith("aa") else "bb")) == {"error": "invalid_context"}
    assert C.unseal(C.step_token("A" * 16)) == {"error": "expired_context"}  # genuine signature, no such step
    assert C.token_step("zc3.short.sig") is None


def test_steps_form_a_chain_and_an_edited_message_starts_a_branch(combo):
    first = ask(combo, "Kto vedie Jána Ptáka?")
    second = ask(combo, "a čo robil?", token(first))
    third = ask(combo, "a kedy?", token(second))
    chain = S.chain(C.token_step(token(third)))
    assert [step["payload"]["question"] for step in chain][-1] == "Kto vedie Jána Ptáka?" and len(chain) == 3
    branch = ask(combo, "a aké výsledky?", token(first))  # the user edited the second message
    assert len(S.chain(C.token_step(token(branch)))) == 2 and len(S.chain(C.token_step(token(third)))) == 3


def test_unused_conversations_expire_and_every_use_extends_them(combo, monkeypatch, own_store):
    first = ask(combo, "Kto vedie Jána Ptáka?")
    step = C.token_step(token(first))
    with sqlite3.connect(own_store) as db:
        db.execute("UPDATE conversations SET last_used = ?", (time.time() - 8 * 86400,))
    assert ask(combo, "a čo robil?", token(first))["reason"] == "expired_context"
    fresh = ask(combo, "Kto vedie Jána Ptáka?")
    with sqlite3.connect(own_store) as db:
        db.execute("UPDATE conversations SET last_used = ?", (time.time() - 6 * 86400,))
    assert ask(combo, "a čo robil?", token(fresh))["status"] == "ok"  # read within 7 days: extended
    with sqlite3.connect(own_store) as db:
        used = db.execute("SELECT MAX(last_used) FROM conversations").fetchone()[0]
        assert used > time.time() - 60
        assert db.execute("SELECT COUNT(*) FROM steps WHERE id = ?", (step,)).fetchone()[0] == 0  # deleted


def test_above_the_size_cap_the_least_recently_used_conversations_go(monkeypatch, own_store):
    monkeypatch.setenv("ANSWER_CONTEXT_MAX_MB", "1")
    old = C.seal({"wiki": "x" * 300_000, "question": "stará"})
    for i in range(6):
        C.seal({"wiki": "y" * 300_000, "question": f"nová {i}"})
    assert C.unseal(old) == {"error": "expired_context"} and C.unseal(C.seal({"question": "posledná"}))["question"]
    with sqlite3.connect(own_store) as db:
        pages, free, size = (db.execute(f"PRAGMA {p}").fetchone()[0] for p in ("page_count", "freelist_count", "page_size"))
    assert (pages - free) * size <= 1.2 * 1024 * 1024


def test_the_store_can_be_switched_off(monkeypatch, combo):
    monkeypatch.setenv("ANSWER_CONTEXT_STORE", "0")
    first = ask(combo, "Kto vedie Jána Ptáka?")
    assert token(first).startswith("zc2.") and ask(combo, "a čo robil?", token(first))["status"] == "ok"


def test_people_of_an_older_answer_are_found_when_the_latest_lists_none(combo):
    combo["match"] = None
    combo["deliver"] = lambda q, **kw: dict(LIST)
    listed = ask(combo, "Kto pracoval s Neo4j?")
    combo["deliver"] = lambda q, **kw: dict(WIKI)
    combo["match"] = {"name": "Ján Pták", "student": True}
    between = ask(combo, "Kto vedie Jána Ptáka?", token(listed))
    seen = []
    combo["deliver"] = lambda q, **kw: (seen.append(q), dict(WIKI))[1]
    combo["match"] = {"name": "Maksym Repka", "student": True}
    ask(combo, "a čo robil druhý z nich?", token(between))
    assert seen == ["a čo robil Maksym Repka?"]


def test_a_return_to_an_older_question_answers_in_its_context(combo):
    combo["match"] = None
    combo["deliver"] = lambda q, **kw: dict(LIST)
    listed = ask(combo, "Kto pracoval s Neo4j?")
    combo["deliver"] = lambda q, **kw: dict(WIKI)
    combo["match"] = {"name": "Ján Pták", "student": True}
    between = ask(combo, "Kto vedie Jána Ptáka?", token(listed))
    combo["match"] = None
    schools = ask(combo, "Vráť sa k otázke o Neo4j, z akých škôl sú?", token(between))
    assert "2. Maksym Repka — Technická univerzita v Košiciach" in schools["answer"]
    import packages.claude.client as client
    assert client.validated_delivery_check(schools, "Vráť sa k otázke o Neo4j, z akých škôl sú?", "rag")


def test_two_older_questions_matching_alike_are_offered(combo):
    combo["match"] = None
    combo["deliver"] = lambda q, **kw: dict(LIST)
    one = ask(combo, "Kto pracoval s Neo4j v roku 2025?")
    two = ask(combo, "Kto pracoval s Neo4j v roku 2026?", token(one))
    asked = ask(combo, "vráť sa k otázke o Neo4j", token(two))
    assert asked["status"] == "ambiguous" and "1. „Kto pracoval s Neo4j v roku 2026?“" in asked["answer"]
    seen = []
    combo["deliver"] = lambda q, **kw: (seen.append(q), dict(LIST))[1]
    chosen = ask(combo, "2", token(asked))
    assert chosen["status"] == "ok" and seen == ["Kto pracoval s Neo4j v roku 2025?"]


def test_an_expired_wiki_context_of_an_older_step_is_left_out_not_shown_as_an_error(combo):
    first = ask(combo, "Kto vedie Jána Ptáka?")
    calls = []

    def deliver(q, **kw):
        calls.append(kw.get("context_token"))
        if kw.get("context_token"):
            return {"status": "error", "reason": "expired_context", "accepted_for_delivery": False, "answer": "x",
                    "claims": [], "source_urls": [], "index_version": None, "complete": False, "truncated": False,
                    "truncation_reasons": []}
        return dict(WIKI)
    combo["deliver"] = deliver
    stepped = C.seal({"wiki": "wiki-token-of-yesterday", "question": "Kto vedie Jána Ptáka?", "entities": []})
    result = ask(combo, "a kto je jeho vedúci?", stepped)
    assert result["status"] == "ok" and calls == ["wiki-token-of-yesterday", None]
    assert first["status"] == "ok"


def test_only_a_clear_return_cue_reaches_back():
    from tools.answers.verification.context_policy import normalized
    for message in ("Vráť sa k otázke o blockchaine, z akých škôl boli?", "Späť k Hládkovi", "vráť sa k predošlej otázke",
                    "pri otázke o blockchaine, kto bol prvý?", "a pri tej predošlej otázke o RAG kto bol druhý?"):
        assert C.BACK.search(normalized(message)), message
    for message in ("Odpovedz na otázku o RAG", "Aká je odpoveď na otázku, kto viedol Ptáka?", "Kto vedie Jána Ptáka?"):
        assert not C.BACK.search(normalized(message)), message


def test_a_bare_return_to_the_previous_question_asks_the_one_before_the_latest(combo):
    seen = []
    combo["deliver"] = lambda q, **kw: (seen.append(q), dict(WIKI))[1]
    first = ask(combo, "Kto vedie Jána Ptáka?")
    second = ask(combo, "Aké technológie použil Ján Pták?", token(first))
    again = ask(combo, "vráť sa k predošlej otázke", token(second))
    assert again["status"] == "ok" and seen[-1] == "Kto vedie Jána Ptáka?"
