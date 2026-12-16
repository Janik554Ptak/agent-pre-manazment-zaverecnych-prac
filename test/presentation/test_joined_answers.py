"""A wiki set joined with the register and every asked fact of a work."""
import pytest

from tools.answers.presentation import unified as U
from tools.answers.verification.context_policy import normalized
from tools.retrieval.person_names import name_token_variants


def _row(kind, year, title, author, supervisor="Hládek, Daniel", opponent="Staš, Ján",
         school="Technická univerzita v Košiciach"):
    return {"title": title, "year": year, "work_type": kind, "authors": [author], "supervisors": [supervisor],
            "opponents": [opponent], "school": school, "url": f"https://opac.test/{title[:3]}"}


WORKS = {
    "Ana Nová": [{"type": "bachelor_thesis", "year": 2025, "title": "Chatbot", "source": "wiki", "heading": "Bakalárska práca 2025",
                  "row": _row("bachelor_thesis", 2025, "Chatbot", "Nová, Ana", opponent="Pleva, Matúš")}],
    "Ben Starý": [{"type": "bachelor_thesis", "year": 2024, "title": "Dialóg", "source": "wiki", "heading": "Bakalárska práca 2024",
                   "row": _row("bachelor_thesis", 2024, "Dialóg", "Starý, Ben")}],
    "Cyril Malý": [{"type": "diploma_project", "year": 2027, "title": "Agent", "source": "wiki", "heading": "Diplomový projekt"}],
}
PAGES = [{"name": n, "url": f"https://zp.test/{n.split()[1]}", "kind": "student", "start_year": y, "tags": ["chatbot"],
          "categories": []} for n, y in (("Ana Nová", 2022), ("Ben Starý", 2021), ("Cyril Malý", 2022))]


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(U, "wiki_pages", lambda: PAGES)
    monkeypatch.setattr(U, "person_works", lambda person, rows=None: [dict(w) for w in WORKS.get(person, [])])
    monkeypatch.setattr(U, "catalog", lambda: {"people": {p["name"]: p for p in PAGES}, "works": WORKS})
    monkeypatch.setattr("tools.answers.presentation.names.spelled", lambda name: name)
    monkeypatch.setattr(U, "genitive", lambda name: name)
    monkeypatch.setattr(U, "units", lambda person: [])


def test_a_tag_set_keeps_the_type_year_role_and_the_excluded_person(data):
    listed = U.set_join("Ktorí študenti s tagom chatbot obhájili bakalársku prácu v roku 2025 a kto im robil oponenta?")
    assert "1 z 3" in listed["text"] and "Ana Nová" in listed["text"] and "oponent: Matúš Pleva" in listed["text"]
    assert "Ben Starý" not in listed["text"] and "https://opac.test/Cha" in listed["urls"]
    counted = U.set_join("Koľko študentov s tagom chatbot má v CRZP obhájenú bakalársku prácu?")
    assert "2 z 3" in counted["text"]
    excluded = U.set_join("Ktorí študenti s tagom chatbot obhájili bakalársku prácu, pri ktorej oponentom nebol Matúš Pleva?")
    assert "Ben Starý" in excluded["text"] and "Ana Nová —" not in excluded["text"] and "nebol Matúš Pleva," in excluded["text"]
    none = U.set_join("Ktorí študenti s tagom chatbot obhájili bakalársku prácu v roku 2025, pri ktorej oponentom nebol Matúš Pleva?")
    assert none["text"].startswith("Žiadny z 3") and "Ana Nová má takú prácu, ale oponentom bol Matúš Pleva" in none["text"]
    assert "https://opac.test/Cha" in none["urls"]
    started = U.set_join("Kto bol oponentom bakalárskej práce študenta, ktorý začal študovať v roku 2021 a má tag chatbot?")
    assert "Ben Starý" in started["text"] and "Ján Staš" in started["text"] and "Ana" not in started["text"]


def test_a_set_question_without_register_facts_or_about_one_person_is_not_joined(data):
    assert U.set_join("Ktorí študenti majú tag chatbot a kto je ich vedúci?") is None
    assert U.set_join("Má Ana Nová tag chatbot a kto jej oponoval?", "Ana Nová") is None


def test_every_asked_fact_of_a_work_is_answered(data):
    works = WORKS["Ana Nová"]
    low = normalized("Pre Anu Novú: názov bakalárskej práce, vedúci, oponent, rok obhajoby a škola.")
    text = U.work_card("Ana Nová", works, low)["text"]
    for part in ("„Chatbot“", "Vedúci: Daniel Hládek", "Oponent: Matúš Pleva", "Rok: 2025",
                 "Škola: Technická univerzita v Košiciach"):
        assert part in text
    assert U.work_card("Ana Nová", works, normalized("Kto bol oponentom bakalárskej práce Any Novej?")) is None
    assert U.work_card("Ana Nová", works, normalized("Kedy mala Ana Nová posledné stretnutie a aké boli výsledky?")) is None


def test_a_school_the_thesis_is_not_from_is_corrected(data):
    out = U.school_premise("Ana Nová", WORKS["Ana Nová"], "Prečo Ana Nová obhájila bakalársku prácu na Žilinskej univerzite?")
    assert out["text"].startswith("Predpoklad otázky nesedí") and "Technická univerzita v Košiciach" in out["text"]
    assert U.school_premise("Ana Nová", WORKS["Ana Nová"],
                            "Obhájila Ana Nová bakalársku prácu na Technickej univerzite v Košiciach?") is None


def test_students_with_the_same_opponent(data):
    out = U.same_opponent("Ben Starý", normalized("Ktorí študenti mali pri bakalárskej práci rovnakého oponenta ako Ben Starý?"))
    assert "Ján Staš" in out["text"] and "Ana Nová" not in out["text"]


def test_an_adjectival_surname_has_its_case_forms():
    assert {"bocskaiho", "bocskaimu", "bocskaim"} <= name_token_variants("bocskai")
    assert "rakocziho" in name_token_variants("rakoczi")


def test_wiki_students_met_by_a_role_person_of_the_register(data):
    out = U.wiki_student_role("Kto viedol bakalársku prácu študenta zo ZP Wiki, ktorému v roku 2025 oponoval Matúš Pleva?")
    assert "Ana Nová" in out["text"] and "viedol Daniel Hládek" in out["text"] and "https://opac.test/Cha" in out["urls"]
    members = U.wiki_members("Koľko bakalárskych prác viedol Daniel Hládek v roku 2024 a ktorí z jeho študentov sú v ZP Wiki?")
    assert "Ben Starý" in members["text"] and "Ana" not in members["text"]
    checked = U.defended_years("Ana Nová", "Obhájila Ana Nová bakalársku prácu v roku 2025 a diplomovú v roku 2027?")
    assert checked["text"].startswith("Nie celkom.") and "v roku 2025" in checked["text"] and "v registri nemá" in checked["text"]


def test_one_thesis_in_two_records_and_a_project_defended_as_the_thesis(monkeypatch):
    wiki = {"Eva Biela": [
        {"type": "bachelor_thesis", "year": 2025, "title": None, "source": "wiki", "heading": "Bakalárska práca 2025"},
        {"type": "bachelor_thesis", "year": 2024, "title": "Korekcia textu", "source": "wiki", "heading": "Bakalárska práca 2024"},
        {"type": "research_project", "year": 2021, "title": "Dialógový systém pomocou RASA framework", "source": "wiki",
         "heading": "Vedecký projekt 2021"}]}
    rows = [_row("bachelor_thesis", 2024, "Korekcia textu", "Biela, Eva", opponent="Pleva, Matúš"),
            _row("bachelor_thesis", 2025, "Korekcia textu", "Biela, Eva", opponent="Tóth, Kristián"),
            _row("diploma_thesis", 2023, "Slovenský dialógový systém pomocou RASA frameworku", "Biela, Eva")]
    monkeypatch.setattr(U, "catalog", lambda: {"people": {"Eva Biela": {"name": "Eva Biela"}}, "works": wiki})
    monkeypatch.setattr(U, "registry_rows", lambda person: rows)
    monkeypatch.setattr(U, "genitive", lambda name: name)
    monkeypatch.setattr("tools.answers.presentation.names.spelled", lambda name: name)
    works = U.person_works("Eva Biela")
    opponent = U.roles("Eva Biela", works, normalized("Kto bol oponentom bakalárskej práce Evy Bielej?"))["text"]
    assert "Kristián Tóth" in opponent and "(2025)" in opponent  # the newer record, the register's year
    thesis = U.roles("Eva Biela", works, normalized("Kto bol oponentom diplomovej práce Evy Bielej?"))["text"]
    assert "Ján Staš" in thesis and "(2023)" in thesis
    title = U.work_title("Eva Biela", works, normalized("Zhoduje sa názov diplomovej práce Evy Bielej v ZP Wiki s názvom v CRZP?"))
    assert "v CRZP „Slovenský dialógový systém pomocou RASA frameworku“" in title["text"] and "nezhodujú" in title["text"]
