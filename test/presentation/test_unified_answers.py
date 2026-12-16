"""One answer from both sources: direct first sentence, no source labels, one work once, newest first."""
import pytest

from tools.answers.presentation import unified as U
from tools.answers.verification.context_policy import normalized

PROFILE = "https://zp.test/students/2023/ronald_dorko"
UNITS = [
    {"person": "Ronald Dorko", "source_path": "pages/students/2023/ronald_dorko/README.md", "kind": "supervisor",
     "phase": "unknown", "work_label": None, "text": "Vedúci: Matúš Pleva", "line": 3},
    {"person": "Ronald Dorko", "source_path": "pages/students/2023/ronald_dorko/README.md", "kind": "context",
     "phase": "unknown", "work_label": "Bakalárska práca 2026", "text": "Možné ciele:", "line": 8},
    {"person": "Ronald Dorko", "source_path": "pages/students/2023/ronald_dorko/README.md", "kind": "context",
     "phase": "unknown", "work_label": "Bakalárska práca 2026", "text": "- Vytvoriť skórovací systém pre súťaže.", "line": 9},
    {"person": "Ronald Dorko", "source_path": "pages/students/2023/ronald_dorko/README.md", "kind": "result",
     "phase": "result", "work_label": "Bakalárska práca 2026", "text": "- Hotová prvá verzia aplikácie.",
     "record_date": "2026-03-01", "line": 20},
]
CRZP_ROW = {"title": "Skórovací online systém pre robotické súťaže", "year": 2026, "work_type": "bachelor_thesis",
            "authors": ["Dorko, Ronald"], "supervisors": ["Pleva, Matúš"], "opponents": ["Kupcová, Eva"],
            "school": "Technická univerzita v Košiciach FEI", "url": "https://opac.test/1"}


@pytest.fixture
def data(monkeypatch):
    works = {"Ronald Dorko": [{"type": "bachelor_thesis", "heading": "Bakalárska práca 2026", "year": 2026,
                                 "title": "Skórovací online systém pre robotické súťaže", "source": "wiki",
                                 "url": PROFILE}],
             "Dominik Telegdi": [{"type": "team_project", "heading": "Tímový projekt 2019", "year": 2019, "title": "Rešerš",
                               "source": "wiki", "url": "https://zp.test/telegdi"},
                              {"type": "diploma_thesis", "heading": "Diplomová práca 2022", "year": 2022,
                               "title": "Neurónový strojový preklad", "source": "wiki", "url": "https://zp.test/telegdi"}]}
    people = {"Ronald Dorko": {"name": "Ronald Dorko", "person_kind": "student", "start_year": 2023, "url": PROFILE},
              "Dominik Telegdi": {"name": "Dominik Telegdi", "person_kind": "student", "url": "https://zp.test/telegdi"}}
    monkeypatch.setattr(U, "catalog", lambda: {"people": people, "works": works})
    monkeypatch.setattr(U, "registry_rows", lambda person: [])  # not the local register cache
    monkeypatch.setenv("NAME_FORMS_MODEL", "0")  # the rules, no model call
    monkeypatch.setattr("tools.answers.presentation.names.spelled", lambda name: name)
    monkeypatch.setattr(U, "units", lambda person: [u for u in UNITS if u["person"] == person])
    monkeypatch.setattr("tools.knowledge.sources.profile_authors", lambda: {})
    monkeypatch.setattr("tools.answers.combined.same_person_work", lambda person, row: False)


def test_the_supervisor_is_one_sentence_from_both_sources(data):
    works = U.person_works("Ronald Dorko", [CRZP_ROW])
    assert len(works) == 1 and works[0]["row"] is CRZP_ROW  # the same work in both sources is one work
    out = U.supervisors("Ronald Dorko", works, normalized("Kto je vedúci práce Ronalda Dorka?"))
    assert out["text"] == ("Vedúcim bakalárskej práce Ronalda Dorka „Skórovací online systém pre robotické súťaže“ "
                           "(2026) je Matúš Pleva.")
    assert out["urls"] == [PROFILE, "https://opac.test/1"]


def test_only_the_start_year_is_said(data):
    assert U.start_year("Ronald Dorko")["text"] == "Ronald Dorko začal študovať v roku 2023."


def test_works_are_listed_newest_first_with_a_crzp_only_work_marked(data):
    other = {**CRZP_ROW, "title": "Vyučbový chatbot", "year": 2019, "authors": ["Telegdi, Dominik"],
             "supervisors": ["Ondáš, Stanislav"], "url": "https://opac.test/2"}
    text = U.works_list("Dominik Telegdi", U.person_works("Dominik Telegdi", [other]))["text"]
    assert text.startswith("Dominik Telegdi má tieto práce:")
    assert text.index("Diplomová práca (2022)") < text.index("Tímový projekt (2019)")
    assert "Vyučbový chatbot" in text and "Nie je isté, že ide o tú istú osobu" in text
    assert "CRZP" not in text and "ZP Wiki" not in text


def test_about_a_work_names_its_title_and_goals(data):
    text = U.about("Ronald Dorko", U.person_works("Ronald Dorko"), normalized("O čom je práca Ronalda Dorka?"))["text"]
    assert text.startswith("Bakalárska práca Ronalda Dorka (2026) sa volá „Skórovací online systém")
    assert "- Vytvoriť skórovací systém pre súťaže." in text and "- Hotová prvá verzia aplikácie." in text


def test_a_meeting_answer_starts_with_a_sentence_and_has_plain_points(monkeypatch):
    monkeypatch.setattr(U, "tasks_of", lambda person, when: [])  # the record itself has no "Úlohy:" section
    monkeypatch.setattr(U, "backlog_of", lambda person, when: [])
    wiki = ("**Andrii Holub — Diplomová práca 2027**\nPosledný záznam s úplným dátumom: 2026-10-16.\n\n"
            "- Zaznamenaný výsledok: Použitý je AMI korpus.\n\n- Priebežný stav: Aplikuje sa RAG prompting.\n\n"
            "- Úloha zo stretnutia: Pridať citácie.")
    text = U.meeting("Andrii Holub", wiki, normalized("Čo riešil Andrii Holub na poslednom stretnutí?"), False)
    assert text.startswith("Andrii Holub na poslednom stretnutí 16.10.2026 riešil:")
    assert "- Použitý je AMI korpus." in text and "Zaznamenaný" not in text and "Priebežný" not in text
    tasks = U.meeting("Andrii Holub", wiki, normalized("a aké úlohy dostal?"), True)
    assert tasks == "Na stretnutí 16.10.2026 dostal tieto úlohy:\n\n- Pridať citácie."
    monkeypatch.setattr(U, "tasks_of", lambda person, when: ["Pridajte možnosť „citácie“."])
    tasks = U.meeting("Andrii Holub", wiki, normalized("a aké úlohy dostal?"), True)
    assert tasks == "Na stretnutí 16.10.2026 dostal tieto úlohy:\n\n- Pridajte možnosť „citácie“."  # the record's own points


def test_tools_of_one_work_are_merged_once_from_both_sources(data):
    wiki = "X vo svojej bakalárskej práci „Grafová databáza“ podľa záznamov využíva: streamlit, neo4J (začína), Python."
    crzp = "X vo svojej bakalárskej práci „Grafová databáza“ (2026) využíva: Neo4j, Streamlit, Cypher."
    text = U.methods("Ronald Dorko", [], wiki, crzp)["text"]
    assert text == "Ronald Dorko vo svojej bakalárskej práci „Grafová databáza“ využíva: Streamlit, Neo4j, Python, Cypher."


def test_a_work_under_two_wordings_of_its_title_is_one_sentence_without_a_crash(data):
    # The twin check reads only the lead of each kept pair.
    wiki = ("X vo svojej bakalárskej práci „Skórovací online systém pre robotické súťaže“ využíva: Python, Django.\n"
            "X vo svojej bakalárskej práci „Skórovací systém pre robotické súťaže online“ využíva: Docker.")
    crzp = "X vo svojej bakalárskej práci „Skórovací online systém pre robotické súťaže“ využíva: PostgreSQL."
    text = U.methods("Ronald Dorko", [], wiki, crzp)["text"]
    assert text.count("využíva") == 1 and "PostgreSQL" in text and "Django" in text


def test_names_in_genitive_and_source_labels_removed():
    g = U.rule_genitive  # the fallback without the model
    assert g("Ronald Dorko") == "Ronalda Dorka" and g("Simona Kováčová") == "Simony Kováčovej"
    assert g("Kristián Pokorný") == "Kristiána Pokorného" and g("Daniel Hládek") == "Daniela Hládka"
    text = U.strip_sources("Odpoveď.\n\nV CRZP (Centrálny register záverečných prác):\n\n- práca\n\n**1. A** (ZP Wiki)")
    assert "CRZP" not in text and "ZP Wiki" not in text


def test_inline_register_links_move_to_the_sources_line():
    text = U.strip_sources("Našlo sa 2 prác:\n\n- A — „X“ (2022) · [CRZP](https://opac.test/1)\n- B — „Y“ (2022) · "
                           "[CRZP](https://opac.test/2)\n\nZdroje: https://opac.test/1")
    assert "[CRZP]" not in text and text.endswith("Zdroje: https://opac.test/1, https://opac.test/2")


def test_the_conversation_token_is_compressed_and_still_read(monkeypatch):
    from tools.answers import combined as C
    monkeypatch.setenv("SEARCH_API_KEY", "k")
    monkeypatch.setenv("ANSWER_CONTEXT_STORE", "0")  # the long signed token without the server store
    token = C.seal({"wiki": "w" * 20000, "entities": []})
    assert token.startswith("zc2.") and len(token) < 16000 and C.unseal(token)["wiki"] == "w" * 20000
    monkeypatch.setenv("ANSWER_CONTEXT_STORE", "1")  # A short step token by default, the old token is still read.
    short = C.seal({"wiki": "w" * 20000, "entities": []})
    assert short.startswith("zc3.") and len(short) < 50 and C.unseal(short)["wiki"] == "w" * 20000
    assert C.unseal(token)["wiki"] == "w" * 20000


def test_name_forms_from_the_model_are_checked_and_kept(monkeypatch, tmp_path):
    from tools.answers.presentation import names
    monkeypatch.setenv("NAME_FORMS_MODEL", "1")
    monkeypatch.setattr(names, "_file", lambda: tmp_path / "name_forms.json")
    monkeypatch.setattr(names, "_cache", {})
    good = names.NameForms(gender="male", genitive="Ronalda Dorka", dative="Ronaldovi Dorkovi",
                           accusative="Ronalda Dorka", locative="Ronaldovi Dorkovi", instrumental="Ronaldom Dorkom")
    bad = good.model_copy(update={"genitive": "pána Ronalda Dorka"})  # an extra word
    assert names.valid("Ronald Dorko", good) and not names.valid("Ronald Dorko", bad)
    calls = []
    monkeypatch.setattr("tools.answers.generation.synthesis._call", lambda *a, **k: calls.append(1) or good)
    monkeypatch.setattr(names, "spelled", lambda name: name)
    assert names.case("Ronald Dorko", "genitive") == "Ronalda Dorka"
    assert names.case("Ronald Dorko", "instrumental") == "Ronaldom Dorkom" and len(calls) == 1  # asked once
    assert "Ronaldovi Dorkovi" in (tmp_path / "name_forms.json").read_text(encoding="utf-8")


def test_a_name_without_diacritics_takes_the_register_spelling(monkeypatch):
    from tools.answers.presentation import names
    monkeypatch.setattr(names, "_spellings", lambda: {"ronald dorko": "Ronald Dorko", "daniel hladek": "Daniel Hládek"})
    assert names.spelled("Ronald Dorko") == "Ronald Dorko" and names.spelled("Daniel Hladek") == "Daniel Hládek"
    assert names.spelled("Ján Pták") == "Ján Pták" and names.spelled("Valerii Pecko") == "Valerii Pecko"


def test_a_respelled_or_undeclined_name_is_rejected():
    from tools.answers.presentation import names
    base = dict(gender="male", dative="Jakubovi Mazurovi", accusative="Jakuba Mazura", locative="Jakubovi Mazurovi")
    assert names.valid("Jakub Mazur", names.NameForms(genitive="Jakuba Mazura", instrumental="Jakubom Mazurom", **base))
    assert not names.valid("Jakub Mazur", names.NameForms(genitive="Jakuba Mazura", instrumental="Jakubom Mazuzom", **base))
    assert not names.valid("Jakub Mazur", names.NameForms(genitive="Jakub Mazur", instrumental="Jakubom Mazurom", **base))
    assert names.fits("Hládek", "Hládka") and names.fits("Dorko", "Dorka") and not names.fits("Andrii", "Andrija")


def test_two_theses_are_offered_before_naming_the_supervisor_and_one_is_answered(data):
    works = [{"type": "diploma_thesis", "heading": "Diplomová práca 2026", "year": 2026, "title": "Znalostné grafy",
              "source": "wiki", "url": PROFILE},
             {"type": "bachelor_thesis", "heading": "Bakalárska práca 2024", "year": 2024, "title": "Dialógový systém",
              "source": "wiki", "url": PROFILE}]
    asked = U.roles("Ronald Dorko", works, normalized("Kto je vedúci práce Ronalda Dorka?"))
    assert [o["type"] for o in asked["options"]] == ["diploma_thesis", "bachelor_thesis"]
    assert asked["text"].endswith("Pri ktorej práci chceš vedieť vedúceho?") and "1. diplomová práca (2026)" in asked["text"]
    one = U.roles("Ronald Dorko", works, normalized("Kto je vedúci diplomovej práce Ronalda Dorka?"))
    assert one["text"].startswith("Vedúcim diplomovej práce Ronalda Dorka „Znalostné grafy“ (2026)")


def test_the_opponent_comes_from_the_register_in_one_sentence(data):
    works = U.person_works("Ronald Dorko", [CRZP_ROW])
    out = U.roles("Ronald Dorko", works, normalized("Kto bol oponentom bakalárskej práce Ronalda Dorka?"))
    assert "Oponentkou bakalárskej práce Ronalda Dorka „Skórovací online systém pre robotické súťaže“ (2026)" in out["text"]
    assert out["text"].endswith("Eva Kupcová.")


def test_the_backlog_of_the_meeting_is_listed_with_its_tasks(monkeypatch):
    profile = ("Stretnutie 27.10.2026\n\nÚlohy:\n\n- Porozprávajte sa s Olehom.\n\nZásobník úloh:\n\n- Preložte dataset do "
               "slovenčiny.\n\nStretnutie 2.10.2026\n\nZásobník úloh:\n\n- Iná staršia úloha.\n")
    path = "pages/students/2022/x/README.md"
    monkeypatch.setattr(U, "catalog", lambda: {"people": {}, "works": {}, "texts": {path: profile}})
    monkeypatch.setattr(U, "units", lambda person: [{"kind": "meeting", "record_date": "2026-10-27", "line": 1,
                                                     "text": "Stretnutie 27.10.2026", "source_path": path}])
    assert U.backlog_of("Valerii Pecko", "27.10.2026") == ["Preložte dataset do slovenčiny."]
    wiki = "Úlohy zo stretnutia 2026-10-27:\n- Porozprávajte sa s Olehom."
    text = U.meeting("Valerii Pecko", wiki, normalized("a aké úlohy dostal?"), True)
    assert text.endswith("Do zásobníka úloh zo stretnutia 27.10.2026 patrí:\n\n- Preložte dataset do slovenčiny.")
    assert "Iná staršia úloha" not in text  # the backlog of another meeting


def test_tasks_come_from_the_records_task_section_never_from_its_progress(monkeypatch):
    # the index joins overlapping chunks: the task section is cut in the first one and whole in the next
    profile = ("Stretnutie 22.10.2026\n\nStav:\n\n- Databáza ADC spracovaná do grafu.\n\nÚlohy:\n\n- Pridajte dávkovanie."
               "\n\nDokument: Oleh Ritter\nSekcia: Diplomová práca 2027\n\nÚlohy:\n\n- Pridajte dávkovanie.\n\n"
               "- Dajte dáta na školský server.\n\nZásobník úloh:\n\n- Zverejnite dataset.\n")
    path = "pages/students/2022/oleh/README.md"
    monkeypatch.setattr(U, "catalog", lambda: {"people": {}, "works": {}, "texts": {path: profile}})
    monkeypatch.setattr(U, "units", lambda person: [{"kind": "meeting", "record_date": "2026-10-22", "line": 1,
                                                     "text": "Stretnutie 22.10.2026", "source_path": path}])
    assert U.tasks_of("Oleh Ritter", "22.10.2026") == ["Pridajte dávkovanie.", "Dajte dáta na školský server."]
    wiki = "Podľa zápisu zo stretnutia 22.10.2026:\n\nStav:\n- Databáza ADC spracovaná do grafu."  # the model wrote no tasks
    text = U.meeting("Oleh Ritter", wiki, normalized("a aké úlohy dostal?"), True)
    assert "- Pridajte dávkovanie.\n- Dajte dáta na školský server." in text and "ADC" not in text.split("Do zásobníka")[0]
    assert text.endswith("- Zverejnite dataset.")
    undated = "**Oleh Ritter — Diplomová práca 2027**\n\nPlánované úlohy:\n- Databáza ADC spracovaná do grafu."
    text = U.meeting("Oleh Ritter", undated, normalized("a aké úlohy dostal?"), True)  # the newest meeting of the record
    assert text.startswith("Na stretnutí 22.10.2026 dostal tieto úlohy:") and "ADC spracovaná" not in text.split("Do zásobníka")[0]
    monkeypatch.setattr(U, "catalog", lambda: {"people": {}, "works": {}, "texts": {path: "Stretnutie 22.10.2026\n\nStav:\n- X.\n"}})
    assert U.meeting("Oleh Ritter", wiki, normalized("a aké úlohy dostal?"), True) == "Pri stretnutí 22.10.2026 nie sú zapísané úlohy."


def test_at_most_eight_tools_and_the_rest_on_request(data):
    tools = ", ".join(f"Nástroj{i}" for i in range(11))
    out = U.methods("Ronald Dorko", [], f"X vo svojej bakalárskej práci „Systém“ využíva: {tools}.", "")
    assert out["text"].endswith("Nástroj7 (uvedených 8 z 11).") and out["rest"] == ["Nástroj8", "Nástroj9", "Nástroj10"]
    assert out["offer"] == "Ďalších technológií a metód je ešte 3. Chceš vidieť aj zvyšné?"


def _crzp_thesis(kind, year, title, supervisor, opponent=None):
    return {"source": "crzp", "type": kind, "year": year, "title": title, "urls": [f"https://opac.test/{kind}"],
            "row": {"supervisors": [supervisor], "opponents": [opponent] if opponent else [], "url": f"https://opac.test/{kind}"}}


def test_a_question_naming_both_theses_gets_both_in_one_sentence(monkeypatch):
    monkeypatch.setattr(U, "catalog", lambda: {"people": {}, "works": {}, "texts": {}})
    monkeypatch.setattr(U, "units", lambda person: [])
    assert U.asked_types(normalized("kto bol vedúcim u bp a kto je teraz u dp")) == ["bachelor_thesis", "diploma_thesis"]
    works = [_crzp_thesis("bachelor_thesis", 2025, "IoT dáta", "Galajda, Pavol", "Hládek, Daniel"),
             _crzp_thesis("diploma_thesis", 2099, "Agent", "Hládek, Daniel")]
    both = U.roles("Ján Pták", works, normalized("kto bol vedúcim práce Jána Ptáka u bp a kto je teraz u dp"))
    assert both["text"] == ("Vedúcim bakalárskej práce Jána Ptáka „IoT dáta“ (2025) bol Pavol Galajda a vedúcim jeho "
                            "diplomovej práce „Agent“ (2099) je Daniel Hládek.")
    opponents = U.roles("Ján Pták", works, normalized("Kto bol oponentom bakalárskej a diplomovej práce Jána Ptáka?"))
    assert opponents["text"] == ("Oponentom bakalárskej práce Jána Ptáka „IoT dáta“ (2025) bol Daniel Hládek. Jeho diplomová "
                                 "práca „Agent“ (2099) ešte nebola odovzdaná, oponent sa určuje až pri odovzdaní.")
    assert "?" in U.roles("Ján Pták", works, normalized("Kto je vedúci Jána Ptáka?"))["text"]  # none named: which one?


def test_a_tuke_thesis_whose_year_fits_the_studies_is_the_students(monkeypatch):
    monkeypatch.setattr(U, "catalog", lambda: {"people": {"Ján Pták": {"start_year": 2022}}, "works": {}, "texts": {}})
    row = {"authors": ["Pták, Ján"], "school": "Technická univerzita v Košiciach 1040 104005"}
    bachelor = {"type": "bachelor_thesis", "year": 2025}
    assert U.fits_studies("Ján Pták", row, bachelor, [])
    assert not U.fits_studies("Ján Pták", row, {"type": "bachelor_thesis", "year": 2019}, [])  # before the studies
    assert not U.fits_studies("Ján Pták", {**row, "school": "Žilinská univerzita v Žiline"}, bachelor, [])  # elsewhere
    assert not U.fits_studies("Ján Pták", row, bachelor, [{"source": "wiki", "type": "bachelor_thesis"}])  # wiki has one


def test_one_thesis_and_a_newer_running_project_both_answer_who_leads(monkeypatch):
    monkeypatch.setattr(U, "catalog", lambda: {"people": {}, "works": {}, "texts": {}})
    monkeypatch.setattr(U, "units", lambda person: [])
    monkeypatch.setattr(U, "_role_people", lambda person, work, role, text: ["Daniel Hládek"] if work["source"] == "wiki"
                        else ["Ľubomír Doboš"])
    works = [{"source": "wiki", "type": "diploma_project", "year": 2026, "title": "Grafové vyhľadávanie"},
             _crzp_thesis("bachelor_thesis", 2025, "5G", "Doboš, Ľubomír")]
    out = U.roles("Ján Veselý", works, normalized("Kto je vedúci práce Jána Veselého?"))
    assert out["text"] == ("Vedúcim diplomového projektu Jána Veselého „Grafové vyhľadávanie“ (2026) je Daniel Hládek a "
                           "vedúcim jeho bakalárskej práce „5G“ (2025) bol Ľubomír Doboš.")


def test_the_title_of_an_untyped_work_lists_a_running_project_with_the_thesis(monkeypatch):
    monkeypatch.setattr(U, "catalog", lambda: {"people": {}, "works": {}, "texts": {}})
    works = [{"source": "wiki", "type": "diploma_project", "year": 2026, "title": "Grafové vyhľadávanie"},
             _crzp_thesis("bachelor_thesis", 2025, "5G", "Doboš, Ľubomír")]
    out = U.work_title("Ján Veselý", works, normalized("Aký názov má práca Jána Veselého?"))
    assert out["text"].startswith("Ján Veselý má tieto práce (od najnovšej):")
    assert out["text"].index("Grafové vyhľadávanie") < out["text"].index("5G")
    one = U.work_title("Ján Veselý", works, normalized("Ako sa volá bakalárska práca Jána Veselého?"))
    assert one["text"] == "Názov bakalárskej práce Jána Veselého (2025) je „5G“."


def test_one_category_of_several_people_is_one_sentence_and_roster_rows_are_clean():
    from tools.answers.presentation.finalize import same_category
    from tools.knowledge.roster import _no_topic, _shown
    text = same_category("A B: uvedená kategória je **dp2027**.\nC D: uvedená kategória je **dp2027**.")
    assert text == "Kategóriu **dp2027** majú: A B, C D."
    assert _no_topic("18.2.2022") and _no_topic("Návrh na zadanie bakalárskej práce:") and not _no_topic("Neurónový NER")
    assert _shown("1. [ ] Použite [TUKE Cloud](https://cloud.tuke.sk/).") == "Použite TUKE Cloud."
