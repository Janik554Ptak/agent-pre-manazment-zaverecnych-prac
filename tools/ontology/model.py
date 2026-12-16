"""Ontology of the ZP agent, one shared description of the classes, relations and values the whole system uses."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OntClass:
    id: str
    label: str  # Slovak label.
    parent: str | None = None  # Parent class.
    graph: tuple[str, ...] = ()  # Node labels in Neo4j.
    crzp: str | None = None  # Work type in CRZP.
    wiki: str | None = None  # Work type or kind of person in the wiki.
    note: str = ""


@dataclass(frozen=True)
class OntProperty:
    id: str
    label: str
    domain: str
    range: str  # Class or data type.
    graph: tuple[str, ...] = ()      # Relationship types in Neo4j.
    extraction: str | None = None    # Extraction predicate.
    crzp: str | None = None          # CRZP record field.
    wiki: str | None = None          # Wiki field or line.
    note: str = ""


@dataclass(frozen=True)
class Concept:
    """SKOS-style topic with a preferred name, synonyms and broader concepts."""
    id: str
    pref: str
    alt: tuple[str, ...] = ()
    broader: tuple[str, ...] = ()


@dataclass
class Ontology:
    classes: dict[str, OntClass]
    properties: dict[str, OntProperty]
    enums: dict[str, dict[str, str]]  # Enum mapped to its values and their Slovak descriptions.
    concepts: dict[str, Concept] = field(default_factory=dict)

    def subclasses(self, cls: str) -> set[str]:
        """The class and every class below it."""
        out, grew = {cls}, True
        while grew:
            more = {c.id for c in self.classes.values() if c.parent in out} - out
            grew, out = bool(more), out | more
        return out

    def is_a(self, cls: str, ancestor: str) -> bool:
        return cls in self.subclasses(ancestor)

    def work_class(self, work_type: str | None, *, crzp: bool = False) -> str | None:
        """The class of a work type as the wiki or the register writes it."""
        key = "crzp" if crzp else "wiki"
        return next((c.id for c in self.classes.values() if getattr(c, key) == work_type), None)


def _classes() -> list[OntClass]:
    C = OntClass
    return [
        # ---- People
        C("Person", "osoba", graph=("Person", "KnowledgePerson"), note="každý človek zo ZP Wiki alebo registra CRZP"),
        C("Student", "študent", "Person", wiki="student", note="profil pages/students/<rok>/<meno>/"),
        C("Intern", "stážista", "Person", wiki="intern", note="profil pages/interns/<meno>/ (IAESTE, Erasmus)"),
        C("Academic", "pedagóg", "Person", graph=("DocumentAuthor", "KnowledgeAdvisor"),
          note="vedúci, oponent alebo konzultant; autor profilovej stránky študenta je jeho vedúci (konvencia KEMT)"),
        # ---- Works
        C("Work", "práca", graph=("Work", "KnowledgeWork"), note="záverečná práca alebo projekt"),
        C("Thesis", "záverečná práca", "Work", graph=("Thesis",)),
        C("BachelorThesis", "bakalárska práca", "Thesis", wiki="bachelor_thesis", crzp="bachelor_thesis"),
        C("DiplomaThesis", "diplomová práca", "Thesis", wiki="diploma_thesis", crzp="diploma_thesis"),
        C("DoctoralThesis", "dizertačná práca", "Thesis", wiki="doctoral_thesis", crzp="dissertation"),
        C("RigorousThesis", "rigorózna práca", "Thesis", wiki="rigorous_thesis", crzp="doctoral_thesis",
          note="CRZP volá rigoróznu prácu doctoral_thesis"),
        C("HabilitationThesis", "habilitačná práca", "Thesis", wiki="habilitation_thesis", crzp="habilitation_thesis"),
        C("Project", "projekt", "Work", note="nie je záverečná práca; v CRZP nie je"),
        C("BachelorProject", "bakalársky projekt", "Project", wiki="bachelor_project"),
        C("DiplomaProject", "diplomový projekt", "Project", wiki="diploma_project"),
        C("TeamProject", "tímový projekt", "Project", wiki="team_project"),
        C("ResearchProject", "vedecký projekt", "Project", wiki="research_project"),
        C("FinalInternship", "záverečná stáž", "Work", crzp="final_internship", note="len v CRZP"),
        C("OtherMonograph", "iná práca", "Work", crzp="other_monography", note="len v CRZP"),
        # ---- Sources and their parts
        C("Document", "dokument ZP Wiki", graph=("Document",), note="stránka wiki (profil, téma, projekt)"),
        C("ProfilePage", "profil osoby", "Document"),
        C("TopicPage", "tematická stránka", "Document", note="pages/topics/"),
        C("ProjectPage", "stránka projektu", "Document", note="pages/projects/"),
        C("RegisterRecord", "záznam CRZP", note="metadáta práce z registra (názov, osoby, škola, rok, kľúčové slová)"),
        C("School", "škola", note="vysoká škola alebo fakulta z CRZP"),
        C("Workplace", "pracovisko", "School", note="katedra (napr. KEMT, kód 104005)"),
        C("Category", "kategória", graph=("Category",), note="napr. dp2027, bp2019, iaeste"),
        C("Keyword", "kľúčové slovo (tag)", graph=("Keyword",), note="tag profilu alebo kľúčové slovo práce v CRZP"),
        C("Topic", "téma / pojem", graph=("Topic", "KnowledgeConcept", "KnowledgeTopic"),
          note="pojem zo zdroja; synonymá a širšie pojmy v časti concepts"),
        # ---- Profile content
        C("Evidence", "záznam (dôkaz)", graph=("KnowledgeEvidence",),
          note="jedna doslovná jednotka profilu s riadkami, fázou a rozsahom sekcie"),
        C("Meeting", "stretnutie", "Evidence", note="záznam „Stretnutie d.m.rrrr“ (jednotka druhu meeting)"),
        C("Activity", "činnosť", graph=("KnowledgeActivity", "KnowledgeAction"), note="čo osoba robila (graf aktivít)"),
        C("RelationAssertion", "tvrdenie o vzťahu", graph=("KnowledgeRelation",),
          note="extrahovaný vzťah subjekt–predikát–objekt s citátom"),
        C("StateRecord", "stav indexu", graph=("KnowledgeState",), note="prevádzkový záznam verzie, nie poznatok"),
    ]


def _properties() -> list[OntProperty]:
    P = OntProperty
    return [
        # ---- Metadata graph
        P("hasDocument", "má dokument", "Person", "Document", graph=("HAS_DOCUMENT",)),
        P("authoredDocument", "je autorom dokumentu", "Academic", "Document", graph=("AUTHORED_DOCUMENT",),
          wiki="taxonomy.author", note="autor profilu študenta = jeho vedúci; pri inom dokumente nie"),
        P("inCategory", "patrí do kategórie", "Document", "Category", graph=("IN_CATEGORY",), wiki="taxonomy.category"),
        P("hasKeyword", "má kľúčové slovo", "Document", "Keyword", graph=("HAS_KEYWORD",), wiki="taxonomy.tag"),
        P("describes", "opisuje tému", "Document", "Topic", graph=("DESCRIBES",)),
        P("authored", "je autorom práce", "Person", "Thesis", graph=("AUTHORED",), crzp="authors"),
        P("hasWork", "má prácu", "Person", "Work", graph=("HAS_WORK",)),
        P("evidencedBy", "je doložená", "Work", "Document", graph=("EVIDENCED_BY",),
          note="v metadátovom grafe práca -> dokument; v obsahovom práca alebo tvrdenie -> záznam"),
        # ---- Roles in a work
        P("supervisedBy", "vedúci práce", "Work", "Academic", graph=("SUPERVISED_BY",), crzp="supervisors",
          wiki="Vedúci: / taxonomy.author"),
        P("opposedBy", "oponent práce", "Thesis", "Academic", crzp="opponents", note="len v CRZP"),
        P("consultedBy", "konzultant práce", "Work", "Academic", graph=("CONSULTED_BY",), wiki="Konzultant:"),
        P("documentsRole", "dokladá rolu", "Evidence", "Academic", graph=("DOCUMENTS_ROLE",)),
        # ---- Content knowledge graph
        P("hasMeeting", "má stretnutie", "Work", "Meeting", graph=("HAS_MEETING",)),
        P("recordedAt", "zaznamenané pri stretnutí", "Evidence", "Meeting", graph=("RECORDED_AT",)),
        P("hasEvidence", "má záznam", "Person", "Evidence", graph=("HAS_EVIDENCE",)),
        P("attributedTo", "pripísané osobe", "Evidence", "Person", graph=("ATTRIBUTED_TO",)),
        P("hasStatusRecord", "má záznam o ukončení", "Work", "Evidence", graph=("HAS_STATUS_RECORD",)),
        P("hasActivity", "má činnosť", "Work", "Activity", graph=("HAS_ACTIVITY",)),
        P("supportedBy", "podložené záznamom", "Activity", "Evidence", graph=("SUPPORTED_BY",)),
        P("performed", "vykonal", "Person", "Activity", graph=("PERFORMED",)),
        P("onTopic", "na tému", "Activity", "Topic", graph=("ON_TOPIC",)),
        P("withTool", "s nástrojom", "Activity", "Topic", graph=("WITH_TOOL",)),
        P("mentions", "spomína pojem", "Evidence", "Topic", graph=("ABOUT",)),
        P("subject", "subjekt tvrdenia", "RelationAssertion", "Topic", graph=("SUBJECT",)),
        P("object", "objekt tvrdenia", "RelationAssertion", "Topic", graph=("OBJECT",)),
        # ---- Predicates of extracted assertions
        P("uses", "používa", "Topic", "Topic", extraction="uses", note="metóda, nástroj, dataset alebo model"),
        P("evaluates", "vyhodnocuje", "Topic", "Topic", extraction="evaluates"),
        P("produces", "vytvára", "Topic", "Topic", extraction="produces"),
        P("about", "týka sa", "Topic", "Topic", extraction="about"),
        # ---- Concepts
        P("broader", "širší pojem", "Topic", "Topic", note="hierarchia tém (concepts)"),
        P("altLabel", "synonymum", "Topic", "xsd:string", note="skupina zo synonyms.py"),
        # ---- Data properties
        P("name", "meno", "Person", "xsd:string", wiki="title", crzp="authors"),
        P("personKind", "druh osoby", "Person", "enum:person_kind", wiki="cesta profilu"),
        P("startYear", "rok začiatku štúdia", "Student", "xsd:gYear", wiki="rok začiatku štúdia / Začiatok štúdia"),
        P("workType", "typ práce", "Work", "enum:work_type", wiki="nadpis sekcie", crzp="work_type"),
        P("workYear", "rok práce", "Work", "xsd:gYear", wiki="rok v nadpise sekcie", crzp="year",
          note="rok práce nie je dátum stretnutia ani rok začiatku štúdia"),
        P("title", "názov", "Work", "xsd:string", wiki="Názov: / Téma:", crzp="title"),
        P("published", "zverejnená v CRZP", "RegisterRecord", "xsd:boolean", crzp="published",
          note="nezverejnená práca nemusí byť obhájená"),
        P("school", "škola", "RegisterRecord", "School", crzp="school"),
        P("workplace", "pracovisko", "RegisterRecord", "Workplace", crzp="school_unit"),
        P("recordKeyword", "kľúčové slovo záznamu", "RegisterRecord", "Keyword", crzp="keywords"),
        P("meetingDate", "dátum stretnutia", "Meeting", "xsd:date", wiki="Stretnutie d.m.rrrr"),
        P("phase", "fáza", "Evidence", "enum:phase"),
        P("sectionScope", "rozsah sekcie", "Evidence", "enum:section_scope"),
        P("unitKind", "druh jednotky", "Evidence", "enum:unit_kind"),
        P("actorStatus", "väzba na osobu", "Evidence", "enum:actor_status"),
        P("recordDate", "dátum záznamu", "Evidence", "xsd:date"),
        P("eventDate", "dátum udalosti", "Evidence", "xsd:date", note="plán ani zadanie nemajú dátum vykonania"),
    ]


ENUMS = {
    "phase": {"assignment": "zadanie", "planned": "plán", "progress": "priebeh", "result": "výsledok",
              "administrative": "administratíva", "unknown": "neurčené"},
    "section_scope": {"profile": "profil", "work": "práca", "meeting_note": "poznámka zo stretnutia",
                      "followup_task": "úloha na ďalšie stretnutie", "backlog": "zásobník úloh",
                      "future_period": "budúce obdobie", "example": "príklad", "references": "literatúra"},
    "unit_kind": {"assignment": "zadanie", "plan": "plán", "progress": "priebeh", "result": "výsledok",
                  "topic": "téma", "context": "kontext", "meeting": "stretnutie", "work_record": "záznam práce",
                  "reference": "odkaz", "supervisor": "vedúci", "consultant": "konzultant", "lifecycle": "ukončenie"},
    "actor_status": {"explicit_owner": "vlastník profilu (výslovne)", "profile_context": "vlastník profilu (z kontextu)",
                     "explicit_other": "iná osoba", "uncertain": "neisté", "not_applicable": "neuplatňuje sa"},
    "role": {"author": "autor", "supervisor": "vedúci", "opponent": "oponent", "consultant": "konzultant"},
    "person_kind": {"student": "študent", "intern": "stážista"},
    "extraction_decision": {"knowledge": "poznatok", "irrelevant": "nepodstatné", "uncertain": "neisté"},
}

# Broader concepts between synonym groups, only unambiguous relations added by a person.
BROADER = {
    "konvolučná neurónová sieť": ("neurónová sieť",),
    "rekurentná neurónová sieť": ("neurónová sieť",),
    "neurónová sieť": ("strojové učenie",),
    "hlboké učenie": ("strojové učenie",),
    "strojové učenie": ("umelá inteligencia",),
    "GraphRAG": ("RAG",),
    "strojový preklad": ("spracovanie prirodzeného jazyka",),
    "sumarizácia": ("spracovanie prirodzeného jazyka",),
    "rozpoznávanie pomenovaných entít": ("spracovanie prirodzeného jazyka",),
    "analýza sentimentu": ("spracovanie prirodzeného jazyka",),
    "oprava gramatiky": ("spracovanie prirodzeného jazyka",),
    "generovanie otázok": ("spracovanie prirodzeného jazyka",),
    "spracovanie prirodzeného jazyka": ("umelá inteligencia",),
    "počítačové videnie": ("umelá inteligencia",),
}


def concept_id(pref: str) -> str:
    import re
    import unicodedata
    plain = unicodedata.normalize("NFKD", pref).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", plain).strip("_")


def _concepts() -> dict[str, Concept]:
    """One concept per reviewed synonym group."""
    from tools.retrieval.synonyms import GROUPS
    ids = {group[0]: concept_id(group[0]) for group in GROUPS}
    return {ids[g[0]]: Concept(ids[g[0]], g[0], tuple(g[1:]), tuple(ids[b] for b in BROADER.get(g[0], ()) if b in ids))
            for g in GROUPS}


def build() -> Ontology:
    return Ontology({c.id: c for c in _classes()}, {p.id: p for p in _properties()}, ENUMS, _concepts())


ONTOLOGY = build()
