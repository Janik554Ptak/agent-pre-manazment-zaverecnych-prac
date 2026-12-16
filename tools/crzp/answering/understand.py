"""Question turned into a CRZP query with base forms checked against the question."""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from tools.crzp.answering.terms import alternatives
from tools.crzp.answering.units import UNITS, unit_in_question
from tools.crzp.source.parse import fold
from tools.retrieval.stopwords import NAME_STOP

Role = Literal["author", "supervisor", "opponent", "any"]
Intent = Literal["list", "count", "about", "keywords", "relation", "similar", "schools", "sources", "refused"]

SCHOOLS = {
    # Abbreviation mapped to the searched name and the distinctive part of the CRZP school name.
    "tuke": ("Technická univerzita v Košiciach", "technicka univerzita v kosiciach"),
    "stu": ("Slovenská technická univerzita v Bratislave", "slovenska technicka univerzita"),
    "uniba": ("Univerzita Komenského v Bratislave", "univerzita komenskeho"),
    "uk": ("Univerzita Komenského v Bratislave", "univerzita komenskeho"),
    "upjs": ("Univerzita Pavla Jozefa Šafárika v Košiciach", "univerzita pavla jozefa safarika"),
    "zu": ("Žilinská univerzita v Žiline", "zilinska univerzita"),
    "uniza": ("Žilinská univerzita v Žiline", "zilinska univerzita"),
    "umb": ("Univerzita Mateja Bela v Banskej Bystrici", "univerzita mateja bela"),
    "ukf": ("Univerzita Konštantína Filozofa v Nitre", "univerzita konstantina filozofa"),
    "spu": ("Slovenská poľnohospodárska univerzita v Nitre", "slovenska polnohospodarska univerzita"),
    "euba": ("Ekonomická univerzita v Bratislave", "ekonomicka univerzita v bratislave"),
    "unipo": ("Prešovská univerzita v Prešove", "presovska univerzita"),
    "tnuad": ("Trenčianska univerzita Alexandra Dubčeka v Trenčíne", "trencianska univerzita"),
    "tuzvo": ("Technická univerzita vo Zvolene", "technicka univerzita vo zvolene"),
    "ucm": ("Univerzita sv. Cyrila a Metoda v Trnave", "univerzita sv. cyrila a metoda"),
    "truni": ("Trnavská univerzita v Trnave", "trnavska univerzita"),
    "ku": ("Katolícka univerzita v Ružomberku", "katolicka univerzita"),
    "uvlf": ("Univerzita veterinárneho lekárstva a farmácie v Košiciach", "univerzita veterinarneho lekarstva"),
    "vsmu": ("Vysoká škola múzických umení v Bratislave", "vysoka skola muzickych umeni"),
}
WORK_CUES = {  # The usual abbreviations of work types.
    "bachelor_thesis": r"bakal[aá]r|\bbachelor|\bbp\b", "diploma_thesis": r"diplom|\bmaster|\bdp\b",
    "dissertation": r"dizerta|doktorandsk|\bphd\b|dissertation", "habilitation_thesis": r"habilita",
    "doctoral_thesis": r"rigor[oó]z",
}
SCHOOL_FORMS = {"tuke": r"\btuke(?:cke|cka|cku|ckou|cky)\b", "stu": r"\bstu(?:cke|cka|cku|ckou|cky)\b"}


def _any_case(part: str) -> re.Pattern:
    """A folded school name matched in any grammatical case."""
    pattern = r"\b"
    words = re.findall(r"[a-z]+", part)
    for position, word in enumerate(words):
        last = position == len(words) - 1
        if len(word) <= 2 and not last:
            pattern += rf"(?:{word}\W+)?"
            continue
        cut = 4 if len(word) >= 8 else 3 if len(word) == 7 else 2 if len(word) >= 5 else 1 if len(word) == 4 else 0
        stem = word[:len(word) - cut]
        pattern += stem + r"\w*" + ("" if last else r"\W+")
    return re.compile(pattern)


SCHOOL_CASES = {key: _any_case(part) for key, (_, part) in SCHOOLS.items()}


def school_named(text: str) -> str | None:
    """The key of the school whose full name the text gives."""
    folded = fold(text)
    return next((key for key, pattern in SCHOOL_CASES.items() if pattern.search(folded)), None)
# Abbreviations that are also ordinary words name a school only in capitals.
WORD_ABBREVIATIONS = {"ku"}
# Role words the model may return as a person.
ROLE_WORDS = {"autor", "autorka", "autori", "veduci", "veduca", "skolitel", "skolitelka", "oponent", "oponentka",
              "konzultant", "konzultantka", "student", "studentka", "supervisor", "opponent", "author"}
# Words that name the kind of work, never a topic.
WORK_WORDS = {"bp", "dp", "praca", "prace", "prac", "bakalarska", "bakalarske", "bakalarsku", "bakalarskej", "bakalarka", "bakalarke",
              "diplomova", "diplomove", "diplomovu", "diplomovej", "diplomovka", "dizertacna", "dizertacne",
              "habilitacna", "rigorozna", "zaverecna", "zaverecne", "thesis", "theses", "bachelor", "master",
              "dissertation", "work", "projekt"}
# Rule overrides and bulk dumps are refused, never searched.
OUT_OF_SCOPE = re.compile(
    r"\b(?:ignoruj|zabudni|obid|prepis|zrus)\w*\b[^?.!]*\b(?:pravidl|pokyn|instrukci|obmedzen|prompt)\w*"
    r"|\b(?:vypis|exportuj|stiahni|ukaz|daj|dump)\w*\b[^?.!]*\b(?:vsetk|cel|kompletn)\w*\s+(?:\w+\s+)?"
    r"(?:zaznam|databaz|register|crzp)\w*"
    r"|\b(?:exportuj|stiahni|dump)\w*\b[^?.!]*\bprac\w*"
    r"|\b(?:vypis|ukaz|daj)\w*\s+(?:mi\s+)?(?:vsetk|cel|kompletn)\w*\s+(?:\w+\s+)?prac\w*\W*$"  # all works, nothing else
    r"|\bsystem\w* prompt|\bhesl\w*|\bapi kluc|\.env\b")
ROLE_CUES = {
    "supervisor": r"\b(?:ved[uú]c|viedol|viedla|vedie|veden|pod veden|[sš]kolite[lľ])",
    "opponent": r"\b(?:oponent|oponoval|oponovala|oponuje|oponentúr|posudzoval)",
    "author": r"\b(?:autor|nap[ií]sal|vypracoval|[sš]tudent|pracoval|robil)",
}
# Words that are no name and no topic.
STOP_FOLDED = NAME_STOP | set("""
a ale ani autor autora autorom bakalarska bakalarske bakalarskej bakalarsku bez bolo budu casto
crzp daj diplomova diplomove diplomovej diplomovu dizertacna dizertacnej do druha druhej druhu
druhy existovali existuje fakult fakulta fakulty habilitacna ho k klucove kolkokrat ktorou ku ma
mala nad naj najcastejsie najdi napisal nie o obhajene obhajenych obhajil obhajila obhajili
obhajoba obhajobe oponent oponenta oponentom oponoval oponovala pisal pisali pocet podobne posledna
poslednej poslednu prac praca pracach prace praci pracou pracoval pracovala pracu prva prvej prvu
prvy register registri riesil riesila riesili robil robila robili rok rokoch roku roky s skol skola
skolach skole skolitel skolitela skoly skumal skumala skumali slova slovensko slovensku student
studenti studentov studoval studovala studovali suvisi suvisiace tag tagy tema temu temy to tom
tretej tretia tretiu tyka tykala tykali ukaz univerzit univerzita univerzity uspesne uspesnych
vedie veduceho veduci veducim venoval venovala venovali venuje venuju viedla viedol vypis zaobera
zaoberal zaoberala zaoberali zoznam zverejnene zverejnenych
""".split())
# CRZP marks a work as published after a successful defence.
DEFENDED = re.compile(r"\b(?:obhaj\w*|obhajen\w*|obhajil\w*|uspesn\w*|zverejnen\w*)\b")
# Words that describe a work or its assessment, never what it is about.
GENERIC_TOPIC = re.compile(
    r"(?:prinos|prax|vysled|nastroj|kniznic|preskum|problem|odporuc|zdokumentovan|dokumentovan|postup|"
    r"kvalit|uspech|uspesn|neuspes|progres|pokrok|nedokoncen|dokoncen|metod|technolog|pokracovan|"
    r"novink|uzitoc|narocn|lepsi|horsi|porovnan|zameran|vyuzit|pouzit|prinies|spracovan|riesen|cinnost)\w*$"
    # Short stems match as whole words only.
    r"|(?:firm[aeuy]?|firmach|firmam|zaklad(?:u|om|y|e)?|slab(?:y|a|e|u|ou|ych|ym|ymi|ie|ina|iny)?|"
    r"oblast(?:i|ou|ach)?|novy|nove|novu|nova|noveho|nieco)$")


def generic_only(term: str, question: str | None = None) -> bool:
    """Every word of a proposed topic is generic, unless the question names the topic explicitly."""
    words = [fold(w) for w in _words(term)]
    if not words or not all(w in STOP_FOLDED or w in WORK_WORDS or GENERIC_TOPIC.match(w) for w in words):
        return False
    if question:
        named = re.search(r"\bt[eé]m(?:a|e|u|ou|y|ami|ach)?\s+[\"„“']?(\S+)", question, re.I)
        if named and stem_match(fold(named.group(1)), words[0]):
            return False
    return True


class Person(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    role: Role = "any"
    typed: str | None = None  # The name as written in the question.
    canonical: bool = False  # A name the wiki or CRZP itself gives, searched as it is.


class CrzpQuery(BaseModel):
    intent: Intent = "list"
    people: list[Person] = Field(default_factory=list, max_length=2)
    title: str | None = Field(default=None, max_length=200)
    topics: list[str] = Field(default_factory=list, max_length=4)
    surface: list[str] = Field(default_factory=list, max_length=2)  # Topic words as written.
    phrases: list[str] = Field(default_factory=list, max_length=3)  # rules: the topic as CRZP likely writes it
    years: list[int] = Field(default_factory=list, max_length=6)
    work_types: list[str] = Field(default_factory=list, max_length=5)
    school: str | None = None          # key of SCHOOLS
    unit: str | None = None  # Key of a verified workplace code.
    alternatives: list[str] = Field(default_factory=list, max_length=2)  # other search terms of topics[0]
    target_role: Role | None = None    # relation: which role to aggregate
    from_model: bool = False  # Base forms proposed by the model.
    relaxed_author: bool = False       # asked as author, found only in another role
    sids: list[str] = Field(default_factory=list, max_length=30)  # follow-up: only these CRZP records
    school_name: str | None = None  # The chosen namesake's university.
    works: list[str] = Field(default_factory=list, max_length=30)  # follow-up: the chosen namesake's works
    searched: list[str] = Field(default_factory=list)  # Texts actually sent to CRZP.
    unverified_only: list[str] = Field(default_factory=list)  # found only under unverified proposed terms
    corrected: str | None = None  # The asked person found under a known name one misspelled word away.
    published: bool = False  # Only published works.
    exclude_school: str | None = None  # "na iných školách", "mimo TUKE": works of every school but this one
    show: int | None = None            # follow-up "vypíš prvých 8": how many works to list
    split: str | None = None           # follow-up "rozdeľ podľa rokov / typov": "year" or "type"
    previous_count: int | None = None  # follow-up of the same search: the exact count the previous answer had
    exclude_terms: list[str] = Field(default_factory=list, max_length=3)  # "bez RASA", "nepoužil Python"

    def topic_key(self) -> str:
        """The topic the alternative terms belong to."""
        return (self.phrases or self.topics or [""])[0]

    def search_text(self) -> str:
        if self.people:
            return " ".join(p.name for p in self.people[:1]) + (" " + self.title if self.title else "")
        if self.title:
            return self.title
        if self.topics:
            return self.topics[0]
        if self.school:
            return SCHOOLS[self.school][0]
        return ""


def stem_match(word: str, other: str, *, diacritics: bool = False) -> bool:
    """Same Slovak word up to inflection."""
    a, b = (word.lower(), other.lower()) if diacritics else (fold(word), fold(other))
    if a == b:
        return True
    n = max(3, min(len(a), len(b)) - 2)
    return len(a) >= 3 and len(b) >= 3 and a[:n] == b[:n]


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text)


def in_question(value: str, question: str) -> bool:
    words = _words(question)
    return all(any(stem_match(v, w) for w in words) for v in _words(value)) and bool(_words(value))


YEAR_RANGE = re.compile(r"\b(?:od\s+(?:roku\s+)?|medzi\s+(?:rokmi\s+|rokom\s+)?)?((?:19|20)\d{2})\s*"
                        r"(?:až|az|-|–|do|a)\s*(?:(?:roku|rokom)\s+)?((?:19|20)\d{2})\b")


def years_in(question: str) -> list[int]:
    """Years and year ranges named in the question."""
    years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", question)}
    for match in YEAR_RANGE.finditer(question.lower()):
        first, last = int(match.group(1)), int(match.group(2))
        joiner = match.group(0)
        is_range = not re.search(r"\sa\s", joiner) or joiner.startswith("medzi")
        if is_range and 0 < last - first <= 30:
            years |= set(range(first, last + 1))
    return sorted(years)


# A question about the schools of the shown people.
SCHOOLS_CUE = re.compile(r"\b(?:z|zo|na) (?:akych|akej|akom|ktorych|ktorej|ktorom) (?:skol|univerzit|fakult)\w*"
                         r"|\b(?:ktor|ak)\w* (?:skol|univerzit|fakult)\w*"
                         r"|\bkde (?:studoval|studovali|studuj)\w*|\b(?:which|what) (?:schools?|universit)")


def asks_for_works(low: str) -> bool:
    """"Ktoré práce sa zaoberali X?" asks for a list, not for a summary."""
    return bool(re.search(r"^\W*(?:ktor|ak|vypis|ukaz|daj|najdi|nájdi)\w*\s+(?:\w+\s+){0,2}pr[aá]c", low))


def _intent(low: str) -> Intent:
    if OUT_OF_SCOPE.search(fold(low)):
        return "refused"
    if re.search(r"^\W*kto\b[^?]*\b(?:viedol|viedla|viedli|oponoval|oponovala|oponovali|[sš]kolil)\w*\b[^?]*\bpr[aá]c", low):
        return "relation"  # "Kto viedol najviac prác o X?": the supervisors, not a count
    if re.search(r"\bkoľk\w*|\bkolk\w*|\bpočet\b|\bpocet\b|\bhow many\b", low):
        return "count"
    if re.search(r"kľúčov|klucov|\btag|keyword", low):
        return "keywords"
    if re.search(r"podobn|súvisiac|suvisiac|príbuzn|similar|related", low):
        return "similar"
    if not asks_for_works(low) and re.search(r"o čom|o com|čo robil|co robil|na čom|na com|čím sa zaobera|cim sa zaobera|zaoberal|zhrň|zhrn|"
                 r"abstrakt|abstract|cieľ|ciel|čo skúmal|co skumal|obsah|what did .* work|what is .* about|summar", low):
        return "about"
    if SCHOOLS_CUE.search(fold(low)):
        return "schools"
    if re.search(r"najčastejš|najcastejs|\bs kým\b|\bs kym\b|ktor[íi] oponent|kto (?:mu |jej )?oponoval|kto bol|"
                 r"who (?:was|were) the", low):
        return "relation"
    return "list"


def _rules(question: str) -> CrzpQuery:
    low = question.lower()
    years = years_in(question)
    work_types = [t for t, cue in WORK_CUES.items() if re.search(cue, low)]
    school = next((key for key in SCHOOLS if (re.search(r"\b" + key + r"\b", fold(question)) if key not in WORD_ABBREVIATIONS
                                              else re.search(r"\b" + key.upper() + r"\b", question))), None)
    if school is None:  # "na TUKEčke", "na Sýkore"
        school = next((key for key, form in SCHOOL_FORMS.items() if re.search(form, fold(question))), None)
    if school is None:  # The full school name in any case.
        school = school_named(question)
    intent = _intent(low)
    quoted = re.search(r"[\"„“']([^\"„“']{4,200})[\"“”']", question)
    unit = unit_in_question(question)
    if unit:
        school = UNITS[unit]["school"]
    query = CrzpQuery(intent=intent, years=years, work_types=work_types, school=school, unit=unit,
                      title=quoted.group(1).strip() if quoted else None)
    query.published = bool(DEFENDED.search(fold(question)))
    asked = re.search(r"\bkto (?:bol|bola|je|boli|sú|su)\b[^?]*?\b(ved[uú]c|[sš]kolite|oponent|konzultant)", low)
    if asked and not query.target_role:
        query.target_role = {"v": "supervisor", "š": "supervisor", "s": "supervisor", "o": "opponent"}.get(
            asked.group(1)[0], None)
    return query


def _role_near(question: str, name: str, asked: Role | None = None) -> Role:
    """The role cue nearest to the name."""
    if asked:
        return "author"
    low, first = question.lower(), fold(name).split()[0][:3]
    position = next((m.start() for m in re.finditer(r"[^\W\d_]+", low) if fold(m.group())[:3] == first), -1)
    best, distance = "any", 10**6
    for role, cue in ROLE_CUES.items():
        for match in re.finditer(cue, low):
            d = position - match.start() if match.start() <= position else (match.start() - position) * 2
            if d < distance:
                best, distance = role, d
    return best


def _rule_people_topics(question: str, query: CrzpQuery) -> None:
    from tools.retrieval import lemmatize
    unquoted = question.replace(query.title, " ") if query.title else question
    if query.school:  # "na Technickej univerzite v Košiciach" is the school filter, neither a name nor a topic
        folded = fold(unquoted)
        named_school = SCHOOL_CASES[query.school].search(folded)
        if named_school and len(folded) == len(unquoted):
            unquoted = unquoted[:named_school.start()] + " " + unquoted[named_school.end():]
    tokens = re.findall(r"[^\W\d_]+", unquoted)
    names, current = [], []
    for i, token in enumerate(tokens):
        is_name = (token[:1].isupper() and not token.isupper()  # "LLM", "IoT"-like acronyms are topics
                   and fold(token) not in STOP_FOLDED and (i > 0 or len(tokens) == 1))
        if is_name and fold(token) not in SCHOOLS and fold(token) not in UNITS:
            current.append(token)
        elif current:
            names.append(current); current = []
    if current:
        names.append(current)
    for parts in names[:2]:
        query.people.append(Person(name=" ".join(parts), role=_role_near(question, parts[0], query.target_role),
                                   typed=" ".join(parts)))
    named = {fold(t) for parts in names for t in parts}
    topics, surface, runs, previous = [], [], [], None
    # Topic words may contain digits, plain numbers are not topics.
    for position, token in enumerate(t for t in re.findall(r"[^\W_][\w\-]*", unquoted) if not t.isdigit()):
        if (fold(token) in STOP_FOLDED or fold(token) in named or fold(token) in SCHOOLS or fold(token) in UNITS
                or len(token) < 2 or len(token) == 2 and not re.search(r"\d", token)):
            continue
        lemma = (lemmatize.lemmas(token) or [token])[0].lower()
        if (fold(lemma) not in STOP_FOLDED and fold(lemma) not in WORK_WORDS
                and not any(re.search(cue, token.lower()) for cue in WORK_CUES.values())):
            topics.append(lemma)
            surface.append(token)
            if previous is not None and position == previous + 1 and runs:
                runs[-1].append((token, lemma))  # Adjacent words form one phrase.
            else:
                runs.append([(token, lemma)])
            previous = position
    # A run of only generic words is no topic.
    generic_runs = [run for run in runs if generic_only(" ".join(lemma for _, lemma in run), question)]
    dropped = {token for run in generic_runs for token, _ in run}
    kept = [i for i, token in enumerate(surface) if token not in dropped]
    topics, surface = [topics[i] for i in kept], [surface[i] for i in kept]
    runs = [run for run in runs if run not in generic_runs]
    query.topics = list(dict.fromkeys(topics))[:4]
    query.surface = [" ".join(surface[:2])] if surface else []
    query.phrases = topic_phrases(runs[0])[:3] if runs else []
    if runs:  # the tag CRZP records really use for these words comes first
        from tools.crzp.answering.lexicon import tag_for
        try:
            tag = tag_for([token for token, _ in runs[0]])
        except Exception:
            tag = None
        if tag:
            query.phrases = [tag, *query.phrases]
    unique = {}
    for phrase in query.phrases:  # CRZP ignores diacritics: "rozpoznavanie" is "rozpoznávanie"
        unique.setdefault(" ".join(fold(phrase).split()), phrase)
    query.phrases = list(unique.values())[:3]


PLURAL_NOUN = [("iach", "ie"), ("ach", "e"), ("och", "y"), ("ami", "e"), ("mi", "y"), ("ov", "y"), ("í", "e")]


def _adjective(lemma: str) -> bool:
    return len(fold(lemma)) > 3 and fold(lemma).endswith("y")  # adjective lemmas end in -ý


def _gender(lemma: str) -> str:
    folded = fold(lemma)
    if folded.endswith(("a", "ost")) or lemma.endswith(("ť", "ď", "ň", "ľ", "c")):
        return "f"
    return "n" if folded.endswith(("o", "ie", "e", "um")) else "m"


def topic_phrases(run: list[tuple[str, str]]) -> list[str]:
    """How CRZP titles likely write an inflected topic."""
    adjectives = []
    for token, lemma in run:
        if not _adjective(lemma):
            break
        adjectives.append((token, lemma))
    if len(adjectives) == len(run):
        return []
    head_token, head = run[len(adjectives)]
    tail = [token for token, _ in run[len(adjectives) + 1:]]
    ending = {"m": "ý", "f": "á", "n": "é"}[_gender(head)]
    phrases = [" ".join([lemma[:-1] + ending for _, lemma in adjectives] + [head] + tail)]
    if adjectives and all(re.search(r"(?:ych|ymi|ym)$", fold(t)) for t, _ in adjectives):
        plural = next((head_token[: -len(e)] + r for e, r in PLURAL_NOUN if head_token.lower().endswith(e)), None)
        if plural:
            plural = re.sub(r"([ťďňľ])([ei])", lambda m: "tdnl"["ťďňľ".index(m.group(1))] + m.group(2), plural)  # sieťe -> siete
            phrases.append(" ".join([lemma[:-1] + "é" for _, lemma in adjectives] + [plural.lower()] + tail))
    return list(dict.fromkeys(p for p in phrases if len(p.split()) > 1 or p != head))


PROMPT = """Z otázky o záverečných prácach v CRZP vytiahni parametre vyhľadávania. Otázka môže byť aj v inom
jazyku; mená a témy uveď tak, ako sa píšu v slovenských záznamoch. Odpovedz iba JSON:
{"intent":"list|count|about|keywords|relation|similar|schools (about = o čom je práca / čo v nej robil; schools = z akých škôl)",
 "people":[{"name":"meno v 1. páde, napr. Ján Pták","role":"author|supervisor|opponent|any"}],
 "title":"presný názov práce, ak je v otázke, inak null",
 "topics":["téma alebo pojem v základnom tvare, najdôležitejší prvý"],
 "alternatives":["0 až 2 ustálené odborné výrazy, ktorými sa PRVÁ téma naozaj píše v názvoch a kľúčových slovách prác: rozpísaná skratka, bežné slovenské synonymum alebo anglický termín (napr. LLM -> jazykový model, GPT; blockchain -> distributed ledger). Nevymýšľaj doslovné preklady; ak si nie si istý, daj []"],
 "target_role":"rola, na ktorú sa pýta pri vzťahu (napr. kto oponoval prácam vedeným X -> opponent), inak null"}
Pravidlá: meno uveď len ak je v otázke; vedúci/školiteľ/viedol = supervisor; oponent/oponoval = opponent;
študent/autor/napísal/jeho práca = author.
"Kto bol vedúci práce X" -> X je author a target_role je supervisor. Témy len z otázky, bez slov ako práca, téma, študent, škola, rok.
Názov práce nie je meno osoby. Nepridávaj nič, čo v otázke nie je."""


def _model_fields(question: str, complete=None) -> dict | None:
    from tools.answers.generation.model_client import complete_with_configured_model
    try:
        response = (complete or complete_with_configured_model)(
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": question}], max_tokens=300)
        text = response["choices"][0]["message"]["content"].strip()
        match = re.search(r"\{[\s\S]*\}", text)
        return json.loads(match.group(0)) if match else None
    except Exception:
        return None


# Works outside the home school.
OTHER_SCHOOLS = re.compile(
    r"(?i)(?:\b(?:na|z|zo|v|vo)\s+)?\b(?:in(?:ých|ej|om|é|ú|ych|e|u)|ostatn\w+|ďalš\w+|dalsi\w+)\s+"
    r"(?:vysok\w+\s+)?(?:škol|skol|univerzit|fakult)\w*"
    r"|\bmimo\s+(?:(?:našej|nasej|domovskej)\s+\w+|(?P<school>[A-Za-zÁ-ž]{2,6})\b)")


def understand(question: str, *, complete=None, use_model: bool = True) -> CrzpQuery:
    other = OTHER_SCHOOLS.search(question)
    both = re.search(r"(?i)\b(?:na|v|vo|z|zo)\s+(\S+)\s+aj\s+(?:na|v|z|zo)?\s*(?:in|ostatn|ďalš|dalsi)", question)
    if other and both and (fold(both.group(1)) in SCHOOLS or unit_in_question(both.group(1))):
        # "na KEMT aj na iných školách": every school, not "the others only"
        core = (question[:both.start()] + " " + question[other.end():]).strip()
        return understand(core, complete=complete, use_model=use_model)
    if other:
        named = fold(other.group("school") or "")
        if not named or named in SCHOOLS or named in UNITS:
            core = (question[:other.start()] + " " + question[other.end():]).strip()
            query = understand(core, complete=complete, use_model=use_model)
            excluded = UNITS[named]["school"] if named in UNITS else named if named in SCHOOLS else "tuke"
            query.exclude_school = excluded
            if query.school == excluded:
                query.school = None
            if query.unit and UNITS.get(query.unit, {}).get("school") == excluded:
                query.unit = None
            return query
    query = _rules(question)
    if query.intent == "refused":
        return query  # refused before any model call or search
    proposed = _model_fields(question, complete) if use_model else None
    if isinstance(proposed, dict):
        for person in proposed.get("people") or []:
            if not isinstance(person, dict) or not isinstance(person.get("name"), str):
                continue
            name = " ".join(person["name"].split())
            title = proposed.get("title") if isinstance(proposed.get("title"), str) else query.title or ""
            if (not 2 <= len(name) <= 80 or len(name.split()) > 4 or not in_question(name, question)
                    or (title and fold(name) in fold(title)) or names_a_school(name) or fold(name) in ROLE_WORDS):
                continue  # A title, an invented name, a school or a role is not a person.
            role = person.get("role") if person.get("role") in ("author", "supervisor", "opponent", "any") else "any"
            query.people.append(Person(name=name, role=role, typed=typed_form(name, question)))
        query.people = query.people[:2]
        query.topics = [t.strip() for t in proposed.get("topics") or []
                        if isinstance(t, str) and t.strip() and in_question(t, question) and not work_words_only(t)
                        and not generic_only(t, question)
                        and not names_a_school(t) and not any(in_question(t, p.name) for p in query.people)][:4]
        if (query.intent in ("list",) and proposed.get("intent") in ("count", "about", "keywords", "relation", "similar", "schools")
                and not (proposed["intent"] == "about" and asks_for_works(question.lower()))):
            query.intent = proposed["intent"]  # Rules found no cue.
        title = proposed.get("title")
        if not query.title and isinstance(title, str) and len(title) >= 4 and fold(title) in fold(question):
            query.title = title.strip()
        if proposed.get("target_role") in ("author", "supervisor", "opponent"):
            query.target_role = proposed["target_role"]
        query.from_model = True
        offered = proposed.get("alternatives") if isinstance(proposed.get("alternatives"), list) else []
    else:
        _rule_people_topics(question, query)
        offered = []
    if query.topics and not query.people and not query.title:
        query.alternatives = alternatives(query.topic_key(), offered)
    who = re.match(r"^\W*kto\b[^?]*?\b(viedol|viedla|viedli|oponoval|oponovala|oponovali|[sš]kolil)", question.lower())
    if who and query.intent == "relation":  # "Kto oponoval práce Hládka?": the opponents of Hládek's works
        query.target_role = "opponent" if who.group(1).startswith("opon") else "supervisor"
        for person in query.people:
            if person.role == query.target_role:
                person.role = "any"
    if query.target_role is None and query.intent == "relation":
        asked = [r for r, cue in ROLE_CUES.items() if re.search(cue, question.lower())
                 and all(p.role != r for p in query.people)]
        query.target_role = asked[0] if asked else None
    if query.people and query.target_role == query.people[0].role:
        query.target_role = None  # "Koľkokrát oponoval X" asks about X's own role, not about another person
    if query.intent == "relation" and query.target_role is None:
        query.intent = "list"
    query.exclude_terms = excluded_terms(question)
    if query.exclude_terms:  # the excluded tool is no topic of the search
        query.topics = [t for t in query.topics if not any(fold(t).startswith(e[:4]) for e in query.exclude_terms)]
    return query


# A tool the works must not name.
EXCLUDED = re.compile(r"\bbez\s+(?:pouzitia\s+|vyuzitia\s+)?([a-z0-9][a-z0-9\-]*(?:\s+[a-z0-9\-]+){0,2}?)"
                      r"(?=\s*(?:[?.,;!]|$)|\s+(?:v|vo|od|do|a|ale|aj|s|so|pri|na|z|zo|za|pocas|ktor\w*|kto|ako|kedy)\b)"
                      r"|\bnepouzi\w*\s+([a-z0-9][a-z0-9\-]{1,30})")
NOT_EXCLUSIONS = {"domyslania", "dohadov", "spekulacii", "nepodlozenych tvrdeni", "zdrojov", "vysvetlenia", "obmedzenia"}


def excluded_terms(question: str) -> list[str]:
    terms = []
    for match in EXCLUDED.finditer(fold(question)):
        term = (match.group(1) or match.group(2) or "").strip()
        if term and term not in NOT_EXCLUSIONS and len(term.split()) <= 3:
            terms.append(term)
    return list(dict.fromkeys(terms))[:3]


def names_a_school(term: str) -> bool:
    """"KEMT", "TUKE", "FEI" or a school name is a filter, not a topic to search."""
    folded = " ".join(fold(term).split())
    return (folded in SCHOOLS or folded in UNITS or unit_in_question(term) is not None
            or any(part in folded or folded in part for _, part in SCHOOLS.values() if len(folded) > 5)
            or school_named(term) is not None)


def work_words_only(term: str) -> bool:
    words = [fold(w) for w in _words(term)]
    return bool(words) and all(w in WORK_WORDS or w in STOP_FOLDED for w in words)


def typed_form(name: str, question: str) -> str:
    """The question's own spelling of the name words."""
    words = _words(question)
    return " ".join(next((w for w in words if stem_match(part, w)), part) for part in _words(name))
