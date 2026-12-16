"""Conservative catalog-bound person resolution shared by both retrieval engines."""

from __future__ import annotations

from collections import defaultdict
import re
import sqlite3
import unicodedata
from contextlib import closing
from tools.retrieval.stopwords import NAME_STOP


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFKD", value).casefold()
    return " ".join(
        re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c)))
    )


def name_token_variants(token: str) -> set[str]:
    variants = {token}
    if len(token) < 3:
        return variants
    irregular = {
        "peter": ("petra", "petrovi", "petrom"),
        "pavol": ("pavla", "pavlovi", "pavlom"),
        "frantisek": ("frantiska", "frantiskovi", "frantiskom"),
    }
    variants.update(irregular.get(token, ()))
    if token.endswith(('ii', 'yi')):
        variants.add(token + 'ho')
    elif token.endswith('i') and len(token) >= 4:
        # Case forms of an adjectival surname.
        variants.update(token + s for s in ('ho', 'mu', 'm'))
    if token.endswith("ova"):
        variants.update(token[:-1] + s for s in ("ej", "u", "ou"))
    elif token.endswith("y"):
        variants.update(token[:-1] + s for s in ("eho", "emu", "ym", "ych"))
    elif token.endswith("a"):
        variants.update(token[:-1] + s for s in ("y", "e", "u", "ou", "ovi", "om"))
    elif token.endswith("o"):
        variants.update(token[:-1] + s for s in ("a", "ovi", "om"))
    else:
        variants.update(token + s for s in ("a", "ovi", "om"))
        if re.search(r"[^aeiouy](?:ek|ec|ok)$", token) and len(token) >= 5:
            # A fleeting vowel in the surname.
            stem = token[:-2] + token[-1]
            variants.update(stem + s for s in ("a", "ovi", "om"))
    return variants


def _distance(a: str, b: str) -> int:
    """Optimal string alignment distance, including adjacent transpositions."""
    rows = [list(range(len(b) + 1))]
    for i, left in enumerate(a, 1):
        row = [i]
        for j, right in enumerate(b, 1):
            value = min(row[-1] + 1, rows[-1][j] + 1, rows[-1][j - 1] + (left != right))
            if i > 1 and j > 1 and left == b[j - 2] and a[i - 2] == right:
                value = min(value, rows[-2][j - 2] + 1)
            row.append(value)
        rows.append(row)
    return rows[-1][-1]


def _score(words: list[str], canonical: list[str]) -> int | None:
    if len(words) != len(canonical):
        return None
    scores = []
    for actual, expected in zip(words, canonical):
        if actual == expected:
            scores.append(0)
        elif actual in name_token_variants(expected):
            scores.append(1)
        else:
            if (
                not actual.isalpha()
                or not expected.isalpha()
                or min(len(actual), len(expected)) < 3
            ):
                return None
            cap = 2 if min(len(actual), len(expected)) >= 8 else 1
            forms = name_token_variants(expected)
            distance = min(
                (_distance(actual, form) for form in forms if abs(len(actual) - len(form)) <= cap),
                default=cap + 1,
            )
            if distance > cap:
                return None
            scores.append(10 + distance)
    # Never assemble a person from two approximate tokens.
    if sum(s >= 10 for s in scores) > 1 or all(s >= 10 for s in scores):
        return None
    return sum(scores)


_STOP = NAME_STOP | set(  # Shared stop words plus the words of this place.
    """
    a aktualne ale autor autora bolo budu dalej dalsi dalsich dalsie dalsiu do dokument dokumenty
    experimenty kategorie kategoriu klucove ma mala malo metody najdi nazov nazv nazvy o obaja
    obidvaja opis osoba osobach osobe osobu osoby plan pokrocil pokrocili pomenuj popis porovnaj
    praca prace pracu predtym prislusne problemy projekt projekty rok rokoch roku s slova slovo
    stav student studenti studentov tag tagy temu temy teraz urobil urobit uved uvedte vedie viedol
    vtedy vyber vymenuj vypis vysledky zisti
    tema temou teme temach temami tematika tematiku tematiky riesia robia
    """.split()
)
# Activity verbs and pronouns that occupy a person slot but are never names.
_NON_NAME = re.compile(
    r"(?:pracoval|robil|venoval|zaoberal|riesil|vytvoril|vytvaral|pouzival|pouzil|skusal|vyskusal|"
    r"implementoval|programoval|trenoval|dotrenoval|testoval|skumal|experimentoval|navrhol|spracoval|"
    r"zameral|dosiahol|urobil|spravil|pripravil|oznacoval|anotoval|mal|bol|chcel|mohol|zacal|skoncil)"
    r"(?:a|o|i|y)?|tohto|tento|tomto|toho|tejto|tych|tymto|sebou|nieco|niecim|nejak\w*|aj|uz|este|tiez|vobec"
    r"|ktor(?:a|e|i|y|u|om|ej|ych|ymi)|ak(?:a|e|i|y|u|om|ej|ych)|co|com|cim|coho|kde|kedy|preco|jeho|jej|ich|svoj\w*"
    # Plural past or present verb endings that no catalog name has.
    r"|\w{3,}(?:ali|ili|eli|yli|uli|uju|aju)"
    # A superlative or a quantity is never a name.
    r"|naj\w{2,}|viac|menej"
)


def _generic(word: str) -> bool:
    return word in _STOP or word.startswith(
        (
            "diplomov",
            "bakalarsk",
            "dizertacn",
            "timov",
            "zaverecn",
            "dokument",
            "praci",
            "suvisi",
            "patriac",
            "osob",
            "student",
            "kandidat",
            "kategori",
            "zameran",
            "ciel",
            "vysled",
            "priebeh",
            "pouz",
            "experiment",
            "problem",
            "metod",
            "riesen",
            "system",
            "vyhladav",
            "inform",
            "studij",
            "databaz",
            "zdroj",
            "prehlad",
            "presn",
            "postup",
            "hodnot",
            "technol",
            "zadani",
            "uloh",
            "spaja",
            "evidov",
            "veden",
            "veduc",
            "konzult",
            "skolitel",
            "ukonc",
            "skonc",
            "uspes",
            "neuspes",
            "obhaj",
            "studium",
            "studia",
            "stretnut",
            "posledn",
        )
    )


def _identity(row: dict) -> tuple:
    return (
        normalize(row["name"]),
        row.get("kind", "Person"),
        row.get("source_document") or row.get("element_id") or row.get("id") or row["name"],
    )


def resolve_person_names(query: str, catalog: list[dict]) -> dict:
    """Canonical query, public matches and choices, while the original query stays unchanged."""
    people = list(
        {
            _identity(row): row
            for row in catalog
            if row.get("name")
            and len(normalize(row["name"]).split()) >= 2
            and row.get("kind", "Person") in {"Person", "DocumentAuthor"}
        }.values()
    )
    profile_names = {
        normalize(row["name"]) for row in people if row.get("kind", "Person") == "Person"
    }
    author_lookup = bool(
        re.search(
            r"\b(?:autor\w*|dokument\w*|vedie|viedol|viedla|veduc\w*|veden\w*|skolitel\w*|skoli\w*|konzult\w*)\b"
            # The students of a supervisor.
            r"|\bstudent(?:i|ov|om|mi|ky|iek)\b|\bpod sebou\b", normalize(query)
        )
    )
    people = [
        row
        for row in people
        if row.get("kind") != "DocumentAuthor"
        or author_lookup
        and normalize(row["name"]) not in profile_names
    ]
    tokens = list(re.finditer(r"[^\W_]+", query, re.UNICODE))
    words = [normalize(token[0]) for token in tokens]
    quoted = [(m.start(), m.end()) for m in re.finditer(r'["„“«][^"„“”»]+["“”»]', query)]
    opaque = [
        (m.start(), m.end())
        for m in re.finditer(r"(?:https?://|(?:pages/)?(?:students|interns)/)[^\s]+", query)
    ]
    # A tag or title that looks like a name is a constraint, not a name to correct.
    literal = [
        (m.start(1), m.end(1))
        for m in re.finditer(
            r"\b(?:tag(?:om|u)?|kľúčov\w*\s+slov\w*|klucov\w*\s+slov\w*|názvom|nazvom)\s+"
            r"([^,;?!\n]+?)(?=\s+(?:a|pri|v\s+roku|z\s+roku|ktor\w*)\b|[,;?!\n]|$)",
            query,
            re.I,
        )
        if normalize(m[1]).split()[0]
        not in {"ma", "maju", "mal", "mali", "je", "su", "bol", "boli", "uved", "vypis"}
    ]

    def inside_quote(start, end):
        return any(left <= start and end <= right for left, right in [*quoted, *opaque, *literal])

    spans = defaultdict(list)
    for row in people:
        canonical = normalize(row["name"]).split()
        orders = [canonical]
        if len(canonical) >= 2:
            orders.append([canonical[-1], *canonical[:-1]])
        for i in range(len(tokens) - len(canonical) + 1):
            start, end = tokens[i].start(), tokens[i + len(canonical) - 1].end()
            if inside_quote(start, end):
                continue
            gaps = [
                query[tokens[j].end() : tokens[j + 1].start()]
                for j in range(i, i + len(canonical) - 1)
            ]
            if any(not re.fullmatch(r"[\s,]+", gap) for gap in gaps):
                continue
            scores = [
                (score, order != canonical)
                for order in orders
                if (score := _score(words[i : i + len(canonical)], order)) is not None
            ]
            if scores:
                score, reversed_order = min(scores)
                spans[(start, end)].append((score, row, reversed_order))

    selected = []
    for (start, end), options in sorted(
        spans.items(),
        key=lambda item: (min(v[0] for v in item[1]), -(item[0][1] - item[0][0]), item[0][0]),
    ):
        if any(start < right and left < end for left, right, _ in selected):
            continue
        best = min(value[0] for value in options)
        # A complete literal name wins, otherwise every plausible identity is a choice.
        choices = [v for v in options if v[0] == 0] if best == 0 else options
        explicit_profiles = [
            v for v in choices if v[1].get("source_document") and v[1]["source_document"] in query
        ]
        if len(explicit_profiles) == 1:
            choices = explicit_profiles
        # A document author and a student may share a name.
        by_name = defaultdict(list)
        for value in choices:
            by_name[normalize(value[1]["name"])].append(value)
        duplicate = any(
            len({_identity(v[1]) for v in group if v[1].get("kind", "Person") == "Person"}) > 1
            for group in by_name.values()
        )
        if len(by_name) > 1 or duplicate:
            return _blocked(
                query, "ambiguous", "ambiguous_person", query[start:end], [v[1] for v in choices]
            )
        choices.sort(key=lambda v: v[1].get("kind", "Person") != "Person")
        selected.append((start, end, choices[0]))

    def covered(start, end):
        return any(left <= start and end <= right for left, right, _ in selected)

    first_names = {
        variant
        for row in people
        for variant in name_token_variants(normalize(row["name"]).split()[0])
    }
    title_starts = {
        variant
        for row in catalog
        if row.get("kind") not in {"Person", "DocumentAuthor", None}
        for key in ("name", "title", "heading")
        if row.get(key) and normalize(row[key])
        for variant in name_token_variants(normalize(row[key]).split()[0])
    }
    surnames = defaultdict(dict)
    for row in people:
        parts = normalize(row["name"]).split()
        for variant in name_token_variants(parts[-1]):
            surnames[variant].setdefault(normalize(row["name"]), row)

    def sentence_start(token):
        return not normalize(re.split(r"[.!?;\n]", query[: token.start()])[-1])

    def looks_like_name(i):
        # A verb or pronoun is never a person, an unknown lower-case word still fails closed.
        token = tokens[i]
        if words[i] in first_names or words[i] in surnames:
            return True
        if _NON_NAME.fullmatch(words[i]):
            return False
        return not (token[0][0].isupper() and sentence_start(token))

    exact_surnames = {normalize(row["name"]).split()[-1] for row in people}
    partial = []
    first_subject = min((left for left, _, _ in selected), default=len(query))
    list_prefix = normalize(re.split(r"[.!?;\n]", query[:first_subject])[-1])
    explicit_list = bool(
        re.search(r"\b(?:kandidat(?:ov|i)|osob(?:y|ach)?|student(?:i|ov))\s*$", list_prefix)
    )
    # Explicit subjects from full names, known given names and role phrases.
    for i, token in enumerate(tokens):
        if (
            not any(c.isalpha() for c in words[i])
            or _generic(words[i])
            or inside_quote(token.start(), token.end())
            or covered(token.start(), token.end())
            # An all-capital abbreviation names a department or tool, no person.
            or (token[0].isupper() and 2 <= len(token[0]) <= 6 and words[i] not in surnames)
        ):
            continue
        # A capitalized surname with one typo names the single near catalog person.
        if (token[0][0].isupper() and not token[0].isupper() and not sentence_start(token)
                and len(words[i]) >= 5 and words[i] not in first_names and words[i] not in surnames
                and words[i] not in title_starts and not _NON_NAME.fullmatch(words[i])
                and not (i + 1 < len(tokens) and tokens[i + 1][0][0].isupper()
                         and re.fullmatch(r"\s+", query[token.end():tokens[i + 1].start()]))):
            near = {}
            for variant, rows in surnames.items():
                if abs(len(variant) - len(words[i])) <= 1 and _distance(words[i], variant) <= (1 if len(words[i]) < 8 else 2):
                    near.update(rows)
            if len(near) == 1:
                partial.append((token.start(), token.end(), next(iter(near.values()))))
                continue
            if len(near) > 1:
                return _blocked(query, "ambiguous", "incomplete_person_name", token[0], list(near.values()))
        # A predicate in an earlier sentence cannot introduce this token.
        prefix = normalize(re.split(r"[.!?;\n]", query[: token.start()])[-1])
        role = bool(
            re.search(
                r"\b(?:osob\w*|student\w*|kandidat\w*|autor(?:a|om)?|ma|mal|robil|riesil|venuje|prace|pracu|projektu)\s*$",
                prefix,
            )
        )
        # A quantified back reference does not introduce a new name.
        reference = bool(
            re.search(
                r"\b(?:kazd\w*|jednotliv\w*|vsetk\w*|uveden\w*|vybran\w*|dan\w*|"
                r"obe|oboch|obom|oboma|obidv\w*|tieto|tychto|tymto)\s+"
                r"(?:osob\w*|student\w*|kandidat\w*|autor\w*)\s*$",
                prefix,
            )
        )
        role = role and not reference
        following = i + 1 < len(tokens) and re.fullmatch(
            r"\s+", query[token.end() : tokens[i + 1].start()]
        )
        # The word after a sentence-initial verb may start a recognized name.
        pair = bool(
            following
            and not _generic(words[i + 1])
            and not _NON_NAME.fullmatch(words[i + 1])
            and not any(
                left < tokens[i + 1].end() and tokens[i + 1].start() < right
                for left, right, _ in selected
            )
        )
        # A conjunction introduces another identity only while enumerating names.
        adjacent_name = any(right <= token.start() and re.fullmatch(
            r"\s*(?:,|a)\s*", query[right:token.start()]) for _,right,_ in selected)
        upper_pair = bool(
            pair
            and token[0][0].isupper()
            and tokens[i + 1][0][0].isupper()
            and not token[0].isupper()
            and not tokens[i + 1][0].isupper()
            # A capitalized verb at the sentence start is not a given name.
            and (words[i] in first_names or not sentence_start(token))
            # Beside a recognized person an unknown capitalized pair is a topic.
            and (not selected or adjacent_name or words[i] in first_names
                 or words[i + 1] in surnames)
        )
        comparison_subject = bool(selected and pair and (adjacent_name or re.fullmatch(r"porovnaj\s*",prefix)))
        identity_role = bool(re.search(r"\b(?:osob\w*|student\w*|kandidat\w*|autor(?:a|om)?)\s*$",prefix)) and not reference
        owner_slot = role and not selected and not re.match(
            r'^(?:kto|ktori|ktory|u koho)\b', normalize(query))
        # Unknown lower-case entries of an explicit list still fail closed.
        list_subject = explicit_list and any(
            right <= token.start() and re.fullmatch(r"\s*(?:,|a)\s*", query[right : token.start()])
            for _, right, _ in selected
        )
        if not (
            (owner_slot and looks_like_name(i))
            or (identity_role and pair and looks_like_name(i))
            or words[i] in first_names
            or (words[i] in surnames and len(words[i]) >= 4
                and (token[0][0].isupper() or words[i] in exact_surnames))
            or upper_pair
            or comparison_subject
            or (list_subject and looks_like_name(i))
        ):
            continue
        end = tokens[i + 1].end() if pair else token.end()
        if covered(token.start(), end):
            continue
        mention = query[token.start() : end]
        if not pair and words[i] in title_starts:
            continue
        if not pair or not (upper_pair or comparison_subject or identity_role or owner_slot or list_subject):
            # A given name or surname alone resolves to one identity or offers choices.
            options = list({
                normalize(row["name"]): row
                for row in sorted(people, key=lambda r: r.get("kind", "Person") != "Person")
                if any(
                    words[i] in name_token_variants(part) for part in normalize(row["name"]).split()
                )
            }.values())
            # Only a unique surname resolves, a given name alone is always a question.
            if (len(options) == 1 and words[i] in surnames
                    and words[i] not in name_token_variants(normalize(options[0]["name"]).split()[0])
                    and (token[0][0].isupper() or words[i] in exact_surnames)):
                partial.append((token.start(), token.end(), options[0]))
                continue
            if options:
                return _blocked(query, "ambiguous", "incomplete_person_name", token[0], options)
            if not pair and not (looks_like_name(i) and (owner_slot or identity_role or list_subject)):
                continue
        return _blocked(query, "no_answer", "unknown_person", mention, [])

    for start, end, row in partial:
        if not covered(start, end):
            selected.append((start, end, (-1, row, False)))

    resolved = query
    matches = []
    for start, end, (score, row, reverse) in sorted(selected, reverse=True):
        resolved = resolved[:start] + row["name"] + resolved[end:]
        matches.append(
            {
                "input": query[start:end],
                "name": row["name"],
                "method": "partial" if score < 0 else "typo" if score >= 10 else "reordered" if reverse else "variant",
                "source_document": row.get("source_document"),
            }
        )
    matches.reverse()
    notices = [
        f'Rozpoznané meno: **{match["name"]}** (v otázke „{match["input"]}“).'
        for match in matches
        if match["method"] in {"typo", "reordered", "partial"}
    ]
    return {
        "status": "ok",
        "reason": None,
        "resolved_query": resolved,
        "matches": matches,
        "notices": notices,
    }


def _blocked(query, status, reason, mention, rows):
    candidates = list(
        {
            (row["name"], row.get("source_document")): {
                "name": row["name"],
                "source_document": row.get("source_document"),
            }
            for row in rows
        }.values()
    )
    if status == "ambiguous":
        # Show a profile path only when two different profiles share a name.
        counts = defaultdict(int)
        for row in candidates:
            counts[normalize(row["name"])] += 1
        shown = {}
        for row in candidates:
            label = row["name"] + (
                f' [{row["source_document"]}]'
                if counts[normalize(row["name"])] > 1 and row.get("source_document") else ""
            )
            shown.setdefault(normalize(label), label)
        choices = "; ".join(shown.values())
        message = f"Meno „{mention}“ nie je jednoznačné. Ktorú osobu máš na mysli? Možnosti: {choices}. Odpovedz celým menom"
        message += (
            " a pri rovnakých menách aj cestou profilu."
            if any(value > 1 for value in counts.values())
            else "."
        )
    else:
        message = f"Osobu „{mention}“ som v ZP Wiki nenašiel. Skontroluj meno alebo uveď celé meno študenta či vedúceho."
    return {
        "status": status,
        "reason": reason,
        "resolved_query": query,
        "matches": [],
        "notices": [],
        "mention": mention,
        "candidates": candidates,
        "message": message,
    }


def sqlite_people(db_file, *, published_only=True) -> list[dict] | None:
    """Read profile identities, never infer people from retrieved prose."""
    with closing(sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        columns = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
        if not {"path", "title"} <= columns:
            # Legacy chunk fixtures have no identity catalog.
            return None
        where = (
            " WHERE COALESCE(published,1)=1" if published_only and "published" in columns else ""
        )
        fields = "path,title,author" if "author" in columns else "path,title"
        result = []
        for row in conn.execute("SELECT " + fields + " FROM documents" + where):
            profile = re.fullmatch(
                r"(?:pages/)?(?:students/\d{4}/[^/]+|interns/[^/]+)/README\.md", row["path"]
            )
            if row["title"]:
                result.append(
                    {
                        "kind": "Person" if profile else "Document",
                        "name": row["title"],
                        "source_document": row["path"],
                    }
                )
            if "author" in columns and row["author"]:
                result.append({"kind": "DocumentAuthor", "name": str(row["author"])})
        return result
