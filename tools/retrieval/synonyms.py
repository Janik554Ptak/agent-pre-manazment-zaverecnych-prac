"""Reviewed topic synonyms shared by ZP Wiki and CRZP."""
from __future__ import annotations

import re
from functools import lru_cache

from tools.answers.verification.context_policy import normalized

GROUPS = [
    ["rozpoznávanie reči", "speech recognition", "ASR", "automatické rozpoznávanie reči", "prepis reči", "speech to text",
     "prepis reči na text", "prevod reči na text", "speech-to-text", "STT"],
    ["syntéza reči", "speech synthesis", "text to speech", "TTS"],
    ["chatbot", "dialógový systém", "konverzačný agent", "conversational agent"],
    ["veľký jazykový model", "LLM", "large language model", "jazykový model", "language model"],
    ["RAG", "retrieval augmented generation", "vyhľadávanie s generovaním"],
    ["znalostný graf", "knowledge graph"],
    ["GraphRAG", "graph RAG"],
    ["strojový preklad", "machine translation", "neurónový strojový preklad", "automatický preklad"],
    ["sumarizácia", "summarization", "sumarizácia textu", "zhrnutie textu"],
    ["rozpoznávanie pomenovaných entít", "NER", "named entity recognition"],
    ["analýza sentimentu", "sentiment analysis"],
    ["nenávistná reč", "hate speech", "toxický jazyk", "toxicita", "toxic language"],
    ["neurónová sieť", "neural network", "neurónové siete"],
    ["hlboké učenie", "deep learning"],
    ["strojové učenie", "machine learning"],
    ["umelá inteligencia", "artificial intelligence", "AI"],
    ["spracovanie prirodzeného jazyka", "NLP", "natural language processing"],
    ["počítačové videnie", "computer vision"],
    ["internet vecí", "IoT", "internet of things"],
    ["kybernetická bezpečnosť", "cybersecurity", "cyber security"],
    ["vektorové vyhľadávanie", "vector search", "sémantické vyhľadávanie", "semantic search"],
    ["oprava gramatiky", "grammatical error correction", "korekcia textu", "oprava interpunkcie"],
    ["generovanie otázok", "question generation"],
    # Approved by the user based on evidence from the sources.
    ["odpovedanie na otázky", "question answering", "systémy odpovedania na otázky"],
    ["oprava preklepov", "spelling correction"],
    ["rozpoznávanie emócií", "emotion recognition"],
    ["skryté Markovove modely", "HMM", "hidden Markov model", "skrytý Markovov model"],
    ["konvolučná neurónová sieť", "CNN", "convolutional neural network"],
    ["rekurentná neurónová sieť", "RNN", "recurrent neural network"],
]
_ENDING = r"\w{0,4}"


def _key(text: str) -> str:
    return " ".join(normalized(text).split())


def _stem(word: str) -> str:
    """Stem of a word, short words and acronyms stay whole."""
    if len(word) < 5 or not word.isalpha():
        return word
    for ending in ("ami", "ach", "och", "ovi", "ych", "ymi", "eho", "emu", "iou", "ou", "om", "ov", "ej", "ia", "ie",
                   "iu", "im", "y", "a", "e", "i", "u", "o"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def phrase_pattern(text: str) -> str:
    """A regex for the phrase in any Slovak case form."""
    words = _key(text).split()
    if not words:
        return r"(?!)"
    parts = [re.escape(_stem(w)) + (_ENDING if len(w) >= 5 and w.isalpha() else "") for w in words]
    return r"(?<![\w-])" + r"\s+".join(parts) + r"(?![\w-])"


_COMPILED = [(group, [re.compile(phrase_pattern(item)) for item in group]) for group in GROUPS]
# The first letters of every member: most phrases share none and need no regex at all.
_PREFIXES = {_key(item).split()[0][:3] for group in GROUPS for item in group}


@lru_cache(maxsize=65536)
def _group_index(key: str) -> int:
    if not key or key.split()[0][:3] not in _PREFIXES:
        return -1
    return next((i for i, (_, patterns) in enumerate(_COMPILED) if any(p.fullmatch(key) for p in patterns)), -1)


def group_of(text: str) -> list[str]:
    """The reviewed group the phrase belongs to."""
    index = _group_index(_key(text))
    return GROUPS[index] if index >= 0 else [text]


def base_name(text: str) -> str:
    group = group_of(text)
    return group[0] if len(group) > 1 else text


def variants_pattern(text: str) -> re.Pattern:
    """One regex matching the topic and its reviewed synonyms in any case form."""
    return re.compile("|".join(phrase_pattern(item) for item in group_of(text)))
