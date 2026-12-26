"""Tokenisation, synonym expansion and numeric normalisation.

The baseline tokeniser deliberately reproduces two common preprocessing
mistakes so the harness can measure them: it drops negation words as
stopwords, and it splits grouped numbers such as ``1,000`` into ``1`` and
``000``.  The targeted fixes turn those behaviours off.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a an the and or of to in for on at by with from as is are was were be been
    being what which who whom whose when where why how do does did can could
    should would will shall may might must i you he she it we they this that
    these those there here into about over under per
    """.split()
)

# Dropped by the baseline, kept by the negation-aware fix.
NEGATIONS = frozenset({"not", "no", "never", "none", "neither", "nor"})

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_NUMBER_WORDS = set(_ONES) | set(_TENS) | set(_SCALES)


def _parse_number_words(words: list[str]) -> int | None:
    """Parse an English number phrase such as 'one hundred twenty five'."""
    if not words:
        return None
    total = 0
    current = 0
    seen = False
    for word in words:
        if word in _ONES:
            current += _ONES[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word in ("thousand", "million"):
            total += max(current, 1) * _SCALES[word]
            current = 0
        else:  # pragma: no cover - guarded by caller
            return None
        seen = True
    return total + current if seen else None


def convert_number_words(text: str) -> str:
    """Replace English number phrases with digits ('fifty' -> '50')."""
    words = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    out: list[str] = []
    i = 0
    while i < len(words):
        if words[i].lower() in _NUMBER_WORDS:
            j = i
            phrase: list[str] = []
            while j < len(words):
                token = words[j].lower()
                if token in _NUMBER_WORDS:
                    phrase.append(token)
                    j += 1
                elif token == "and" and phrase and j + 1 < len(words) \
                        and words[j + 1].lower() in _NUMBER_WORDS:
                    j += 1  # skip 'and' inside e.g. 'one hundred and five'
                elif words[j] in (" ", "-") and j + 1 < len(words) \
                        and words[j + 1].lower() in _NUMBER_WORDS:
                    j += 1
                else:
                    break
            value = _parse_number_words(phrase)
            if value is not None:
                out.append(str(value))
                i = j
                continue
        out.append(words[i])
        i += 1
    return "".join(out)


def _normalise_numeric_token(token: str) -> str:
    if re.fullmatch(r"[0-9]+\.0+", token):
        return token.split(".")[0]
    if token.isdigit():
        return str(int(token))  # '000' -> '0', '050' -> '50'
    return token


def tokenize(
    text: str,
    *,
    keep_negations: bool = False,
    normalize_numbers: bool = False,
) -> list[str]:
    """Lowercase word tokens with stopwords removed.

    With ``normalize_numbers`` grouped digits (``1,000``), decimal zeroes
    (``50.0``) and English number words (``fifty``) all canonicalise to the
    same token.  Unit conversion (km vs metres) is intentionally *not*
    handled; the harness keeps cases that expose that gap.
    """
    if normalize_numbers:
        text = convert_number_words(text)
        text = re.sub(r"(?<=\d),(?=\d)", "", text)
    tokens = []
    for token in _TOKEN_RE.findall(text.lower()):
        if normalize_numbers:
            token = _normalise_numeric_token(token)
        if token in STOPWORDS:
            continue
        if token in NEGATIONS and not keep_negations:
            continue
        tokens.append(token)
    return tokens


# Small hand-written synonym table.  It is deliberately incomplete: pairs
# such as sofa/couch and movie/film are absent, and the harness includes
# cases that fail for exactly that reason.
SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"car", "automobile"}),
    frozenset({"repair", "fix", "fixing"}),
    frozenset({"price", "cost"}),
    frozenset({"buy", "purchase"}),
    frozenset({"fast", "quick", "rapid"}),
    frozenset({"child", "kid"}),
    frozenset({"job", "employment"}),
    frozenset({"house", "home"}),
    frozenset({"big", "large"}),
    frozenset({"start", "begin"}),
    frozenset({"end", "finish"}),
    frozenset({"help", "assist"}),
    frozenset({"doctor", "physician"}),
    frozenset({"bike", "bicycle"}),
    frozenset({"photo", "picture"}),
    frozenset({"cheap", "inexpensive"}),
)

_SYNONYMS: dict[str, set[str]] = {}
for _group in SYNONYM_GROUPS:
    for _word in _group:
        _SYNONYMS.setdefault(_word, set()).update(_group - {_word})


def synonyms_of(word: str) -> set[str]:
    return set(_SYNONYMS.get(word, set()))


def expand_synonyms(terms: list[str], weight: float = 0.8) -> dict[str, float]:
    """Weighted query terms: originals at 1.0, synonyms at ``weight``."""
    weighted: dict[str, float] = {}
    for term in terms:
        weighted[term] = max(weighted.get(term, 0.0), 1.0)
    for term in terms:
        for synonym in synonyms_of(term):
            weighted[synonym] = max(weighted.get(synonym, 0.0), weight)
    return weighted
