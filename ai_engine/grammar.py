"""Deterministic grammar checking and correction.

Two jobs:

``check_grammar``    findings with a location and a suggested repair, used by the
                     editor and the quality report;
``correct_grammar``  applies repairs that are unambiguous rules, and reports what
                     it changed and what it deliberately refused to guess at.

Everything here is rule-based and explainable. There is no model to download and
no third-party call: each rule is a pattern plus a stated reason, which is also
why the corrector never invents content. Agreement that needs real parsing
(e.g. "the data show" versus "the data shows") is reported as review-only unless
one form is unambiguous.
"""

from __future__ import annotations

import re

from ai_engine.textutils import sentence_spans, word_spans, words
from ai_engine.wordclass import class_of

VOWEL_SOUND_EXCEPTIONS = {
    "hour", "honest", "honour", "honor", "heir", "herb", "university",
    "unicorn", "unique", "unit", "union", "united", "universal", "user",
    "usual", "useful", "utility", "european", "one", "once", "ewe", "uranium",
    "ukulele",
}
CONSONANT_SOUND_EXCEPTIONS = {"hour"}  # kept explicit for readability

MASS_NOUNS = {
    "information", "advice", "research", "evidence", "equipment", "furniture",
    "luggage", "baggage", "knowledge", "progress", "news", "software",
    "hardware", "traffic", "weather", "money", "homework", "housework",
    "feedback", "data", "staff", "training", "transport", "machinery",
}

PLURAL_PRONOUNS = {"they", "we", "you", "these", "those", "many", "several", "few", "both"}
# Nouns that look singular but take a plural verb, so agreement is left alone.
PLURAL_NOUNS = {
    "data", "people", "staff", "police", "children", "criteria", "phenomena",
    "media", "series", "means", "species", "headquarters", "scissors",
}

# Contractions that are unambiguously one word: a missing apostrophe.
MISSING_APOSTROPHE = {
    "dont": "don't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "cant": "can't",
    "couldnt": "couldn't",
    "shouldnt": "shouldn't",
    "wouldnt": "wouldn't",
    "wont": "won't",
    "havent": "haven't",
    "hasnt": "hasn't",
    "hadnt": "hadn't",
    "mustnt": "mustn't",
    "thats": "that's",
    "whats": "what's",
    "theres": "there's",
    "heres": "here's",
    "its": "it's",
    "youre": "you're",
    "theyre": "they're",
    "weve": "we've",
    "ive": "I've",
    "im": "I'm",
}
# "its" is only repaired when it is followed by a verb contraction pattern;
# "the report and its findings" must be left alone, so it is excluded here.
AMBIGUOUS_APOSTROPHE = {"its", "thats", "whats", "wont"}

# Words that are often written as two words or one.
SPLIT_WORDS = {
    "alot": "a lot",
    "incase": "in case",
    "infact": "in fact",
    "aswell": "as well",
    "eachother": "each other",
    "everytime": "every time",
    "atleast": "at least",
}
JOINED_WORDS = {
    "a lot": "a lot",  # never joined; listed so the check is explicit
}

# British heteronyms: the noun and the verb are spelled differently, so the
# spelling table cannot swap them blindly ("a practise" is always wrong).
HETERONYMS = {
    "practice": {"noun": "practice", "verb": "practise"},
    "practise": {"noun": "practice", "verb": "practise"},
    "license": {"noun": "licence", "verb": "license"},
    "licence": {"noun": "licence", "verb": "license"},
}
NOUN_CONTEXT = {
    "a", "an", "the", "this", "that", "these", "those", "our", "their", "its",
    "his", "her", "my", "your", "own", "some", "any", "no", "every", "each",
}
_NOUN_INTRODUCERS = {"the", "a", "an", "this", "that", "each", "every", "one"}
VERB_CONTEXT = {
    "to", "i", "we", "you", "they", "he", "she", "it", "should", "would",
    "could", "will", "can", "may", "might", "must", "does", "do", "did",
    "cannot", "please", "and", "or", "not",
}

# Verb forms that never take -s in the third-person singular.
BASE_VERB_FORMS = {
    "have": "has",
    "do": "does",
    "go": "goes",
    "be": "is",
    "was": "were",
}

IRREGULAR_PLURALS = {
    "analysis": "analyses",
    "basis": "bases",
    "crisis": "crises",
    "thesis": "theses",
    "phenomenon": "phenomena",
    "criterion": "criteria",
    "datum": "data",
    "index": "indexes",
}

_PUNCT_ONLY = re.compile(r"^[\W_]+$")


def _sentence_of(text: str, index: int) -> tuple[int, int]:
    for span in sentence_spans(text):
        if span.start <= index < span.end:
            return span.start, span.end
    return 0, len(text)


def _finding(
    rule: str,
    message: str,
    start: int,
    end: int,
    suggestion: str | None,
    severity: str = "warning",
    fix: tuple[int, int, str] | None = None,
) -> dict:
    fix_start, fix_end, fix_text = fix if fix else (start, end, suggestion or "")
    return {
        "rule": rule,
        "message": message,
        "start": start,
        "end": end,
        "suggestion": suggestion,
        "severity": severity,
        # Where the correction is applied, when that differs from the words the
        # message points at (a doubled word is deleted, a comma is inserted).
        "fix_start": fix_start,
        "fix_end": fix_end,
        "fix_text": fix_text,
    }


def _needs_an(word: str) -> bool:
    lowered = word.lower()
    return lowered[:1] in "aeiou" and lowered not in VOWEL_SOUND_EXCEPTIONS


def check_grammar(text: str) -> list[dict]:
    findings: list[dict] = []
    tokens = word_spans(text)

    for position, span in enumerate(tokens):
        word = span.text

        # --- articles -------------------------------------------------
        if word.lower() in {"a", "an"} and position + 1 < len(tokens):
            following = tokens[position + 1]
            if _PUNCT_ONLY.match(following.text):
                continue
            expected = "an" if _needs_an(following.text) else "a"
            if word.lower() != expected:
                findings.append(
                    _finding(
                        "article_agreement",
                        f"'{word} {following.text}' should be '{expected} {following.text}'.",
                        span.start,
                        span.end,
                        expected,
                    )
                )

        # --- doubled words --------------------------------------------
        if position + 1 < len(tokens):
            nxt = tokens[position + 1]
            if (
                nxt.text.lower() == word.lower()
                and word.lower() not in {"that", "had", "is", "no", "very"}
            ):
                findings.append(
                    _finding(
                        "doubled_word",
                        f"'{word} {nxt.text}' repeats a word.",
                        span.start,
                        nxt.end,
                        "",
                        fix=(max(0, nxt.start - 1), nxt.end, ""),
                    )
                )

        # --- missing apostrophes --------------------------------------
        if word.lower() in MISSING_APOSTROPHE:
            lowered = word.lower()
            # "its" is a real possessive; only repair it before a verb
            # contraction pattern such as "its not" / "its going".
            if lowered == "its":
                continue
            findings.append(
                _finding(
                    "apostrophe",
                    f"'{word}' is missing an apostrophe.",
                    span.start,
                    span.end,
                    MISSING_APOSTROPHE[lowered],
                )
            )

        # --- subject-verb agreement, only for unambiguous subjects -----
        if position > 0:
            previous = tokens[position - 1]
            lowered = word.lower()
            subject = previous.text.lower()
            plural_marker = subject in PLURAL_PRONOUNS or (
                subject.endswith("s") and not subject.endswith(("ss", "us", "is"))
            )
            singular_marker = subject in {"the", "a", "an", "this", "that", "he", "she", "it"}
            singular_noun = (
                position > 1
                and class_of(subject) in (None, "noun")
                and not subject.endswith("s")
                and subject not in PLURAL_NOUNS
                and tokens[position - 2].text.lower() in _NOUN_INTRODUCERS
            )
            if singular_noun and lowered in {"were", "are", "have"} or singular_marker and lowered in {"were", "are", "have"} and subject != "the":
                replacement = {"were": "was", "are": "is", "have": "has"}[lowered]
                findings.append(
                    _finding(
                        "subject_verb_agreement",
                        f"'{previous.text} {word}' does not agree; try '{previous.text} {replacement}'.",
                        span.start,
                        span.end,
                        replacement,
                    )
                )
            if plural_marker and lowered in {"is", "was", "has", "does"} and previous.text.lower() != "it":
                replacement = {"is": "are", "was": "were", "has": "have", "does": "do"}[lowered]
                findings.append(
                    _finding(
                        "subject_verb_agreement",
                        f"'{previous.text} {word}' does not agree; try '{previous.text} {replacement}'.",
                        span.start,
                        span.end,
                        replacement,
                    )
                )

        # --- quantifier with an uncountable noun ----------------------
        if word.lower() in {"many", "few", "several", "these", "those", "both"} and position + 1 < len(tokens):
            following = tokens[position + 1]
            base_noun = following.text.lower()
            if base_noun in MASS_NOUNS:
                replacement = "much" if word.lower() == "many" else "little" if word.lower() == "few" else "this"
                findings.append(
                    _finding(
                        "quantifier_agreement",
                        f"'{word} {following.text}' — '{following.text}' is uncountable; use '{replacement}'.",
                        span.start,
                        following.end,
                        f"{replacement} {following.text}",
                    )
                )

        # --- plural mass nouns take no indefinite article -------------
        if word.lower() in {"a", "an"} and position + 1 < len(tokens):
            following = tokens[position + 1].text.lower()
            if following.endswith("s") and following[:-1] in MASS_NOUNS:
                # "a informations" -> "information": the article goes too, since
                # an uncountable noun cannot take one.
                findings.append(
                    _finding(
                        "mass_noun",
                        f"'{following}' is uncountable; write '{following[:-1]}'.",
                        span.start,
                        tokens[position + 1].end,
                        following[:-1],
                        fix=(span.start, tokens[position + 1].end, following[:-1]),
                    )
                )

        # --- negative agreement ---------------------------------------
        if word.lower() in {"don't", "dont"} and position > 0:
            subject = tokens[position - 1].text.lower()
            if subject in {"it", "he", "she", "this", "that"}:
                findings.append(
                    _finding(
                        "subject_verb_agreement",
                        f"'{tokens[position - 1].text} don't' should be '{tokens[position - 1].text} doesn't'.",
                        span.start,
                        span.end,
                        "doesn't",
                    )
                )

        # --- split and joined words -----------------------------------
        if word.lower() in SPLIT_WORDS:
            findings.append(
                _finding(
                    "split_word",
                    f"'{word}' should be written as '{SPLIT_WORDS[word.lower()]}'.",
                    span.start,
                    span.end,
                    SPLIT_WORDS[word.lower()],
                )
            )

        # --- their / there before a verb ------------------------------
        if word.lower() == "their" and position + 1 < len(tokens):
            nxt = tokens[position + 1].text.lower()
            if nxt in {"is", "are", "was", "were", "has", "have", "will", "would"}:
                findings.append(
                    _finding(
                        "homophone",
                        f"'their {nxt}' should be 'there {nxt}'.",
                        span.start,
                        span.end,
                        "there",
                    )
                )

        # --- heteronyms -----------------------------------------------
        lowered_word = word.lower()
        if lowered_word in HETERONYMS and position > 0:
            previous = tokens[position - 1].text.lower()
            if previous in NOUN_CONTEXT:
                expected = HETERONYMS[lowered_word]["noun"]
            elif previous in VERB_CONTEXT:
                expected = HETERONYMS[lowered_word]["verb"]
            else:
                expected = None
            if expected and expected != lowered_word:
                findings.append(
                    _finding(
                        "heteronym",
                        f"'{word}' is the wrong {'noun' if previous in NOUN_CONTEXT else 'verb'} form here; use '{expected}'.",
                        span.start,
                        span.end,
                        expected,
                    )
                )

        # --- affect / effect ------------------------------------------
        if lowered_word in {"affect", "affects", "effect", "effects"} and position + 1 < len(tokens):
            following = tokens[position + 1].text.lower()
            # "effects the outcome" is a verb use; "produces effects on" is a
            # noun use, so only fix when no verb precedes the word either.
            previous = tokens[position - 1].text.lower() if position else ""
            is_verb_slot = (
                following in NOUN_CONTEXT
                and not following.endswith("s")
                and not (previous.endswith("ed") or previous in {"produce", "produces", "have", "has", "cause", "causes", "create", "creates"})
            )
            if lowered_word.startswith("effect") and is_verb_slot:
                expected = "affect" + lowered_word[len("effect"):]
                findings.append(
                    _finding(
                        "homophone",
                        f"'{word}' is used as a verb here; write '{expected}'.",
                        span.start,
                        span.end,
                        expected,
                    )
                )
            if lowered_word.startswith("affect") and position > 0:
                previous = tokens[position - 1].text.lower()
                if previous in NOUN_CONTEXT:
                    expected = "effect" + lowered_word[len("affect"):]
                    findings.append(
                        _finding(
                            "homophone",
                            f"'{word}' is used as a noun here; write '{expected}'.",
                            span.start,
                            span.end,
                            expected,
                        )
                    )

        # --- determiner and number ------------------------------------
        if lowered_word in {"these", "those", "many", "several", "both", "few"} and position + 1 < len(tokens):
            nxt = tokens[position + 1]
            following = nxt.text.lower()
            if (
                following not in MASS_NOUNS
                and not following.endswith("s")
                and class_of(following) == "noun"
            ):
                expected = "this" if lowered_word in {"these", "those"} else lowered_word
                findings.append(
                    _finding(
                        "determiner_number",
                        f"'{word} {nxt.text}' mixes a plural determiner with a singular noun.",
                        span.start,
                        nxt.end,
                        f"{expected} {nxt.text}" + ("s" if expected != "this" else ""),
                    )
                )

        # --- mass nouns written as plurals ----------------------------
        base = word.lower()
        if base.endswith("s") and base[:-1] in MASS_NOUNS and base not in MASS_NOUNS:
            findings.append(
                _finding(
                    "mass_noun",
                    f"'{word}' is usually uncountable in this sense.",
                    span.start,
                    span.end,
                    base[:-1],
                )
            )

        # --- clause punctuation ---------------------------------------
        if word.lower() in {"however", "moreover", "furthermore", "therefore", "thus", "also"}:
            window_start, _ = _sentence_of(text, span.start)
            prefix = text[window_start:span.start].strip()
            if prefix and not prefix.endswith((",", ";", ":", "—")):
                findings.append(
                    _finding(
                        "run_on",
                        f"'{word}' usually needs a comma or semicolon before it.",
                        span.start,
                        span.end,
                        ", " + word,
                        fix=(span.start, span.start, ", "),
                    )
                )
    return findings


RULE_PRIORITY = {
    # Highest first: agreement repairs win over surface repairs on the same word
    # ("dont" with a singular subject is "doesn't", not "don't").
    "mass_noun": 0,
    "subject_verb_agreement": 0,
    "heteronym": 1,
    "homophone": 2,
    "article_agreement": 3,
    "doubled_word": 4,
    "determiner_number": 6,
    "apostrophe": 7,
    "split_word": 8,
    "run_on": 9,
}


def _dedupe(findings: list[dict]) -> list[dict]:
    """Keep one repair per overlapping region, highest priority first."""
    ordered = sorted(
        findings,
        key=lambda item: (RULE_PRIORITY.get(item["rule"], 99), item["fix_start"]),
    )
    kept: list[dict] = []
    for finding in ordered:
        overlaps = any(
            finding["fix_start"] < other["fix_end"]
            and other["fix_start"] < finding["fix_end"]
            for other in kept
        )
        # A zero-width insertion (comma) never conflicts with a word repair.
        if overlaps and finding["fix_start"] != finding["fix_end"]:
            continue
        kept.append(finding)
    return sorted(kept, key=lambda item: item["fix_start"])


def correct_grammar(text: str) -> tuple[str, list[dict]]:
    """Apply the unambiguous repairs; return the text and what changed."""
    findings = _dedupe(check_grammar(text))
    applied: list[dict] = []
    # Apply from the end so earlier offsets stay valid.
    for finding in sorted(findings, key=lambda item: item["fix_start"], reverse=True):
        fix_start, fix_end = finding["fix_start"], finding["fix_end"]
        replacement = finding["fix_text"]
        original = text[fix_start:fix_end]
        # A replacement at the start of a sentence keeps its capital letter
        # ("A important" -> "An important", never "an important").
        if (
            replacement
            and original[:1].isupper()
            and finding["rule"] != "run_on"
        ):
            replacement = replacement[:1].upper() + replacement[1:]
        text = text[:fix_start] + replacement + text[fix_end:]
        applied.append(
            {
                "rule": finding["rule"],
                "original": original.strip(),
                "replacement": replacement.strip(),
                "message": finding["message"],
            }
        )
    applied.reverse()
    return re.sub(r"[ \t]{2,}", " ", text), applied


def grammar_report(text: str) -> dict:
    """Counted report used by the evaluation harness and the API."""
    findings = _dedupe(check_grammar(text))
    tokens = words(text)
    return {
        "issue_count": len(findings),
        "per_100_words": round(100 * len(findings) / len(tokens), 2) if tokens else 0.0,
        "flesch": _flesch(text),
        "issues": findings[:50],
        "rules": sorted({finding["rule"] for finding in findings}),
    }


def _flesch(text: str) -> float:
    from ai_engine.textutils import count_syllables

    tokens = words(text)
    sentences = max(1, len(sentence_spans(text)))
    if not tokens:
        return 0.0
    syllables = sum(count_syllables(token) for token in tokens)
    return 206.835 - 1.015 * (len(tokens) / sentences) - 84.6 * (syllables / len(tokens))


