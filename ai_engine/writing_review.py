"""Writing Assistant: scores a draft and points at the sentences to work on."""

from __future__ import annotations

import re

from ai_engine import proofreader
from ai_engine.readiness import BANNED_OPENERS, sentence_rhythm, vocabulary_profile
from ai_engine.textutils import sentence_spans, word_spans

AUDIENCES = ("general", "academic", "business")
_CONTRACTION = re.compile(r"\b\w+(?:n['’]t|['’](?:re|ve|ll|m|d))\b|\b(?:it|that|there|what|he|she)['’]s\b", re.IGNORECASE)
_CASUAL = re.compile(
    r"\b(awesome|cool|stuff|things|a lot|lots of|kids|guys|gonna|wanna|kind of|sort of|pretty (?:good|much)|huge|"
    r"okay|ok|yeah|hey|super|basically|really|nowadays|get|got)\b", re.IGNORECASE)
_FORMAL = re.compile(
    r"\b(furthermore|moreover|consequently|therefore|nevertheless|whereas|thus|hence|notwithstanding|demonstrate\w*|"
    r"indicat\w+|significant\w*|utili[sz]\w+|facilitat\w+|framework|analysis|methodolog\w+|with respect to)\b", re.IGNORECASE)
_PASSIVE = re.compile(
    r"\b(?:is|are|was|were|been|being|be)\s+(?:\w+ly\s+)?(?!(?:interested|based|supposed|used to|tired|married|located)\b)"
    r"(\w{3,}ed|made|done|given|taken|shown|written|seen|known|held|built|found|kept|sent|told|chosen|driven|brought)\b",
    re.IGNORECASE)
_INTENSIFIER = re.compile(r"\b(very|really|extremely|quite|totally|absolutely|basically|actually|literally)\b(?=\s+\w)", re.IGNORECASE)
_HEDGE_STACK = re.compile(r"\b(?:may|might|could)\s+(?:possibly|potentially|perhaps|maybe)\b", re.IGNORECASE)
_VAGUE_SOURCE = re.compile(
    r"\b(studies (?:show|have shown|suggest)|research (?:shows|has shown|suggests)|(?:many )?experts (?:say|believe|agree)|"
    r"scientists (?:say|believe)|it is (?:well )?known that|statistics show|many people (?:say|think|believe))\b", re.IGNORECASE)
_CITATION = re.compile(r"\([^()]*\d{4}[a-z]?[^()]*\)|\[\d+(?:\s*[,–-]\s*\d+)*\]|\bet al\.")
_FIRST_PERSON = re.compile(r"\b(I|I['’]\w+|my|me|myself)\b")
_JARGON = re.compile(
    r"\b(synerg\w+|leverag\w+|paradigm|holistic|best[- ]in[- ]class|going forward|touch base|low[- ]hanging fruit|deep dive|"
    r"move the needle|circle back|value[- ]add|bandwidth|actionable|robust|cutting[- ]edge)\b", re.IGNORECASE)


def _bounded(value: float) -> int:
    return round(max(0.0, min(100.0, value)))


def _tone(text: str, words: int) -> dict:
    per_hundred = 100 / max(words, 1)
    casual = (len(_CONTRACTION.findall(text)) * 1.5 + len(_CASUAL.findall(text)) + text.count("!") * 1.5) * per_hundred
    formal = len(_FORMAL.findall(text)) * per_hundred
    average = words / max(1, len(sentence_spans(text)))
    formality = _bounded(50 + 7 * formal - 7 * casual + (average - 16) * 1.2)
    label = ("Formal / academic" if formality >= 68 else "Neutral" if formality >= 42 else "Conversational"
             if formality >= 22 else "Very informal")
    return {"label": label, "formality": formality}


def review(text: str, audience: str = "general", dialect: str = "any") -> dict:
    """Score a draft for correctness, clarity, concision and variety."""
    if audience not in AUDIENCES:
        raise ValueError(f"audience must be one of {', '.join(AUDIENCES)}")
    stats = proofreader.readability(text)
    words = stats["words"]
    if not words:
        return {"overall": 0, "scores": {}, "tone": {"label": "—", "formality": 0}, "suggestions": [], "strengths": [],
                "stats": stats, "reading_time_sec": 0, "audience": audience}
    issues = proofreader.find_issues(text, dialect)
    sentences = sentence_spans(text)
    rhythm = sentence_rhythm(text)
    vocabulary = vocabulary_profile(text)
    per_hundred = 100 / max(40, words)
    suggestions: list[dict] = []
    strengths: list[str] = []

    def add(area: str, weight: int, title: str, detail: str, match=None, replacement: str | None = None) -> None:
        entry = {"area": area, "priority": weight, "title": title, "detail": detail}
        if match is not None:
            start, end = match
            entry.update(offset=start, length=end - start, quote=re.sub(r"\s+", " ", text[start:end])[:240])
        if replacement is not None:
            entry["replacement"] = replacement
        suggestions.append(entry)

    # Correctness ------------------------------------------------------------
    errors = [issue for issue in issues if issue.severity == "error"]
    correctness = _bounded(100 - 7 * len(errors) * 100 / max(60, words))
    if errors:
        examples = ", ".join(f"“{issue.text.strip()}”" for issue in errors[:3] if issue.text.strip())
        add("correctness", 95, f"{len(errors)} spelling or grammar {'mistake' if len(errors) == 1 else 'mistakes'}",
            f"{'For example ' + examples + '. ' if examples else ''}Open the Grammar Checker to fix them.")
    else:
        strengths.append("No spelling or grammar mistakes found.")

    # Clarity ----------------------------------------------------------------
    long_sentences = sorted((span for span in sentences if len(word_spans(span.text)) > 30),
                            key=lambda span: -len(span.text))
    limit = 25 if audience == "business" else 30
    for span in long_sentences[:3]:
        count = len(word_spans(span.text))
        if count > limit:
            add("clarity", 60 + min(25, count - limit), f"Long sentence ({count} words)",
                "Split it where a new idea starts, or cut what the reader already knows.", (span.start, span.end))
    passives = list(_PASSIVE.finditer(text))
    passive_rate = 100 * len(passives) / max(1, len(sentences))
    if len(passives) >= 3 and passive_rate > (60 if audience == "academic" else 35):
        span = next(span for span in sentences if span.start <= passives[0].start() < span.end)
        add("clarity", 45, f"Passive voice in about {min(100, round(passive_rate))}% of sentences",
            "Say who did it where that matters: “the team tested it”, not “it was tested”.", (span.start, span.end))
    ease = stats["reading_ease"] or 0
    target = {"general": 50, "academic": 25, "business": 45}[audience]
    clarity = _bounded(96 - max(0, target - ease) * 0.9 - 9 * len(long_sentences) * 10 / max(10, len(sentences))
                       - max(0, passive_rate - 30) * 0.15)
    if ease < target - 10:
        add("clarity", 55, f"Hard to read (reading ease {ease:.0f}, aim for {target} or more)",
            "Use shorter words and sentences where they say the same thing.")
    elif not long_sentences:
        strengths.append("Sentences are a comfortable length to read.")

    # Concision --------------------------------------------------------------
    wordy = [issue for issue in issues if issue.rule_id in {"WORDY", "REDUNDANT"}]
    for issue in wordy[:5]:
        add("concision", 50, f"“{issue.text}” → “{issue.replacements[0]}”", issue.message,
            (issue.offset, issue.end), issue.replacements[0])
    fillers = list(_INTENSIFIER.finditer(text))
    if len(fillers) >= 2:
        listed = ", ".join(f"“{word}”" for word in dict.fromkeys(match.group(1).lower() for match in fillers))
        add("concision", 40, f"{len(fillers)} weak intensifiers", f"{listed} rarely add meaning. Cut them or pick a stronger word.",
            fillers[0].span())
    for match in list(_HEDGE_STACK.finditer(text))[:2]:
        add("concision", 38, "Double hedge", "One qualifier is enough.", match.span(), match.group().split()[0])
    concision = _bounded(100 - 14 * (len(wordy) + 0.5 * len(fillers)) * per_hundred)
    if not wordy and len(fillers) < 2:
        strengths.append("Little padding: few filler words or wordy phrases.")

    # Variety ----------------------------------------------------------------
    variety = 100.0
    if rhythm["uniform"]:
        variety -= 25
        add("variety", 42, "Sentences are nearly all the same length",
            f"They average {rhythm['mean']} words and rarely differ. Follow a long sentence with a short one.")
    elif len(sentences) >= 4:
        strengths.append("Sentence length varies, which keeps the rhythm natural.")
    openers = [span for span in sentences if span.text.lower().startswith(tuple(opener + "," for opener in BANNED_OPENERS))]
    if len(openers) >= 2 and len(openers) / len(sentences) > 0.15:
        variety -= min(30, 60 * len(openers) / len(sentences))
        add("variety", 48, f"{len(openers)} sentences open with a stock transition",
            "Words like “Moreover” and “Furthermore” are only needed when the link is not obvious.",
            (openers[0].start, openers[0].end))
    repeated = [issue for issue in issues if issue.rule_id == "REPEATED_OPENER"]
    if repeated:
        variety -= 10
        add("variety", 36, f"Several sentences in a row start with “{repeated[0].text}”",
            "Start one of them with a time, place or reason instead.", (repeated[0].offset, repeated[0].end))
    if vocabulary["repeated"] and vocabulary["repeated"][0]["count"] * 100 / words > 4 and words >= 60:
        worst = vocabulary["repeated"][0]
        variety -= 8
        add("variety", 30, f"“{worst['word']}” appears {worst['count']} times", "Use a pronoun or cut some of the repeats.")

    # Structure --------------------------------------------------------------
    paragraphs = [(match.start(), match.end()) for match in re.finditer(r"[^\n]+", text) if match.group().strip()]
    for start, end in paragraphs:
        count = len(word_spans(text[start:end]))
        if count > 220:
            add("structure", 44, f"Long paragraph ({count} words)", "Break it where the topic shifts; one main idea per paragraph.",
                (start, min(end, start + 120)))
    if words > 350 and len(paragraphs) == 1:
        add("structure", 50, "No paragraph breaks", "Split the text into paragraphs so readers can follow the argument.")

    # Audience ---------------------------------------------------------------
    if audience == "academic":
        found = list(_CONTRACTION.finditer(text))
        if found:
            add("audience", 46, f"{len(found)} {'contraction' if len(found) == 1 else 'contractions'}",
                "Academic writing usually spells these out: “do not”, “it is”.", found[0].span())
        casual = [match for match in _CASUAL.finditer(text) if match.group().lower() not in {"things", "really", "get", "got"}]
        if casual:
            add("audience", 44, f"Informal wording: “{casual[0].group()}”", "Choose a more precise academic term.", casual[0].span())
        for match in _VAGUE_SOURCE.finditer(text):
            span = next(span for span in sentences if span.start <= match.start() < span.end)
            if not _CITATION.search(span.text):
                add("audience", 65, "Claim without a source", "Name the study and cite it, or remove the claim.", (span.start, span.end))
                break
        if len(_FIRST_PERSON.findall(text)) >= 3:
            add("audience", 32, "Frequent first person", "Check that your department allows “I” in this kind of assignment.")
    elif audience == "business":
        jargon = list(_JARGON.finditer(text))
        if jargon:
            listed = ", ".join(dict.fromkeys(match.group().lower() for match in jargon))
            add("audience", 46, "Business jargon", f"Plain words are clearer than: {listed}.", jargon[0].span())

    scores = {"correctness": correctness, "clarity": clarity, "concision": concision, "variety": _bounded(variety)}
    overall = _bounded(0.35 * correctness + 0.3 * clarity + 0.2 * concision + 0.15 * scores["variety"])
    suggestions.sort(key=lambda item: -item["priority"])
    return {
        "overall": overall,
        "scores": scores,
        "tone": _tone(text, words),
        "suggestions": suggestions[:14],
        "strengths": strengths,
        "stats": stats,
        "reading_time_sec": max(1, round(words / 220 * 60)),
        "audience": audience,
    }
