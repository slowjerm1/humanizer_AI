"""Word-class awareness for safe substitution.

The ASSET lexicon is derived from human rewrites, and human rewrites are not
always same-class: "enhance" (verb) was aligned with "better" (adjective),
"copious" (adjective) with "big" (adjective, fine) but "analysis" with
"look at" (verb phrase). Substituting across word classes produces sentences
like "AI can better operational efficiency", which is the single most visible
way a rewriter "uses the wrong synonym".

This module gives each word a coarse class using suffix rules plus a curated
irregular list. It is deliberately small and explainable: no parser, no model.
Unknown words return ``None`` so callers can decide to leave them alone.
"""

from __future__ import annotations

from functools import lru_cache

NOUN = "noun"
VERB = "verb"
ADJECTIVE = "adjective"
ADVERB = "adverb"
FUNCTION = "function"

_DETERMINERS = {
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their", "another", "own", "same",
}
# Quantifiers pattern like adjectives ("many industries"), so a rank-based swap
# such as "numerous" -> "many" must stay legal.
_QUANTIFIERS = {
    "some", "any", "no", "every", "each", "either", "neither", "both", "all",
    "more", "most", "much", "many", "few", "several", "such", "enough", "less",
    "least",
}
_PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them",
    "who", "which", "what", "whose", "whom", "someone", "something", "anyone",
    "anything", "everyone", "everything", "nobody", "nothing",
}
_PREPOSITIONS = {
    "of", "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "out", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "as",
    "than", "via", "per", "upon", "within", "without", "among", "toward",
    "towards", "across", "along", "behind", "beyond", "despite", "except",
}
_CONJUNCTIONS = {
    "and", "but", "or", "nor", "so", "yet", "because", "although", "though",
    "while", "whereas", "if", "unless", "since", "whether", "that", "which",
}
_AUXILIARIES = {
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "have", "has", "had", "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "ought",
}
_COMMON_VERBS = {
    "use", "used", "uses", "using", "make", "made", "makes", "making", "get",
    "got", "gets", "getting", "give", "gave", "gives", "giving", "take", "took",
    "takes", "taking", "show", "showed", "shows", "showing", "shown", "help",
    "helped", "helps", "helping", "need", "needed", "needs", "want", "wanted",
    "wants", "find", "found", "finds", "finding", "think", "thought", "thinks",
    "know", "knew", "known", "knows", "say", "said", "says", "tell", "told",
    "tells", "see", "saw", "seen", "sees", "look", "looked", "looks", "come",
    "came", "comes", "go", "went", "goes", "keep", "kept", "keeps", "let",
    "begin", "began", "begun", "begins", "seem", "seemed", "seems", "leave",
    "left", "leaves", "call", "called", "calls", "try", "tried", "tries",
    "ask", "asked", "asks", "turn", "turned", "turns", "start", "started",
    "starts", "play", "played", "plays", "move", "moved", "moves", "live",
    "lived", "lives", "believe", "believed", "hold", "held", "bring",
    "brought", "happen", "happened", "write", "wrote", "written", "provide",
    "provided", "sit", "sat", "stand", "stood", "lose", "lost", "pay", "paid",
    "meet", "met", "run", "ran", "learn", "learned", "change", "changed",
    "lead", "led", "understand", "understood", "watch", "watched", "follow",
    "followed", "stop", "stopped", "create", "created", "speak", "spoke",
    "read", "spend", "spent", "grow", "grew", "open", "opened", "walk",
    "win", "won", "offer", "offered", "remember", "consider", "appear",
    "buy", "bought", "wait", "serve", "die", "died", "send", "sent", "build",
    "built", "stay", "fall", "fell", "cut", "reach", "kill", "remain",
    "carry", "suggest", "raise", "pass", "sell", "sold", "require", "report",
    "decide", "pull", "return", "explain", "hope", "develop", "accomplish",
    "improve", "enhance", "increase", "reduce", "mitigate", "facilitate",
    "utilize", "utilise", "leverage", "ensure", "achieve", "address",
    "examine", "analyse", "analyze", "assess", "evaluate", "establish",
    "implement", "conduct", "perform", "demonstrate", "indicate", "reflect",
    "maintain", "obtain", "purchase", "assist", "attempt", "commence",
    "terminate", "modify", "generate", "allocate", "optimize", "optimise",
    "transform", "impact", "affect", "differ", "compare", "relate", "include",
}
_IRREGULAR_ADJECTIVES = {
    "better", "best", "worse", "worst", "good", "bad", "big", "small", "large",
    "little", "many", "much", "few", "more", "most", "less", "least", "huge",
    "tiny", "key", "main", "major", "minor", "able", "unable", "likely",
    "unlikely", "certain", "clear", "full", "whole", "own", "same", "other",
    "such", "vital", "crucial", "pivotal", "significant", "numerous", "ample",
    "copious", "myriad", "plethora", "essential", "important", "valuable",
    "robust", "comprehensive", "substantial", "considerable", "adequate",
    "appropriate", "effective", "efficient", "reliable", "accurate", "rapid",
    "modern", "current", "recent", "novel", "complex", "simple", "difficult",
    "easy", "possible", "necessary", "available", "various", "diverse",
}
_NOUN_SUFFIXES = (
    "tion", "sion", "ment", "ness", "ity", "ence", "ance", "ism", "ist",
    "ship", "hood", "dom", "age", "ery", "acy", "ure", "or", "er", "ee",
    "ology", "graphy", "ics", "sis", "tude", "gy", "ty", "cy", "phy",
)
# -ant/-ent adjectives (also -ance/-ence nouns) need their own lists.
_ADJECTIVE_SUFFIXES = (
    "able", "ible", "al", "ial", "ic", "ical", "ive", "ous", "ious", "ful",
    "less", "ish", "ary", "ory", "ent", "ant", "ly",
)
# -al words that are nouns, not adjectives.
_AL_NOUNS = {
    "capital", "hospital", "material", "animal", "signal", "journal", "metal",
    "festival", "approval", "arrival", "survival", "trial", "denial",
    "proposal", "refusal", "removal", "renewal", "withdrawal", "memorial",
    "potential", "sequential", "manual", "crystal", "funeral", "interval",
    "mineral", "monument", "rental", "principal", "ritual", "scandal",
    "serial", "terminal", "tutorial", "arsenal", "cardinal", "cathedral",
    "chemical", "advent",
}
_ADVERB_SUFFIXES = ("ly",)
_VERB_SUFFIXES = ("ize", "ise", "ify", "ate", "en")
# -ate words are usually nouns ("climate", "state"); only these are verbs.
_ATE_VERBS = {
    "facilitate", "indicate", "demonstrate", "allocate", "evaluate",
    "generate", "integrate", "accelerate", "articulate", "communicate",
    "estimate", "regulate", "motivate", "illustrate", "participate",
    "calculate", "operate", "create", "relate", "debate", "dictate",
    "cultivate", "validate", "eliminate", "dominate", "nominate", "locate",
}
# Nouns ending in -er/-or that are common enough to get wrong.
_ANCE_ADJECTIVES = {
    "abundant", "absent", "accident", "ancient", "apparent", "brilliant",
    "consistent", "constant", "convenient", "current", "decent", "different",
    "distant", "efficient", "elephant", "evident", "excellent", "frequent",
    "giant", "important", "independent", "instant", "intelligent", "patient",
    "permanent", "pertinent", "pleasant", "present", "prominent", "prudent",
    "recent", "relevant", "reluctant", "resident", "silent", "student",
    "sufficient", "transparent", "urgent", "violent",
}
_ER_NOUNS = {
    "water", "power", "number", "order", "paper", "matter", "letter", "member",
    "report", "result", "factor", "answer", "computer", "worker", "teacher",
    "writer", "reader", "leader", "user", "market", "sector", "centre",
    "center", "theatre", "theater", "brother", "sister", "mother", "father",
    "daughter", "weather", "whether", "either", "neither", "rather", "other",
    "another", "together", "however", "whatever", "whenever", "wherever",
    "character", "parameter", "barrier", "career", "layer", "corner",
}
_FUNCTION_WORDS = (
    _DETERMINERS | _PRONOUNS | _PREPOSITIONS | _CONJUNCTIONS | _AUXILIARIES
    | {"not", "n't", "very", "too", "also", "just", "only", "even", "still",
       "already", "always", "never", "often", "sometimes", "usually", "well"}
)


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ses") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _lookup(word: str) -> str | None:
    """Classify a lowercase word, or return None when it is ambiguous."""
    word = word.strip(".,;:!?()[]{}\"'“”‘’—–-").lower()
    if not word or not word.replace("'", "").replace("-", "").isalpha():
        return None
    if word in _FUNCTION_WORDS:
        return FUNCTION
    if word in _COMMON_VERBS:
        return VERB
    if word in _IRREGULAR_ADJECTIVES or word in _QUANTIFIERS:
        return ADJECTIVE
    if word.endswith(_ADVERB_SUFFIXES) and word not in _ER_NOUNS:
        return ADVERB
    if word.endswith(_VERB_SUFFIXES):
        if word.endswith("ate") and word not in _ATE_VERBS:
            return NOUN
        return VERB
    if word.endswith("ing") and len(word) > 5:
        return VERB
    if word.endswith("ed") and len(word) > 4:
        return VERB
    if word in _ANCE_ADJECTIVES:
        return ADJECTIVE
    if word in _AL_NOUNS:
        return NOUN
    if word.endswith(_ADJECTIVE_SUFFIXES) and not word.endswith(("ance", "ence")):
        return ADJECTIVE
    if word in _ER_NOUNS:
        return NOUN
    if word.endswith(_NOUN_SUFFIXES) and len(word) > 4:
        return NOUN
    base = _singular(word)
    if base != word:
        return _lookup(base)
    return None


@lru_cache(maxsize=20_000)
def class_of(word: str) -> str | None:
    """Public, cached word-class lookup."""
    return _lookup(word)


# Function words that legitimately replace an adverb: "approximately" -> "about"
# and "commonly" -> "often" are good rewrites; "appeared" -> "was" is not.
FUNCTION_TARGETS_ALLOWED = {
    "about", "around", "nearly", "almost", "over", "often", "usually",
    "sometimes", "rarely", "never", "always", "still", "already", "just",
    "only", "then", "there", "now", "soon", "later", "once", "so", "very",
    "too", "well", "first", "most", "less", "least", "much", "many", "some",
    "all", "both", "each", "every", "no", "not", "up", "down", "out",
}


def compatible(source: str, target: str) -> bool:
    """True when a substitution keeps the word class, or when either is unknown.

    Unknown words are allowed because refusing to rewrite anything unrecognised
    would make the lexicon useless; the curated blocklist handles the rest.
    """
    source_class = class_of(source)
    first_target = target.split()[0] if " " in target else target
    target_class = class_of(first_target)
    if source_class is None or target_class is None:
        return True
    # A closed-class source word is never a synonym for anything.
    if source_class == FUNCTION:
        return False
    if target_class == FUNCTION:
        return source_class == ADVERB and first_target.lower() in FUNCTION_TARGETS_ALLOWED
    return source_class == target_class
