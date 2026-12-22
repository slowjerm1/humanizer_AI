"""Offline proofreader: spelling, grammar, punctuation, capitals and style.

Every finding carries its position, a plain explanation and, where possible, a
replacement. ``auto`` marks fixes that are safe to apply without a person
looking at them; the rest are suggestions, because the rule cannot see enough
context to be sure. This is a rule-based checker, not a parser: it is tuned to
stay quiet rather than to "correct" good writing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from ai_engine import proofreading_data as data
from ai_engine import resources, spelling
from ai_engine.textutils import (
    FUNCTION_WORDS,
    count_syllables,
    preserve_case,
    sentence_spans,
    word_spans,
)

DIALECTS = ("any", "en-GB", "en-US")
MAX_ISSUES = 500


@dataclass
class Issue:
    offset: int
    length: int
    category: str  # spelling | grammar | word_choice | punctuation | capitalization | style
    rule_id: str
    message: str
    replacements: list[str] = field(default_factory=list)
    auto: bool = False
    severity: str = "error"  # error | suggestion
    text: str = ""

    @property
    def end(self) -> int:
        return self.offset + self.length


def _alt(words) -> str:
    return "|".join(sorted((re.escape(word) for word in words), key=len, reverse=True))


_NOUN_PLURAL = _alt(data.PLURALS.values())
_NOUN_SINGULAR = _alt(data.PLURALS)
_VERB_BASE = _alt(data.VERBS)
_VERB_THIRD = _alt(data.THIRD_TO_BASE)
_MODAL = r"can|could|will|would|shall|should|must|might|may|can't|cannot|couldn't|won't|wouldn't|shouldn't|mustn't"
_DO = r"do|does|did|don't|doesn't|didn't|do not|does not|did not"
# After a noun phrase, one of these shows that the noun was its last word. In
# "many student groups" the noun is a modifier, and nothing is wrong with it.
_NP_END = (
    r"(?=\s*[.,;:!?)]|\s*$|\s+(?:is|are|was|were|has|have|had|do|does|did|can|could|will|would|should|may|might|"
    r"must|in|on|at|of|to|from|for|with|by|about|and|or|but|because|that|who|which|when|while|if|so|as|than|not|"
    r"into|during|after|before|without|also|often|always|never)\b)"
)
_CLAUSE_START = "(?:" + "|".join(
    rf"(?<={lead})" for lead in (
        "^", r"[.!?;,]\s", *(rf"\b{word}\s" for word in (
            "because", "but", "that", "when", "where", "so", "while", "if", "nowadays", "today", "think",
            "believe", "although", "since", "however", "then",
        )),
    )
) + ")"
_NUMBER = r"two|three|four|five|six|seven|eight|nine|ten|twenty|many|several|few|various|both|numerous|these|those"

class _Rule:
    """A regex plus a function that decides the replacement (None = no issue)."""

    def __init__(self, rule_id, category, pattern, fix, message, auto=True, severity="error", group=0):
        self.rule_id, self.category, self.fix, self.message = rule_id, category, fix, message
        self.auto, self.severity, self.group = auto, severity, group
        self.regex = re.compile(pattern, re.IGNORECASE | re.MULTILINE)

    def find(self, text: str) -> Iterator[Issue]:
        for match in self.regex.finditer(text):
            source = match.group(self.group)
            target = self.fix(match, text) if callable(self.fix) else match.expand(self.fix)
            if target is None or target == source:
                continue
            if source[:1].isupper() and not source.startswith("I ") and source != "I":
                target = target[:1].upper() + target[1:]
            message = self.message.format(source=source, target=target)
            yield Issue(match.start(self.group), len(source), self.category, self.rule_id, message,
                        [target], self.auto, self.severity, source)


RULES: list[_Rule] = []


def _rule(*args, **kwargs) -> None:
    RULES.append(_Rule(*args, **kwargs))


def _before(text: str, start: int, count: int = 1) -> list[str]:
    """The ``count`` words before ``start`` in the same clause, nearest first."""
    clause = re.split(r"[.!?;:,()\"“”\n]", text[max(0, start - 80):start])[-1]
    return [word.lower() for word in re.findall(r"[A-Za-z'’]+", clause)][::-1][:count]


# --- confused words --------------------------------------------------------
_CW = "word_choice"
_rule("THEIR_THERE", _CW, r"\btheir (?=(?:is|are|was|were|has been|have been|will be|exists?|seems?)\b)", "there ",
      "Use “there” to say that something exists; “their” shows possession.")
_rule("THEYRE_THERE", _CW, r"\bthey're (?=(?:is|are|was|were)\b)", "there ",
      "Use “there” here; “they're” means “they are”.")
_rule("THERE_THEIR", _CW, rf"\bthere (?=(?:own|{_alt(set(data.PLURALS) - {'way', 'part', 'number'})}|parents|children|lives|families|jobs|homes|friends)\b)",
      lambda m, t: None if _before(t, m.start()) and _before(t, m.start())[0] in {"is", "are", "was", "were", "from", "over", "out", "up", "be"} else "their ",
      "“There” is a place. Use “their” for something that belongs to them.")
_rule("THERE_THEIR_OBJECT", _CW, r"\b((?:using|with|about|improve|improving|spend|lose|losing|receive|received|recieved|finish|change|changing) )there "
      r"(?=(?!(?:being|is|are|was|were|will|not|to|and|or|but|have|has|had|by|for|in|on|at|from|with|when|until|because|if|as)\b)[a-z]{3,}(?<!ly)(?<!ing)\b)", r"\1their ",
      "“There” is a place. Use “their” for something that belongs to them.")
_rule("THEIR_THEYRE", _CW, r"\btheir (?=(?:going to|not|trying|doing|working on|happy|very|always|all)\b)", "they're ",
      "“They're” is short for “they are”.")
_rule("YOUR_YOURE", _CW, r"\byour (?=(?:welcome\b(?!\s+(?:message|email|note|pack|party|speech|back))|going to|not |right[.!?]|wrong[.!?]|the best|a |an |very |always |able to|trying to))",
      "you're ", "“You're” is short for “you are”; “your” shows possession.")
_rule("YOURE_YOUR", _CW, r"\byou're (?=own\b)", "your ", "Use “your” for possession.")
_rule("ITS_IT_IS", _CW, r"\bits (?=(?:a|an|the|not|been|very|important|necessary|clear|possible|impossible|difficult|easy|hard|really|so|too|going to|true|because|just|always|also|about time|better to|good to|likely)\b(?!-))",
      lambda m, t: None if _before(t, m.start()) and _before(t, m.start())[0] in {"of", "in", "on", "with", "for", "from", "to", "by", "has", "have"} else "it's ",
      "“It's” is short for “it is”; “its” shows possession.")
_rule("IT_IS_ITS", _CW, r"\bit's (?=(?:own|impact|effect|effects|name|role|purpose|value|members|users|customers|economy|people|citizens|main|size|history|culture|population|government)\b)",
      "its ", "“Its” (no apostrophe) shows possession.")
_rule("COULD_OF", _CW, r"\b(could|should|would|must|might|may) of\b(?! course)", r"\1 have", "Write “{target}”; “of” is not a verb.")
_rule("THEN_THAN", _CW, rf"\b((?:{_alt(data.COMPARATIVES)}|rather|other)|(?:more|less|fewer) (?!than )[a-z]+) then\b(?=\s+[a-z])",
      lambda m, t: None if t[m.end():].lstrip().startswith(("we", "i ", "he ", "she ", "they", "it ", "you")) and "rather" not in m.group(0) else m.group(1) + " than",
      "Use “than” in a comparison; “then” is about time.")
_rule("LOOSE_LOSE", _CW, r"\b((?:to|will|can|could|would|may|might|not|don't|didn't) )loose\b(?! (?:ends|change))", r"\1lose",
      "“Lose” is the verb; “loose” means not tight.")
_rule("EFFECT_AFFECT", _CW, r"\b((?:to|will|can|could|would|may|might|not|also|directly|negatively|positively|does|did) )effect(?= (?:the|our|us|people|their|your|my|his|her|its|them|many|students|children|human|both|how|your)\b)(?! the (?:change|transition))", r"\1affect",
      "“Affect” is the verb; “effect” is usually the noun.")
_rule("AFFECT_EFFECT", _CW, r"\b((?:the|an|a|negative|positive|main|side|harmful|big|major|significant|adverse|bad|good) )affect(s?)(?= (?:of|on|is|are|was)\b)", r"\1effect\2",
      "“Effect” is the noun; “affect” is the verb.")
_rule("TO_TOO", _CW, r"\bto (?=(?:much|many)\b(?! (?:of|people who))|(?:late|early|expensive|difficult|small|big|large|slow|fast|young|old|heavy|long|short|high|low|weak|tired|busy|dangerous|hot|cold) (?:to|for)\b)",
      lambda m, t: None if _before(t, m.start()) and _before(t, m.start())[0] in {"due", "thanks", "according", "from", "compared", "similar", "important", "known", "familiar", "attractive", "appeal", "appeals", "lead", "leads", "led", "leading", "contribute", "contributes", "contributed", "add", "adds", "access", "belong", "belongs", "apply", "applies", "related", "back"} else "too ",
      "“Too” means more than enough.")
_rule("ADVICE_ADVISE", _CW, r"\b((?:to|will|would|can|could|should|I|we|they) )advice\b", r"\1advise", "“Advise” is the verb; “advice” is the noun.")
_rule("ADVISE_ADVICE", _CW, r"\b((?:some|any|good|bad|the|my|your|his|her|their|this|useful|of) )advise\b", r"\1advice", "“Advice” is the noun; “advise” is the verb.")
_rule("WHOS_WHOSE", _CW, r"\bwho's (?=(?:name|names|job|work|parents|children|idea|house|car|family|book|life|lives|responsibility)\b)", "whose ",
      "“Whose” shows possession; “who's” means “who is”.")
_rule("PASSED_PAST", _CW, r"\b(in the|over the|for the) passed\b", r"\1 past", "Use “past” for time gone by.")
_rule("PEACE_PIECE", _CW, r"\ba peace of (?=(?:paper|advice|information|cake|work|land|news|music|equipment)\b)", "a piece of ", "“Piece” means a part; “peace” is the absence of war.")
_rule("ALOT_LOT", _CW, r"\ba lots of\b", "a lot of", "Write “a lot of” or “lots of”.")
_rule("DESPITE_OF", _CW, r"\bdespite of\b", "despite", "“Despite” takes no “of”; “in spite of” does.")
_rule("OTHER_HAND", _CW, r"\bin the other hand\b", "on the other hand", "The phrase is “on the other hand”.")
_rule("IN_CONTRARY", _CW, r"\b(?:in|at) the contrary\b", "on the contrary", "The phrase is “on the contrary”.")
_rule("NOWADAYS", _CW, r"\b(?:now a days|now-a-days|nowaday)\b", "nowadays", "Write “nowadays” as one word.")
_rule("EVERY_DAY", _CW, r"\beveryday(?=\s*[.!?]|\s+(?:I|we|he|she|they)\b)", "every day", "“Every day” means each day; “everyday” is an adjective.")
_rule("EVERY_DAY_LINK", _CW, r"\beveryday(?=,? (?:and|but|because|so|when|if|at|with) )",
      lambda m, t: "every day" if _before(t, m.start()) and _before(t, m.start())[0] not in {
          "the", "an", "of", "in", "for", "from", "with", "and", "both", "their", "our", "his", "her", "my", "your", "its",
          "is", "are", "was", "were", "more", "very", "as", "this", "that", "to", "these", "those", "or", "some", "most"} else None,
      "“Every day” means each day; “everyday” is an adjective.")
_rule("MAY_BE", _CW, r"\bmay be(?= (?:he|she|they|we|you|it) (?:is|are|was|were|will|can|should))", "maybe", "“Maybe” means perhaps.")
_rule("LESS_FEWER", _CW, rf"\bless (?={_NOUN_PLURAL}\b)(?!(?:minutes|hours|days|weeks|months|years|costs|prices|taxes|fees|people)\b)", "fewer ",
      "Use “fewer” with things you can count.")
_rule("MUCH_MANY", _CW, rf"\bmuch (?=(?:{_NOUN_PLURAL})\b)", "many ", "Use “many” with things you can count.")
_rule("AMOUNT_NUMBER", _CW, rf"\b(a|the|large|small|huge) amount of (?=(?:{_NOUN_PLURAL})\b)", r"\1 number of ",
      "Use “number of” with things you can count.", severity="suggestion", auto=False)

# --- agreement --------------------------------------------------------------
_G = "grammar"
_PRONOUNS = {"he", "she", "it", "i", "you", "we", "they", "him", "her", "me", "them", "us", "who"}
_BLOCK_SUBJECT = {"of", "between", "to", "with", "for", "like", "as", "than", "and", "or", "from", "about", "by"}
_BLOCK_BARE = {
    "do", "does", "did", "don't", "doesn't", "didn't", "can", "could", "will", "would", "shall", "should", "must",
    "may", "might", "let", "lets", "make", "makes", "made", "help", "helps", "helped", "see", "saw", "hear", "watch",
    "have", "if", "that", "whether", "lest", "had", "cannot", "can't", "won't", "nor", "neither", "why", "where",
}


def _subject_ok(match, text, extra=frozenset()) -> bool:
    before = _before(text, match.start(), 2)
    if before[:1] == ["and"]:
        # "he and she have" is one plural subject; "... home and she have" is not.
        return len(before) == 1 or before[1] not in _PRONOUNS
    return not before or before[0] not in (_BLOCK_SUBJECT | extra)


_PRONOUN_BE = {
    "i": {"is": "am", "are": "am", "were": None, "has": "have", "does": "do", "doesn't": "don't", "isn't": "am not"},
    "he": {"am": "is", "are": "is", "have": "has", "do": "does", "don't": "doesn't", "aren't": "isn't", "haven't": "hasn't"},
    "we": {"is": "are", "am": "are", "was": "were", "has": "have", "does": "do", "doesn't": "don't", "isn't": "aren't",
           "wasn't": "weren't", "hasn't": "haven't"},
}
for _same, _keys in (("he", ("she", "it")), ("we", ("they", "you"))):
    for _key in _keys:
        _PRONOUN_BE[_key] = _PRONOUN_BE[_same]


def _fix_pronoun_be(match, text):
    pronoun, verb = match.group(1).lower(), match.group(2).lower()
    if not _subject_ok(match, text, _BLOCK_BARE if pronoun in {"he", "she", "it"} else {"why"}):
        return None
    # "Do you has" is wrong, "how much it has" is not: only the pronoun matters here.
    target = _PRONOUN_BE[pronoun].get(verb)
    return f"{match.group(1)} {target}" if target else None


_rule("PRONOUN_VERB", _G, r"\b(I|he|she|it|we|they|you) (is|are|am|was|were|has|have|do|does|don't|doesn't|isn't|aren't|wasn't|hasn't|haven't)\b(?! I\b)",
      _fix_pronoun_be, "The verb must agree with its subject: “{target}”.")


def _fix_third(match, text):
    if not _subject_ok(match, text, _BLOCK_BARE | {"it"}):
        return None
    verb = match.group(3).lower()
    if verb in {"be", "read", "put", "set", "let", "cut", "need"}:
        return None
    return f"{match.group(1)} {match.group(2) or ''}{data.third_person(verb)}"


_rule("PRONOUN_THIRD", _G, rf"\b(he|she|it) ((?:also|always|often|usually|never|only|really|still) )?({_VERB_BASE})\b(?!['’-])", _fix_third,
      "After “he”, “she” or “it” the present-tense verb takes “-s”: “{target}”.")


def _fix_plain(match, text):
    if not _subject_ok(match, text):
        return None
    base = data.THIRD_TO_BASE[match.group(3).lower()]
    return f"{match.group(1)} {match.group(2) or ''}{base}"


_rule("PRONOUN_PLAIN", _G, rf"\b(I|we|they|you) ((?:also|always|often|usually|never|only|really|still) )?({_alt(set(data.THIRD_TO_BASE) - {'is', 'has', 'does'})})\b", _fix_plain,
      "After “I”, “we”, “you” or “they” the verb takes no “-s”: “{target}”.")

_THERE = r"\bthere"


def _fix_there(match, text):
    verb, noun = match.group(1).lower(), match.group(3).lower()
    if noun in data.SINGULARS or noun in {"people", "children", "men", "women"}:
        target = {"is": "are", "was": "were", "has been": "have been"}.get(verb)
    else:
        target = None
    return f"{match.group(0)[:5]} {target} {match.group(2) or ''}{match.group(3)}" if target else None


_rule("THERE_IS_PLURAL", _G, rf"{_THERE} (is|was|has been) ((?:many|several|some|few|various|two|three|four|five|also|no|different|other|also many) )?({_NOUN_PLURAL})\b", _fix_there,
      "Use a plural verb with a plural noun: “{target}”.")
_rule("THERE_IS_MANY", _G, rf"{_THERE} (is|was) (?=(?:many|several|various|numerous|lots of|a lot of (?:{_NOUN_PLURAL})|two|three|four|five|six)\b)(?!many a )",
      lambda m, t: f"{m.group(0)[:5]} {'are' if m.group(1).lower() == 'is' else 'were'} ", "Use a plural verb with a plural noun: “{target}”.")


def _fix_det_plural_subject(match, text):
    verb = match.group(4).lower()
    target = {"is": "are", "was": "were", "has": "have", "does": "do", "doesn't": "don't", "isn't": "aren't",
              "wasn't": "weren't", "hasn't": "haven't"}.get(verb)
    return f"{match.group(1) or ''}{match.group(2) or ''}{match.group(3)} {target}" if target else None


_rule("PLURAL_SUBJECT", _G, rf"{_CLAUSE_START}((?:the|these|those|many|some|most|all|our|their|my|his|her|your|several|few) )?((?:young|old|new|poor|rich|other|different|modern|most|social|local|public|main) )?({_NOUN_PLURAL}) (is|was|has|does|doesn't|isn't|wasn't|hasn't)\b",
      _fix_det_plural_subject, "The subject is plural, so the verb must be too: “{target}”.")


def _fix_det_singular_subject(match, text):
    noun, verb = match.group(3).lower(), match.group(4).lower()
    if noun in data.COLLECTIVE:
        return None
    target = {"are": "is", "have": "has", "do": "does", "don't": "doesn't", "aren't": "isn't", "haven't": "hasn't"}.get(verb)
    return f"{match.group(1)}{match.group(2) or ''}{match.group(3)} {target}" if target else None


_rule("SINGULAR_SUBJECT", _G, rf"{_CLAUSE_START}((?:the|this|that|a|an|each|every|my|his|her|our|their|your|one) )((?:young|old|new|poor|rich|other|main|first|second|last|next) )?({_NOUN_SINGULAR}) (are|have|do|don't|aren't|haven't)\b",
      _fix_det_singular_subject, "The subject is singular, so the verb must be too: “{target}”.")
_rule("UNCOUNTABLE_SUBJECT", _G, rf"{_CLAUSE_START}((?:the |this |that |our |their |my |his |her |your )?(?:{_alt(data.UNCOUNTABLE_SUBJECTS)})) (are|were|have|do|don't|aren't)\b(?! (?:you|we|they|i)\b)",
      lambda m, t: f"{m.group(1)} { {'are': 'is', 'were': 'was', 'have': 'has', 'do': 'does'}.get(m.group(2).lower()) or {'don' + chr(39) + 't': 'doesn' + chr(39) + 't'}.get(m.group(2).lower(), 'isn' + chr(39) + 't')}",
      "This noun is uncountable, so the verb is singular: “{target}”.")
_rule("PEOPLES", _G, r"\b(a lot of|many|some|most|these|those|other|young|old|poor|rich|few|several) peoples\b(?!')", r"\1 people",
      "“People” is already plural.")
_rule("PEOPLE_IS", _G, rf"{_CLAUSE_START}((?:the |many |some |most |these |those |young |old |poor |rich |other )?(?:people|children|men|women)) (is|was|has|does|doesn't|isn't)\b",
      lambda m, t: f"{m.group(1)} { {'is': 'are', 'was': 'were', 'has': 'have', 'does': 'do'}.get(m.group(2).lower()) or {'isn' + chr(39) + 't': 'aren' + chr(39) + 't'}.get(m.group(2).lower(), 'don' + chr(39) + 't')}",
      "“People”, “children”, “men” and “women” are plural: “{target}”.")
_rule("PEOPLE_VERBS", _G, rf"{_CLAUSE_START}((?:the |many |some |most |these |those |young |old |poor |rich |other )?(?:people|children|men|women|students|teachers|parents|farmers|workers) (?:also |always |often |usually |never )?)({_alt(set(data.THIRD_TO_BASE) - {'is', 'has', 'does', 'works', 'needs', 'studies', 'uses', 'plays', 'cares', 'visits', 'offers', 'plans', 'changes', 'claims', 'causes', 'drives', 'answers', 'hopes', 'cries', 'talks', 'walks', 'looks', 'measures', 'reaches', 'supports', 'views', 'wishes', 'worries', 'laughs', 'smiles', 'travels', 'influences', 'increases', 'fights', 'runs', 'rides', 'catches', 'breaks', 'watches', 'stops', 'starts', 'stands', 'shows'})})\b",
      lambda m, t: m.group(1) + data.THIRD_TO_BASE[m.group(2).lower()], "The subject is plural, so the verb takes no “-s”: “{target}”.")
_rule("EVERYONE_ARE", _G, r"\b(everyone|everybody|someone|somebody|nobody|no one|anyone|anybody|everything|nothing|something) (are|have|were|do|don't)\b",
      lambda m, t: None if not _subject_ok(m, t, _BLOCK_BARE) else f"{m.group(1)} { {'are': 'is', 'have': 'has', 'were': 'was', 'do': 'does'}.get(m.group(2).lower(), 'doesn' + chr(39) + 't')}",
      "“{source}”: words like this one are singular, so write “{target}”.")
# "This results in ..." and "this costs more" are verbs, not plural nouns.
_VERB_LIKE = {data.PLURALS[noun] for noun in data.PLURALS if noun in data.VERBS} | {
    "results", "costs", "benefits", "questions", "types", "forms", "figures", "samples", "processes", "risks", "books",
    "places", "challenges", "threats", "numbers", "farms", "shops", "services", "stages", "factors", "features",
    "functions", "impacts", "conditions", "trends", "patterns", "increases", "decreases", "weathers", "rules", "details",
    "values", "links", "steps", "votes", "dreams", "houses", "names", "terms", "titles", "phones", "messages", "debates",
}
_rule("THIS_PLURAL", _G, rf"\bthis ({_alt(set(data.PLURALS.values()) - _VERB_LIKE)}|people|children)\b(?!['’])", r"these \1",
      "Use “these” with a plural noun: “{target}”.")
_rule("THIS_ARE", _G, r"\bthis are\b", lambda m, t: "these are" if _subject_ok(m, t) else None, "Use “these” with “are”.")
_rule("THESE_IS", _G, r"\b(these|those) (is|was)\b", lambda m, t: f"{m.group(1)} {'are' if m.group(2).lower() == 'is' else 'were'}", "Use a plural verb after “these” and “those”.")
_NUMBER_LEFT = {"twenty", "thirty", "forty", "fifty", "hundred", "a", "every", "of", "and"}
_rule("PLURAL_NEEDED", _G, rf"\b((?:{_NUMBER}) )({_NOUN_SINGULAR})\b(?![-'’]){_NP_END}",
      lambda m, t: None if _before(t, m.start())[:1] and _before(t, m.start())[0] in _NUMBER_LEFT
      and m.group(1).lower() not in {"these ", "those "} else m.group(1) + data.PLURALS[m.group(2).lower()],
      "This needs the plural: “{target}”.")
_rule("ONE_OF_THE", _G, rf"\b(one of (?:the|my|our|their|his|her|these|those) (?:(?:most|best|biggest|main|major|greatest|worst|key) )?(?:(?:important|serious|common|popular|effective|useful|difficult) )?)((?!number\b|time\b)(?:{_NOUN_SINGULAR}))\b(?![-'’]){_NP_END}",
      lambda m, t: m.group(1) + data.PLURALS[m.group(2).lower()], "“One of the …” is followed by a plural: “{target}”.")
_rule("SINGULAR_NEEDED", _G, rf"\b((?:a|an|each|every|another) )({_alt(set(data.SINGULARS) - {'costs', 'means', 'series', 'uses', 'works', 'studies', 'offices'})})\b(?![-'’]){_NP_END}",
      lambda m, t: m.group(1) + data.SINGULARS[m.group(2).lower()], "Use the singular after “{source}”: “{target}”.")
_rule("UNCOUNTABLE", _G, rf"\b({_alt(data.UNCOUNTABLE)})\b", lambda m, t: data.UNCOUNTABLE[m.group(1).lower()], "“{source}” is not a standard plural; write “{target}”.")
_rule("AN_INFORMATION", _G, rf"\b(an?) ((?:useful|important|good|new|great|bad) )?({_alt(data.UNCOUNTABLE_SINGULAR - {'research', 'traffic', 'evidence', 'progress', 'software', 'hardware', 'feedback'})}){_NP_END}",
      lambda m, t: f"{m.group(2) or ''}{m.group(3)}", "This noun cannot be counted, so it takes no “a” or “an”. “Some” or “a piece of” also work.")

# --- verb forms --------------------------------------------------------------
_IRREGULAR_PAST = _alt((set(data.PAST_TO_BASE) & {forms[0] for forms in data.IRREGULAR.values()}) - data.AMBIGUOUS_PAST)


def _to_base(word: str) -> str | None:
    word = word.lower()
    if word in {"was", "were", "is", "are", "been", "am"}:
        return "be"
    return data.THIRD_TO_BASE.get(word) or data.PAST_TO_BASE.get(word) or data.GERUND_TO_BASE.get(word)


def _fix_after_modal(match, text):
    before = _before(text, match.start())
    modal = match.group(1)
    if before and before[0] in {"the", "a", "his", "her", "my", "free", "good", "their", "this", "political", "in", "of", "since", "last"}:
        return None  # "his will", "in May"
    if modal[0].isupper() and modal.lower() in {"may", "will"} and before:
        return None
    base = _to_base(match.group(3))
    return f"{modal} {match.group(2) or ''}{base}" if base else None


_rule("MODAL_BASE", _G, rf"\b({_MODAL}) ((?:not|also|never|always|only|often) )?({_VERB_THIRD}|{_IRREGULAR_PAST}|{_alt({past for past in data.PAST_TO_BASE if past.endswith('ed')} - {'used', 'increased', 'need'})}|was|were|been|{_alt(set(data.GERUND_TO_BASE) - {'being'})})\b",
      _fix_after_modal, "After “can”, “will”, “should” and similar, use the base form: “{target}”.")
_rule("DO_BASE", _G, rf"\b(didn't|doesn't|don't|did not|does not|do not) ((?:also|even|ever|really|always) )?({_VERB_THIRD}|{_IRREGULAR_PAST}|{_alt(past for past in data.PAST_TO_BASE if past.endswith('ed'))})\b",
      lambda m, t: f"{m.group(1)} {m.group(2) or ''}{_to_base(m.group(3))}", "After “do”, “does” or “did”, use the base form: “{target}”.")
_rule("TO_BASE", _G, rf"\b(to) ({_alt((set(data.PAST_TO_BASE) & {forms[0] for forms in data.IRREGULAR.values()}) - data.AMBIGUOUS_PAST - {'fell', 'made', 'lost', 'built', 'held', 'paid', 'told', 'taught', 'meant', 'kept', 'sent', 'sold', 'heard', 'spent', 'said', 'thought', 'had'})}|was|were|is|has|goes|does|makes|takes|gets|gives|becomes|knows|sees)\b",
      lambda m, t: None if _before(t, m.start()) and _before(t, m.start())[0] in {"according", "similar", "compared", "contrary", "belongs", "listen", "close"} else f"{m.group(1)} {_to_base(m.group(2))}",
      "After “to”, use the base form: “{target}”.")
_rule("PERFECT_PARTICIPLE", _G, rf"\b(have|has|had|haven't|hasn't|hadn't|I've|we've|they've|you've) ((?:not|never|already|just|also|always|recently) )?({_alt(set(data.PAST_TO_PARTICIPLE) - {'forgot'})})\b",
      lambda m, t: f"{m.group(1)} {m.group(2) or ''}{data.PAST_TO_PARTICIPLE[m.group(3).lower()]}", "After “have”, “has” or “had”, use the past participle: “{target}”.")
_rule("AM_AGREE", _G, r"\b(I|we|they|you) (?:am|are) (agree|disagree)\b", r"\1 \2", "“Agree” is a verb, so it does not need “am” or “are”.")
_rule("GERUND_AFTER", _G, rf"\b((?:enjoy|enjoys|enjoyed|avoid|avoids|avoided|finish|finished|look forward|looking forward|looks forward) )(to )({_VERB_BASE})\b",
      lambda m, t: f"{m.group(1)}{'to ' if 'forward' in m.group(1).lower() else ''}{data.gerund(m.group(3).lower())}", "Use the “-ing” form here: “{target}”.")
_rule("DISCUSS_ABOUT", _G, r"\b(discuss|discusses|discussed|discussing) about\b", r"\1", "“Discuss” takes a direct object, without “about”.")
_rule("EMPHASIZE_ON", _G, r"\b(emphasi[sz]e|emphasi[sz]es|emphasi[sz]ed|emphasi[sz]ing) on\b", r"\1", "“Emphasise” takes a direct object, without “on”.")
_rule("DEPEND_OF", _G, r"\b(depend|depends|depended|depending) (?:of|from)\b", r"\1 on", "The preposition is “on”: “{target}”.")
_rule("INTERESTED_ON", _G, r"\binterested (?:on|about|for|at)\b", "interested in", "The preposition is “in”: “interested in”.")
_rule("MARRIED_WITH", _G, r"\bmarried with (?=(?:a|an|the|my|his|her|someone)\b)", "married to ", "The preposition is “to”: “married to”.")
_rule("CAPABLE_TO", _G, rf"\bcapable to ({_VERB_BASE})\b", lambda m, t: "capable of " + data.gerund(m.group(1).lower()), "“Capable” is followed by “of” and the “-ing” form.")
_rule("LISTEN_TO", _G, r"\b(listen|listens|listened|listening) (?=(?:music|songs|the|my|your|his|her|their|our|me|him|them|us)\b)", r"\1 to ", "“Listen” is followed by “to”.")
_rule("EXPLAIN_ME", _G, r"\b(explain|explains|explained) (me|him|us|them)\b(?= (?:the|how|why|what|that|about))", r"\1 to \2", "Write “explain to someone”.")
_rule("SINCE_FOR", _G, r"\bsince (?=(?:a|two|three|four|five|six|seven|eight|nine|ten|many|several|\d+) (?:years?|months?|weeks?|days?|hours?|decades?)\b(?! ago| before| earlier))", "for ",
      "Use “for” with a length of time and “since” with a starting point.")
_rule("MOST_OF_PEOPLE", _G, r"\bmost of (?=(?:people|students|children|countries|teachers|parents|men|women|companies)\b)", "most ", "Write “most people” or “most of the people”.")
_rule("DOUBLE_COMPARATIVE", _G, rf"\bmore ({_alt(data.COMPARATIVES)})\b(?! \w+s\b)", r"\1", "“{target}” is already comparative; drop “more”.")
_rule("DOUBLE_SUPERLATIVE", _G, rf"\bmost ({_alt(data.SUPERLATIVES)})\b", r"\1", "“{target}” is already superlative; drop “most”.")
_rule("DOUBLE_NEGATIVE", _G, r"\b(?:don't|doesn't|didn't|can't|cannot|couldn't|won't|haven't|hasn't|hadn't|isn't|wasn't) (?:\w+ )?(no|nothing|nobody|nowhere|none)\b",
      lambda m, t: {"no": "any", "nothing": "anything", "nobody": "anybody", "nowhere": "anywhere", "none": "any"}[m.group(1).lower()],
      "Two negatives cancel each other out. Use “{target}”.", auto=False, group=1)
_rule("ALTHOUGH_BUT", _G, r"^((?:Although|Though|Even though) [^.!?,;\n]{8,120}), but (?=\w)", lambda m, t: m.group(1) + ", ",
      "“Although” already shows the contrast, so “but” is not needed.", auto=False)

# --- punctuation -------------------------------------------------------------
_P = "punctuation"
_rule("SPACE_BEFORE_PUNCT", _P, r"(?<=[\w)\"”’])[ \t]+(?=[,;:!?](?:\s|$)|\.(?:\s|$))", "", "Remove the space before the punctuation mark.")
_rule("DOUBLE_SPACE", _P, r"(?<=\S)[ \t]{2,}(?=\S)", " ", "Use one space.")
_rule("SPACE_AFTER_COMMA", _P, r"(?<=[a-z]),(?=[A-Za-z])", ", ", "Add a space after the comma.")
_rule("SPACE_AFTER_STOP", _P, r"(?<=[a-z]{3})\.(?=(?:The|This|That|These|It|I|We|They|He|She|In|However|But|And|A|An|There|For|If|When|As|So|My|Our)\b)", ". ", "Add a space after the full stop.")
_rule("REPEATED_PUNCT", _P, r",{2,}|;{2,}|(?<!\.)\.\.(?!\.)", lambda m, t: m.group(0)[0], "Use one punctuation mark.")
_rule("INTRO_COMMA", _P, r"(?:(?<=^)|(?<=[.!?] ))(However|Therefore|Moreover|Furthermore|Nevertheless|Consequently|Additionally|For example|For instance|In addition|In conclusion|As a result|On the other hand|First of all|In my opinion|In fact|Finally|Firstly|Secondly|Thirdly|Lastly) (?=(?:the|this|these|those|it|we|they|he|she|I|you|there|many|some|people|a|an|my|our|their|his|her|most)\b)",
      r"\1, ", "Add a comma after an introductory word or phrase.")
_rule("BUT_COMMA", _P, r"(?<=[a-z]) but (?=(?:I|we|they|he|she|it|you|there) (?:is|are|was|were|have|has|had|do|does|did|can|could|will|would|also|don't|didn't|can't|think|know|feel)\b)",
      ", but ", "A comma usually separates two full clauses joined by “but”.", auto=False, severity="suggestion")
_rule("DECADE_APOSTROPHE", _P, r"\b((?:19|20)\d0)'s\b", r"\1s", "Decades take no apostrophe: “{target}”.", auto=False, severity="suggestion")

# --- style -------------------------------------------------------------------
_REDUNDANT = {
    "absolutely essential": "essential", "advance planning": "planning", "basic fundamentals": "fundamentals",
    "brief summary": "summary", "completely eliminate": "eliminate", "end result": "result", "final outcome": "outcome",
    "future plans": "plans", "past history": "history", "personal opinion": "opinion", "revert back": "revert",
    "return back": "return", "repeat again": "repeat", "very unique": "unique", "free gift": "gift", "each and every": "every",
    "first and foremost": "first", "null and void": "void", "added bonus": "bonus", "true fact": "fact",
}
_rule("REDUNDANT", "style", rf"\b({_alt(_REDUNDANT)})\b", lambda m, t: _REDUNDANT[m.group(1).lower()], "Both words say the same thing. “{target}” is enough.",
      auto=False, severity="suggestion")
_WORDY = {
    key: value for key, value in resources.condensations().items()
    if value and key not in {"has the ability to", "is able to", "was able to", "on account of"}
}
_rule("WORDY", "style", rf"\b({_alt(_WORDY)})\b", lambda m, t: _WORDY[m.group(1).lower()], "“{target}” says the same in fewer words.",
      auto=False, severity="suggestion")

_VOWEL_SOUND = re.compile(r"^(?:[aeiou]|hour|honest|honou?r|heir)", re.IGNORECASE)
_CONSONANT_SOUND = re.compile(r"^(?:uni(?!n|m)|use|usu|usa|uti|ut(?:il|en)|eu|ewe|one\b|once|ubiq|ura|uro)", re.IGNORECASE)
_LETTER_AN = frozenset("AEFHILMNORSX")
_ARTICLE = re.compile(r"\b(an?)[ \t]+([A-Za-z][A-Za-z'’-]*)", re.IGNORECASE)
_REPEAT = re.compile(r"\b([A-Za-z']+)([ \t]+)(\1)\b(?!['’-])", re.IGNORECASE)
_REPEAT_OK = frozenset({"had", "that", "bye", "ha", "no", "so", "blah", "knock", "very", "really", "long", "many"})
_SKIP = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\w+|\b[\w-]+\.(?:com|org|net|edu|gov|gh|uk|io|ai|py|js)\b\S*|`[^`]*`|\[[^\]\n]{0,40}\d[^\]\n]*\]")


def _articles(text: str) -> Iterator[Issue]:
    for match in _ARTICLE.finditer(text):
        article, word = match.group(1), match.group(2)
        if article == "A" and text[match.start() - 1:match.start()] not in ("", " ", "\n", '"', "“"):
            continue
        if len(word) == 1 or (article.isupper() and len(article) > 1 and not text.isupper()):
            continue
        if re.match(r"[A-Z]-", word):
            wants_an = word[0] in _LETTER_AN  # "an F-type asteroid"
        elif word.isupper() and len(word) <= 5:
            # Read letter by letter ("an MP") or as a word ("a NATO"): unclear, so
            # only judge acronyms without vowels.
            if any(char in "AEIOU" for char in word):
                continue
            wants_an = word[0] in _LETTER_AN
        else:
            wants_an = bool(_VOWEL_SOUND.match(word)) and not _CONSONANT_SOUND.match(word)
        expected = "an" if wants_an else "a"
        if article.lower() != expected:
            target = preserve_case(article if article != "A" else "An", expected)
            yield Issue(match.start(1), len(article), "grammar", "A_AN",
                        f"Use “{expected}” before “{word}”, which starts with a {'vowel' if wants_an else 'consonant'} sound.",
                        [target], True, text=article)


def _repeats(text: str) -> Iterator[Issue]:
    for match in _REPEAT.finditer(text):
        word = match.group(1)
        if word.lower() in _REPEAT_OK or (word[0].isupper() and match.group(3)[0].isupper()):
            continue
        yield Issue(match.end(1), match.end(3) - match.end(1), "grammar", "REPEATED_WORD",
                    f"“{word}” is written twice.", [""], True, text=text[match.end(1):match.end(3)])


def _capitals(text: str) -> Iterator[Issue]:
    for match in re.finditer(r"(?<![\w.'’&-])i(?!\.\s?e\b)(?=\s|['’](?:m|ve|ll|d)\b|[,.!?](?:\s|$))(?!\.e)", text):
        if text[match.end():match.end() + 1] == "." and text[match.end() + 1:match.end() + 2].isalpha():
            continue
        yield Issue(match.start(), 1, "capitalization", "PRONOUN_I", "The pronoun “I” is always a capital.", ["I"], True, text="i")
    for span in word_spans(text):
        lower = span.text.lower()
        if span.text == lower and lower in (data.NATIONALITIES | data.PLACES | data.CALENDAR):
            if text[span.start - 1:span.start] in "-/@#." and span.start:
                continue
            yield Issue(span.start, len(lower), "capitalization", "PROPER_NOUN",
                        f"“{span.text.capitalize()}” is a proper noun or adjective, so it takes a capital.",
                        [span.text.capitalize()], True, text=span.text)
    for sentence in sentence_spans(text):
        first = re.match(r"[\"“'(]*([a-z][A-Za-z'’]*)", sentence.text)
        if not first or first.group(1) in {"i", "e", "iPhone", "iOS", "eBay", "iPad"} or re.match(r"[a-z]+[A-Z]", first.group(1)):
            continue
        # After "e.g." or an ellipsis the text may simply continue; and a line
        # that carries on from the one above is not a new sentence.
        before = text[:sentence.start].rstrip(" \t")
        if before.endswith("...") or before.endswith("…") or re.search(r"\b\w\.$", before):
            continue
        if before.endswith("\n") and before.rstrip()[-1:] not in {".", "!", "?", ""}:
            continue
        start = sentence.start + first.start(1)
        word = first.group(1)
        yield Issue(start, len(word), "capitalization", "SENTENCE_START", "Start the sentence with a capital letter.",
                    [word[:1].upper() + word[1:]], True, text=word)


def _spelling(text: str, dialect: str, ignore: frozenset[str]) -> Iterator[Issue]:
    # Without the dictionary only well-known misspellings can be found.
    candidates = None if spelling.available() else data.MISSPELLINGS
    # A capitalised unknown word used more than once is a name, even at the start
    # of a sentence.
    starts = {span.start + len(re.match(r"\W*", span.text).group()) for span in sentence_spans(text)}
    unknown_seen: dict[str, int] = {}
    spans = word_spans(text)
    for span in spans:
        unknown_seen[span.text.lower()] = unknown_seen.get(span.text.lower(), 0) + 1
    for span in spans:
        word, lower = span.text, span.text.lower().replace("’", "'")
        if len(word) < 2 or lower in ignore or text[span.end:span.end + 1] in ("_", "@") or text[span.start - 1:span.start] in ("_", "@", "#", "⟦"):
            continue
        # "Führung" and "Mélodies": the word pattern only sees the plain-letter part.
        left, right = text[max(0, span.start - 1):span.start], text[span.end:span.end + 1]
        if (left.isalpha() or right.isalpha()) and lower not in data.MISSPELLINGS:
            continue
        if re.search(r"\d$", text[max(0, span.start - 1):span.start]) or re.match(r"\d", text[span.end:span.end + 1]):
            continue
        fixed = data.MISSPELLINGS.get(lower)
        if candidates is not None and not fixed:
            continue
        if fixed and word.isupper() and len(word) <= 3:
            continue  # "IM", "IVE"
        if not fixed:
            if any(char.isupper() for char in word[1:]):
                continue  # acronyms and brand names
            if word[0].isupper() and (span.start not in starts or unknown_seen[lower] > 1):
                continue
            if "-" in word or "'" in lower:
                continue  # hyphenated coinages and contractions are left to the writer
            if spelling.is_known(lower):
                if dialect != "any":
                    preferred = spelling.to_dialect(lower, dialect)
                    if preferred != lower:
                        name = "British" if dialect == "en-GB" else "American"
                        yield Issue(span.start, len(word), "spelling", "DIALECT", f"{name} spelling is “{preferred}”.",
                                    [preserve_case(word, preferred)], True, "suggestion", word)
                continue
        options = spelling.suggest(lower)
        if not options:
            continue
        best = options[0]
        runner_up = options[1][1] if len(options) > 1 else -9.0
        # Confident only when one common word is clearly closer than any other.
        # A word the writer uses again and again is probably a term, not a slip.
        confident = best[1] >= 90 or (
            len(lower) >= 5 and best[1] >= 0.9 and best[1] - runner_up >= 0.45 and unknown_seen[lower] <= 3
            and not word[0].isupper()
            # A lone word in quotes or brackets is usually a term being introduced.
            and not (left in tuple('"“(\'') and left and right in tuple('"”)\'') and right)
        )
        if not confident and best[1] < -1.2:
            continue
        targets = [spelling.to_dialect(option, dialect) if dialect != "any" else option for option, _ in options]
        targets = [target if target.startswith("I'") else preserve_case(word, target) for target in dict.fromkeys(targets)]
        yield Issue(span.start, len(word), "spelling", "SPELLING",
                    f"“{word}” looks misspelt." + (f" Did you mean “{targets[0]}”?" if targets else ""),
                    targets, confident, "error" if confident else "suggestion", word)


def _unpaired(text: str) -> Iterator[Issue]:
    for opening, closing in (("(", ")"), ("[", "]"), ("“", "”")):
        stack: list[int] = []
        for index, char in enumerate(text):
            if char == opening:
                stack.append(index)
            elif char == closing:
                if stack:
                    stack.pop()
                elif not re.search(r"(?:^|\s)\(?[A-Za-z0-9]{1,3}$", text[max(0, index - 5):index]):
                    # "a)" and "1)" are list labels.
                    yield Issue(index, 1, _P, "UNPAIRED", f"This “{closing}” has no matching “{opening}”.", [], False, "suggestion", char)
        for index in stack:
            yield Issue(index, 1, _P, "UNPAIRED", f"This “{opening}” is never closed.", [], False, "suggestion", opening)


def _sentences(text: str) -> Iterator[Issue]:
    spans = sentence_spans(text)
    for span in spans:
        count = len(word_spans(span.text))
        if count > 40:
            yield Issue(span.start, len(span.text), "style", "LONG_SENTENCE",
                        f"This sentence has {count} words. Splitting it would make it easier to follow.", [], False, "suggestion", span.text)
        # A last line without a full stop. Short lines are usually headings.
        at_line_end = text[span.end:span.end + 1] in ("", "\n")
        if count >= 7 and at_line_end and span.text[-1].isalnum():
            yield Issue(span.end - 1, 1, _P, "MISSING_STOP", "Add a full stop at the end of the sentence.",
                        [span.text[-1] + "."], True, text=span.text[-1])
    openers = [(re.match(r"\W*(\w+)", span.text), span) for span in spans]
    for (first, _), (second, _), (third, c) in zip(openers, openers[1:], openers[2:], strict=False):
        words = {match.group(1).lower() if match else "" for match in (first, second, third)}
        if len(words) == 1 and not words & {"", "the", "a"}:
            yield Issue(c.start + third.start(1), len(third.group(1)), "style", "REPEATED_OPENER",
                        f"Three sentences in a row start with “{first.group(1)}”. Vary the opening.", [], False, "suggestion", third.group(1))


def _overlaps(issue: Issue, others: list[Issue]) -> bool:
    return any(issue.offset < other.end and other.offset < issue.end for other in others)


_PRIORITY = {"word_choice": 0, "grammar": 1, "spelling": 2, "capitalization": 3, "punctuation": 4, "style": 5}


def find_issues(text: str, dialect: str = "any", ignore: frozenset[str] = frozenset(), style: bool = True) -> list[Issue]:
    """All non-overlapping issues in reading order."""
    if dialect not in DIALECTS:
        raise ValueError(f"dialect must be one of {', '.join(DIALECTS)}")
    # Curly apostrophes keep the same length, so positions still match the source.
    plain = text.replace("’", "'")
    skipped = [match.span() for match in _SKIP.finditer(text)]
    found: list[Issue] = []
    for rule in RULES:
        found.extend(rule.find(plain))
    for source in (_articles, _repeats, _capitals, _unpaired, _sentences):
        found.extend(source(plain))
    found.extend(_spelling(plain, dialect, ignore))
    found = [
        issue for issue in found
        if (style or issue.category != "style")
        and issue.text.lower().strip() not in ignore
        and (issue.length > 60 or not any(start < issue.end and issue.offset < end for start, end in skipped))
    ]
    # A long-sentence note covers everything inside it, so it never competes.
    notes = [issue for issue in found if issue.rule_id == "LONG_SENTENCE"]
    kept: list[Issue] = []
    for issue in sorted((item for item in found if item.rule_id != "LONG_SENTENCE"),
                        key=lambda item: (not item.auto, _PRIORITY[item.category], item.offset, -item.length)):
        if not _overlaps(issue, kept):
            kept.append(issue)
    for issue in kept:
        issue.text = text[issue.offset:issue.end]
        if "’" in text:
            issue.replacements = [item.replace("'", "’") for item in issue.replacements]
    return sorted(kept + notes, key=lambda item: (item.offset, item.length))[:MAX_ISSUES]


def apply_fixes(text: str, issues: list[Issue], auto_only: bool = True) -> str:
    """Apply the first replacement of each issue, right to left."""
    for issue in sorted(issues, key=lambda item: item.offset, reverse=True):
        if issue.replacements and (issue.auto or not auto_only):
            text = text[:issue.offset] + issue.replacements[0] + text[issue.end:]
    return text


def correct(text: str, dialect: str = "any", ignore: frozenset[str] = frozenset(), passes: int = 3) -> tuple[str, int]:
    """Apply the safe fixes until nothing changes. One fix can reveal another."""
    applied = 0
    for _ in range(passes):
        issues = [issue for issue in find_issues(text, dialect, ignore, style=False) if issue.auto and issue.replacements]
        if not issues:
            break
        text = apply_fixes(text, issues)
        applied += len(issues)
    return text, applied


def readability(text: str) -> dict:
    words = [span.text for span in word_spans(text)]
    sentences = sentence_spans(text)
    if not words or not sentences:
        return {"words": 0, "sentences": 0, "reading_ease": None, "grade": None, "level": "—", "average_sentence_words": 0}
    syllables = sum(count_syllables(word) for word in words)
    per_sentence, per_word = len(words) / len(sentences), syllables / len(words)
    ease = max(0.0, min(100.0, 206.835 - 1.015 * per_sentence - 84.6 * per_word))
    grade = max(0.0, 0.39 * per_sentence + 11.8 * per_word - 15.59)
    level = ("very easy" if ease >= 80 else "easy" if ease >= 65 else "standard" if ease >= 50
             else "difficult" if ease >= 30 else "very difficult")
    content = [word.lower() for word in words if word.lower() not in FUNCTION_WORDS]
    return {
        "words": len(words), "sentences": len(sentences), "reading_ease": round(ease, 1), "grade": round(grade, 1),
        "level": level, "average_sentence_words": round(per_sentence, 1),
        "vocabulary_variety": round(100 * len(set(content)) / len(content)) if content else 0,
    }


def proofread(text: str, dialect: str = "any", ignore: list[str] | None = None, style: bool = True) -> dict:
    """Full report for the Grammar Checker."""
    ignored = frozenset(word.lower() for word in ignore or [])
    issues = find_issues(text, dialect, ignored, style)
    corrected, applied = correct(text, dialect, ignored)
    stats = readability(text)
    categories: dict[str, int] = {}
    for issue in issues:
        categories[issue.category] = categories.get(issue.category, 0) + 1
    errors = sum(issue.severity == "error" for issue in issues)
    suggestions = len(issues) - errors
    # Mistakes per 100 words, so a long text is not punished for its length.
    per_hundred = 100 * (errors + 0.25 * suggestions) / max(20, stats["words"])
    return {
        "engine": "offline",
        "dictionary": spelling.available(),
        "dialect": dialect,
        "issue_count": len(issues),
        "error_count": errors,
        "suggestion_count": suggestions,
        "categories": categories,
        "issues": [{"id": index, **asdict(issue)} for index, issue in enumerate(issues)],
        "corrected": corrected,
        "fixes_applied": applied,
        "score": max(0, round(100 * math.exp(-per_hundred / 12))),
        "readability": stats,
    }
