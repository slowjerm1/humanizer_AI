"""Hand-checked paraphrases for everyday English, each tied to its context.

Swapping single words from a synonym list breaks text ("the way people talk"
became "the approach people talk"). Every entry here is a wording that can stand
in the same slot as its replacement, and the pattern or the neighbour checks say
which slot that is ("need to" the verb, not "the need to"). The same table offers
the alternatives a reader can click on, so those fit their sentence too.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass

from ai_engine.proofreading_data import PLURALS
from ai_engine.transforms import (
    _VERB_LEFT,
    Change,
    Transform,
    TransformResult,
    _left_word,
    _record,
    _right_word,
    replace_spans,
    take,
)

_PLURAL_WORDS = frozenset(PLURALS.values()) | {"people", "children", "men", "women"}
_PLURAL = "(?:" + "|".join(sorted(_PLURAL_WORDS, key=len, reverse=True)) + ")"
# Something that opens an object: "reduce the cost", "reduce waste".
_DET = r"(?:the|a|an|this|that|these|those|our|their|your|my|his|her|its|some|any|more|many|new|better|every|each|all)"


@dataclass(frozen=True)
class Paraphrase:
    pattern: re.Pattern[str]
    neutral: tuple[str, ...]
    formal: tuple[str, ...]
    simple: tuple[str, ...]
    verb: bool = False  # a noun/verb word that must be shown to be a verb
    not_after: frozenset[str] = frozenset()
    not_before: frozenset[str] = frozenset()
    only_after: frozenset[str] = frozenset()

    def options(self, register: str) -> tuple[str, ...]:
        if register == "formal":
            return self.formal or self.neutral
        if register in {"simple", "casual"}:
            return self.simple or self.neutral
        return self.neutral or self.simple or self.formal

    def fits(self, text: str, match: re.Match[str]) -> bool:
        left = _left_word(text, match.start())
        if self.only_after and left not in self.only_after:
            return False
        if self.verb and left not in _VERB_LEFT and left not in _PLURAL_WORDS:
            return False
        return left not in self.not_after and _right_word(text, match.end()) not in self.not_before


RULES: list[Paraphrase] = []


def _add(pattern: str, neutral: str = "", formal: str = "", simple: str = "", *, verb: bool = False,
         not_after: str = "", not_before: str = "", only_after: str = "", into: list[Paraphrase] | None = None) -> None:
    def split(value: str) -> tuple[str, ...]:
        return tuple(item.strip() for item in value.split("|") if item.strip())

    (RULES if into is None else into).append(Paraphrase(re.compile(rf"\b(?:{pattern})(?!['’\w-])", re.IGNORECASE), split(neutral), split(formal),
                            split(simple), verb, frozenset(not_after.split()), frozenset(not_before.split()),
                            frozenset(only_after.split())))


def _verbs(source: str, neutral: str = "", formal: str = "", simple: str = "", after: str = "", **limits) -> None:
    """Add a verb in all its forms. Forms are "base s past participle ing"; "_" is a space."""
    def forms(value: str) -> list[list[str]]:
        return [[form.replace("_", " ") for form in item.split()] for item in value.split("|") if item.strip()]

    columns = forms(source)[0]
    targets = [forms(value) for value in (neutral, formal, simple)]
    seen: set[str] = set()
    for index, form in enumerate(columns):
        if form in seen or not form.strip():
            continue  # past and participle are often the same word
        seen.add(form)
        # When the two are spelled the same, the target must be spelled the same too.
        same = [other for other, item in enumerate(columns) if item == form]
        picked = [" | ".join(item[index] for item in group if len({item[other] for other in same}) == 1)
                  for group in targets]
        if any(picked):
            _add(f"{form}{after}", *picked, verb=index == 0, **limits)


# --- verbs -------------------------------------------------------------------
# "that" and determiners after the verb prove it takes an object or a clause.
_verbs("show shows showed shown showing", "", "demonstrate demonstrates demonstrated demonstrated demonstrating | "
       "indicate indicates indicated indicated indicating", after=r"(?= that\b)")
_verbs("think thinks thought thought thinking", "believe believes believed believed believing", after=r"(?= that\b)")
_verbs("believe believes believed believed believing", "think thinks thought thought thinking", after=r"(?= that\b)",
       not_after="widely is was are be")
_verbs("reduce reduces reduced reduced reducing", "cut cuts cut cut cutting", "", "", after=r"(?= (?:the|our|their|its|your|costs|waste|pollution|crime|stress|prices|emissions|delays|errors|common)\b)")
_verbs("improve improves improved improved improving", "strengthen strengthens strengthened strengthened strengthening", after=r"(?= (?:the quality|the relationship|our relationship|cooperation|security|trust|collaboration)\b)")
_verbs("provide provides provided provided providing", "offer offers offered offered offering", "", "give gives gave given giving",
       after=rf"(?= (?:{_DET}|clear|useful|good|important|great|free|basic|support|help|advice|evidence|opportunities|information|access)\b(?!(?: \w+){{0,3}} (?:with|for)\b))")
_verbs("offer offers offered offered offering", "provide provides provided provided providing",
       after=rf"(?= (?:{_DET}|clear|useful|good|great|free|support|help|advice|opportunities|many|numerous)\b)")
_verbs("buy buys bought bought buying", "", "purchase purchases purchased purchased purchasing", after=rf"(?= (?:{_DET}|products|goods|food|things)\b)")
_verbs("choose chooses chose chosen choosing", "", "select selects selected selected selecting", after=rf"(?= {_DET}\b)")
_verbs("obtain obtains obtained obtained obtaining", "get gets got got getting", after=rf"(?= {_DET}\b)")
_verbs("require requires required required requiring", "need needs needed needed needing", after=r"(?= (?:a|an|the|more|careful|some|much|many|time|money|help)\b)", not_after="is are was were be been as that")
_verbs("need needs needed needed needing", "", "require requires required required requiring", after=r"(?= (?:a|an|more|careful|some|much|many|urgent|special|better) (?!than|about|or|and)[a-z]+)", not_after="is are was were be been as much the a")
_verbs("try tries tried tried trying", "", "attempt attempts attempted attempted attempting | seek seeks sought sought seeking", after=r"(?= to [a-z])")
_verbs("attempt attempts attempted attempted attempting", "try tries tried tried trying", after=r"(?= to [a-z])", not_after="a an the this that his her their its first second failed any no")
_verbs("begin begins began begun beginning", "start starts started started starting", after=r"(?= (?:to|with|by)\b)", not_after="the a")
_verbs("start starts started started starting", "", "begin begins began begun beginning", after=r"(?= (?:to [a-z]|with|by)\b)", not_after="the a from an this new head")
_verbs("happen happens happened happened happening", "", "occur occurs occurred occurred occurring", not_before="to", not_after="has whatever what's")
_verbs("occur occurs occurred occurred occurring", "happen happens happened happened happening", not_before="to")
_verbs("rely relies relied relied relying", "depend depends depended depended depending", after=r"(?= (?:heavily |entirely |mainly |largely |too much )?on\b)")
_verbs("depend depends depended depended", "rely relies relied relied", after=r"(?= (?:heavily|entirely|mainly|largely|too much) on\b)")
_verbs("focus focuses focused focused focusing", "concentrate concentrates concentrated concentrated concentrating", after=r"(?= (?:mainly |only |more )?on\b)", not_after="is are was were a the be")
_verbs("concentrate concentrates concentrated concentrated concentrating", "focus focuses focused focused focusing", after=r"(?= on\b)", not_after="is are was were a the be")
_verbs("lead_to leads_to led_to led_to leading_to", "result_in results_in resulted_in resulted_in resulting_in", "", "cause causes caused caused causing",
       after=r"(?= (?:a|an|more|less|better|worse|higher|lower|serious|many|new|further|problems|poor|increased|reduced)\b)")
# "results in" is usually a noun ("better results in our work"), so it needs a subject.
_verbs("result_in _ resulted_in resulted_in resulting_in", "lead_to _ led_to led_to leading_to")
_add(r"results in", "leads to", only_after="it this which that often usually also sometimes always generally")
_verbs("deal_with deals_with dealt_with dealt_with dealing_with", "handle handles handled handled handling",
       "address addresses addressed addressed addressing", after=r"(?= (?:the|this|these|those|such|any|many|problems|issues|challenges|complaints)\b)")
_verbs("find_out finds_out found_out found_out finding_out", "discover discovers discovered discovered discovering", "", "learn learns learned learned learning", after=r"(?= (?:that|how|why|what|where|whether|the)\b)")
_verbs("discover discovers discovered discovered discovering", "find_out finds_out found_out found_out finding_out", after=r"(?= (?:that|how|why|what)\b)")
_verbs("carry_out carries_out carried_out carried_out carrying_out", "", "conduct conducts conducted conducted conducting", "do does did done doing", after=rf"(?= (?:{_DET}|research|surveys|interviews|work|tests|experiments)\b)")
_verbs("set_up sets_up set_up set_up setting_up", "", "establish establishes established established establishing", "start starts started started starting", after=r"(?= (?:a|an|the|new|their|its|our) (?:\w+ )?(?:company|business|organisation|organization|group|committee|school|charity|system|programme|program|fund|network)\b)")
_verbs("look_for looks_for looked_for looked_for looking_for", "search_for searches_for searched_for searched_for searching_for", "seek seeks sought sought seeking")
_verbs("examine examines examined examined examining", "", "", "look_at looks_at looked_at looked_at looking_at", after=rf"(?= (?:{_DET}|how|whether|why|what)\b)")
_verbs("discuss discusses discussed discussed discussing", "", "", "talk_about talks_about talked_about talked_about talking_about", after=rf"(?= (?:{_DET}|how|whether|why|what)\b)")
_verbs("take_part_in takes_part_in took_part_in taken_part_in taking_part_in", "join_in joins_in joined_in joined_in joining_in", "participate_in participates_in participated_in participated_in participating_in")
_verbs("participate_in participates_in participated_in participated_in participating_in", "take_part_in takes_part_in took_part_in taken_part_in taking_part_in")
_verbs("make_sure makes_sure made_sure made_sure making_sure", "", "ensure ensures ensured ensured ensuring", after=rf"(?= (?:that|{_DET}|we|they|you|it|everyone|people)\b)")
_verbs("ensure ensures ensured ensured ensuring", "make_sure makes_sure made_sure made_sure making_sure", after=r"(?= that\b)")
_verbs("take_into_account takes_into_account took_into_account taken_into_account taking_into_account", "consider considers considered considered considering", after=rf"(?= {_DET}\b)")
_verbs("get_rid_of gets_rid_of got_rid_of got_rid_of getting_rid_of", "remove removes removed removed removing", "eliminate eliminates eliminated eliminated eliminating")
_verbs("point_out points_out pointed_out pointed_out pointing_out", "", "note notes noted noted noting", after=r"(?= that\b)")
_verbs("receive receives received received receiving", "", "", "get gets got got getting", after=r"(?= (?:a|an|more|some|any|help|support|money|training) )")
_verbs("increase increases increased increased increasing", "raise raises raised raised raising", "", "", after=r"(?= (?:the (?:price|cost|number|level|risk|amount|rate|chance|standard)|prices|costs|awareness|taxes|wages|salaries|standards)\b)")
_verbs("maintain maintains maintained maintained maintaining", "keep keeps kept kept keeping", after=r"(?= (?:control|order|a balance|good relations|their|its|our)\b)")
_verbs("achieve achieves achieved achieved achieving", "get gets got got getting", "attain attains attained attained attaining", after=r"(?= (?:better|good|the best|strong|excellent|high) (?:results|grades|marks|scores|outcomes)\b)")
_verbs("explain explains explained explained explaining", "", "", "say says said said saying", after=r"(?= (?:that|why|how)\b)")
_verbs("enable enables enabled enabled enabling", "allow allows allowed allowed allowing", after=rf"(?= (?:{_DET} \w+|people|users|students|us|them|everyone|\w+s) to\b)")
_verbs("tackle tackles tackled tackled tackling", "deal_with deals_with dealt_with dealt_with dealing_with", "address addresses addressed addressed addressing")

# --- modal and helper wording ---------------------------------------------------
_add(r"(?<=\bwe )need to|(?<=\bthey )need to|(?<=\byou )need to|(?<=\bI )need to|(?<=\bpeople )need to|(?<=\bstudents )need to|(?<=\bcompanies )need to|(?<=\bgovernments )need to|(?<=\bschools )need to",
     "have to", "must")
_add(r"needs to", "has to", "must", not_after="the their our his her its my your")
_add(r"(?<=\bwe )must|(?<=\bthey )must|(?<=\byou )must|(?<=\bpeople )must|(?<=\bstudents )must", "have to | need to", "", "need to", not_before="have be not never always also")
_add(r"(?:is|are) able to", "can", not_after="not", not_before="be have")
_add(r"(?:was|were) able to", "managed to", "", "could", not_after="not")
_add(r"(?:is|are) likely to", "will probably", not_after="not more less most", not_before="not")
_add(r"want to(?= [a-z])", "would like to", "wish to", verb=True, not_after="to not don't do did didn't would will may might can doesn't")
_add(r"plays? (?:an important|a key|a major|a significant|a crucial|a vital) role(?= in\b)", "matters a great deal", "", "matters a lot", not_after="to can could will would may might should must we they you i and not also")
_add(r"in order to", "to", "so as to", "to")
_add(r"so as to", "to", "in order to", "to")
_add(r"make use of", "use", "", "use")
_add(r"without doubt|without a doubt", "undoubtedly", "", "clearly")

# --- amounts --------------------------------------------------------------------
_add(rf"a lot of(?= {_PLURAL}\b)", "many", "numerous | a large number of", "many", not_after="quite such")
_add(rf"many(?= {_PLURAL}\b)", "a lot of", "numerous", "a lot of", not_after="as how too so not the these those very great of that for in among only")
_add(rf"many(?= (?:different|other|new|young|old|large|small|local|modern|important|useful) {_PLURAL}\b)", "a lot of", "numerous", "a lot of", not_after="as how too so not the these those very great of that for in among only")
_add(r"a number of", "several", "", "some", not_after="such quite")
_add(rf"several(?= (?:\w+ )?{_PLURAL}\b)", "a number of", "", "some", not_after="the these those his her their our its my your all of in at for only just after")
_add(rf"more and more(?= {_PLURAL}\b)", "a growing number of", "an increasing number of")
_add(rf"a growing number of(?= {_PLURAL}\b)", "more and more", "an increasing number of")
_add(rf"(?:the majority of|a majority of)(?= {_PLURAL}\b)", "most", "", "most")
_add(rf"most(?= {_PLURAL}\b)", "the majority of", "", "", not_after="the at a his her their our its my your is are was were be")
_add(r"some of the most important", "several of the most important", "", "some of the main")
_add(r"about(?= \d)", "around | roughly", "approximately", "around", not_after="is are was were talk talks talked learn know write wrote read thing think just hear facts information")
_add(r"approximately(?= \d)", "about | around", "", "about")
_add(r"more than(?= \d)", "over", not_after="no not little")
_add(rf"enough(?= (?:time|money|information|evidence|food|space|support|resources|data|experience|{_PLURAL})\b)", "", "sufficient", not_after="not just only")
_add(r"a (?:wide|broad) range of", "a wide variety of | many kinds of", "a broad range of", "many kinds of")
_add(r"a wide variety of", "a wide range of", "", "many kinds of")
_add(r"kinds of", "types of", "", "sorts of")
_add(r"types of", "kinds of", "forms of", not_after="blood")
_add(r"the whole(?= [a-z]+)", "the entire", not_after="on as of", not_before="of thing point")
_add(r"the entire(?= [a-z]+)", "the whole", not_before="of")

# --- describing words -----------------------------------------------------------
_add(r"very easy(?= (?:for|to)\b)", "simple", "remarkably easy", "really easy", not_after="not a")
_add(r"very difficult(?= (?:for|to)\b)", "extremely difficult", "extremely difficult", "really hard", not_after="not a")
_add(r"very important", "vital", "of great importance", "", not_after="not a an some the most two many", not_before="to for part role that things issues role")
_add(r"very important(?= (?:to|for)\b)", "vital | essential", "essential", "", not_after="not a an some the")
_add(r"very (?:big|large)", "huge", "substantial", "huge", not_after="not a the")
_add(r"very small", "tiny", "minimal", "tiny", not_after="not a the")
_add(r"difficult(?= to\b)", "hard", "", "hard", not_after="very")
_add(r"hard(?= to (?:understand|find|see|explain|believe|know|learn|reach|measure|predict|imagine|use|say|tell|solve|get|make)\b)", "difficult", "difficult", "tough", not_after="work works worked working tried try trying very")
_add(r"easy(?= to (?:understand|find|see|explain|learn|use|follow|make|read|get|forget)\b)", "simple", "", "", not_after="very not so too")
_add(r"big(?= (?:problem|problems|challenge|challenges|issue|issues|role|impact|effect|change|changes|difference|part)\b)", "major", "significant", "huge", not_after="a very too so how")
_add(r"a big(?= (?:problem|challenge|issue|role|impact|effect|change|part)\b)", "a major", "a significant", "a huge")
_add(r"the biggest", "the largest", not_before="and mistake loser fan regret names name")
_add(r"main(?= (?:goal|aim|reason|reasons|purpose|cause|causes|problem|problems|focus|idea|benefit|advantage|concern|objective|source|sources|factor|factors|argument|theme)\b)", "primary", "primary | principal", "", not_after="two three four")
_add(r"primary(?= (?:goal|aim|reason|reasons|purpose|cause|causes|focus|concern|objective)\b)", "main", "principal", "main")
_add(r"common(?= (?:problems?|mistakes?|errors?|complaints?|issues?)\b)", "frequent", "", "", not_after="most more less a in")
_add(r"daily(?= (?:life|lives|work|routine|routines|tasks|activities)\b)", "everyday | day-to-day", "", "everyday")
_add(r"everyday(?= (?:life|lives|tasks|activities)\b)", "daily")
_add(r"current(?= (?:workflow|system|situation|approach|process|method|methods|policy|policies|practice|practices|model|rules|plan|plans|state)\b)", "existing", "", "present", not_after="a")
_add(r"better(?= (?:results|outcomes|grades|scores)\b)", "stronger", "improved", "", not_after="get much even far even for")
_add(r"clear(?= (?:benefits?|advantages?|improvements?|differences?)\b)", "obvious", "evident", "obvious", not_after="a the")

# --- nouns --------------------------------------------------------------------
_add(r"(?<=\bmain )goal|(?<=\bour )goal|(?<=\btheir )goal|(?<=\bultimate )goal|(?<=\boverall )goal|(?<=\bcommon )goal", "aim", "objective", "aim")
_add(r"(?<=\bmain )aim|(?<=\bour )aim|(?<=\boverall )aim|(?<=\bprimary )aim", "goal", "objective", "goal")
_add(r"(?<=\bclear )benefits|(?<=\bmany )benefits|(?<=\bthe )benefits(?= of\b)|(?<=\bseveral )benefits|(?<=\bmain )benefits|(?<=\bnumerous )benefits|(?<=\bimportant )benefits", "advantages", "", "", not_before="from")
_add(r"(?<=\bmany )advantages|(?<=\bthe )advantages(?= of\b)|(?<=\bseveral )advantages|(?<=\bmain )advantages|(?<=\bnumerous )advantages", "benefits", "", "benefits", not_before="over")
_add(r"impact(?= on (?:the|our|their|society|people|students|children|education|health)\b)", "effect", "influence", "effect", not_after="to will can could would may might not that which who also directly")
_add(r"everyone", "everybody", not_before="else's of")
_add(r"everybody", "everyone")
_add(r"someone", "somebody", not_before="else's")
_add(r"each other", "one another", not_before="day")
_add(r"one another", "each other")
_add(r"the way(?= (?:people|we|they|you|students|children|companies|individuals|businesses|governments|users) (?!to\b)[a-z]+)", "how", "the manner in which", "how", not_after="by all on along in out of into")
_add(r"the reason why", "the reason", "", "why", not_after="is was")

# --- how often, how much ---------------------------------------------------------
_add(r"often", "frequently", "frequently", "", not_after="more most less how quite very all too so")
_add(r"frequently", "often", "", "often", not_after="more most less how very asked")
_add(r"usually", "generally | normally", "typically", "mostly", not_after="than")
_add(r"typically", "usually", "generally", "usually")
_add(r"nearly", "almost", not_after="not very")
_add(r"almost", "nearly", "", "nearly", not_before="certainly any no nothing never entirely exclusively as like")
_add(r"mostly", "mainly | largely", "primarily", "mainly")
_add(r"mainly", "mostly | largely", "primarily", "mostly")
_add(r"especially", "particularly", "particularly", "")
_add(r"particularly", "especially", not_after="not is are was were")
_add(r"quickly", "rapidly", "rapidly", "", not_after="as more too very how so")
_add(r"rapidly", "quickly", "", "quickly", not_after="more")
_add(r"completely", "entirely | fully", "entirely", "totally", not_after="not")
_add(r"carefully(?= (?:to|in order to|and|when|if|so)\b)", "with care", not_after="more very too so")
_add(r"perhaps", "maybe", "possibly", "maybe")
_add(r"(?<=\bis )currently|(?<=\bare )currently", "now", "at present", "now")
_add(r"at the moment(?=[.,;])", "right now", "at present", "now")
_add(r"every day(?=[.,;])", "daily", "", "each day")
_add(r"faster(?= (?:and|or)\b|[.,;])", "more quickly", "more rapidly", "", not_after="am is are was were be been being become became get got feel felt a much even far the")

# --- linking phrases -------------------------------------------------------------
_add(r"for example", "for instance", "", "")
_add(r"for instance", "for example")
_add(r"such as", "including", "", "like", not_after="is are was were be")
_add(r"because of", "due to", "owing to", "", not_after="just only simply partly it's is was")
_add(r"due to(?= (?:the|a|an|this|its|their|high|poor|bad|heavy|lack)\b)", "because of", "owing to", "because of", not_after="is are was were be been")
_add(r"as a result of", "because of", "owing to", "because of", not_after="is was be")
_add(r"in recent years", "over the past few years | in the last few years", "", "lately")
_add(r"nowadays", "today | these days", "at present", "these days", not_after="in of")
_add(r"these days", "nowadays", "at present", "now", not_after="in of on during for all")
_add(r"all over the world|around the world", "across the globe | worldwide", "worldwide", "all over the world")
_add(r"in many ways", "in many respects", "in many respects", "")
_add(r"together with", "along with")
_add(r"along with", "together with", "", "with")
_add(r"instead of", "rather than", "rather than", "")
_add(r"whether or not", "whether", "", "if")
_add(r"in my opinion", "in my view", "", "I think")
_add(r"it is clear that", "clearly,", "it is evident that", "clearly,")
_add(r"there is no doubt that", "without doubt,", "it is beyond doubt that", "clearly,")
_add(r"take care of", "look after", "", "look after")
_add(r"as soon as possible", "without delay", "at the earliest opportunity", "quickly")

# --- sentence openers: only with their comma ------------------------------------------
_OPENERS: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
    ("however,", ("that said,",), ("nevertheless,",), ("but",)),
    ("nevertheless,", ("even so,", "however,"), ("nonetheless,",), ("still,",)),
    ("therefore,", ("for this reason,", "as a result,"), ("consequently,", "for this reason,"), ("so",)),
    ("as a result,", ("because of this,", "therefore,"), ("consequently,",), ("so",)),
    ("consequently,", ("as a result,", "for this reason,"), ("therefore,",), ("so",)),
    ("in addition,", ("on top of this,", "besides this,"), ("furthermore,", "moreover,"), ("also,",)),
    ("moreover,", ("in addition,", "what is more,"), ("furthermore,",), ("also,",)),
    ("furthermore,", ("in addition,", "what is more,"), ("moreover,",), ("also,",)),
    ("additionally,", ("in addition,", "besides this,"), ("furthermore,",), ("also,",)),
    ("on the other hand,", ("by contrast,", "then again,"), ("conversely,", "in contrast,"), ("but",)),
    ("firstly,", ("to begin with,", "first,"), ("first,",), ("first,",)),
    ("first of all,", ("to begin with,", "first,"), ("first,",), ("first,",)),
    ("secondly,", ("second,", "next,"), ("second,",), ("next,",)),
    ("finally,", ("lastly,",), ("lastly,",), ("last,",)),
    ("in conclusion,", ("to conclude,", "overall,"), ("to conclude,", "in summary,"), ("to sum up,",)),
    ("in general,", ("on the whole,", "generally,"), ("generally,",), ("mostly,",)),
    ("sometimes,", ("at times,", "occasionally,"), ("occasionally,",), ("at times,",)),
    ("in the past,", ("previously,", "in earlier times,"), ("previously,", "historically,"), ("before,",)),
]
_SENTENCE_START = re.compile(r"(?:^|(?<=[.!?]\s)|(?<=[.!?]\s\s)|(?<=\n))")


def _allow_to(match: re.Match[str]) -> tuple[str, ...]:
    verb, who = match.group(1).lower(), match.group(2)
    return (f"{'let' if verb == 'allow' else 'lets'} {who}",)


_SPECIAL: list[tuple[re.Pattern[str], Callable[[re.Match[str]], tuple[str, ...]], frozenset[str]]] = [
    # "allow everyone to understand" -> "let everyone understand"
    (re.compile(r"\b(allows?) ((?:(?:the|our|their|its|your) )?(?:everyone|people|users|students|us|them|you|teams?|teachers|children|companies|businesses|researchers|readers)) to(?= [a-z]+)", re.IGNORECASE),
     _allow_to, frozenset({"formal"})),
]


@dataclass(frozen=True)
class Offer:
    """A place in the text and the wordings that fit it."""

    start: int
    end: int
    options: tuple[str, ...]
    everything: tuple[str, ...]


def _cased(source: str, target: str) -> str:
    if source[:1].isupper() and target[:1].islower() and source.lower() != "i":
        return target[:1].upper() + target[1:]
    return target


def find_offers(text: str, register: str = "neutral") -> list[Offer]:
    """Non-overlapping paraphrases that fit ``text``, longest wording first."""
    found: list[Offer] = []

    def offer(start: int, end: int, options, everything) -> None:
        source = text[start:end]
        keep = tuple(dict.fromkeys(_cased(source, item) for item in options if item.lower() != source.lower()))
        every = tuple(dict.fromkeys(_cased(source, item) for item in everything if item.lower() != source.lower()))
        if every:
            found.append(Offer(start, end, keep, every))

    for rule in RULES:
        for match in rule.pattern.finditer(text):
            if rule.fits(text, match):
                offer(match.start(), match.end(), rule.options(register), rule.neutral + rule.formal + rule.simple)
    lowered = text.lower()
    for position in _SENTENCE_START.finditer(text):
        for source, neutral, formal, simple in _OPENERS:
            if lowered.startswith(source + " ", position.start()):
                options = formal if register == "formal" else simple if register in {"simple", "casual"} else neutral
                offer(position.start(), position.start() + len(source), options, neutral + formal + simple)
    for pattern, build, skipped in _SPECIAL:
        for match in pattern.finditer(text):
            if _left_word(text, match.start()) not in {"not", "is", "are"}:
                options = build(match)
                offer(match.start(), match.end(), () if register in skipped else options, options)
    kept: list[Offer] = []
    for item in sorted(found, key=lambda entry: (-(entry.end - entry.start), entry.start)):
        if not any(item.start < other.end and other.start < item.end for other in kept):
            kept.append(item)
    return sorted(kept, key=lambda entry: entry.start)


class ContextParaphrase(Transform):
    """Reword everyday phrases, spreading the choices so none repeats back to back."""

    name = "paraphrase"

    def __init__(self, rate: float, register: str) -> None:
        super().__init__(rate)
        self.register = register

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        offers = [item for item in find_offers(text, self.register) if item.options]
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        used: set[str] = set()
        present = text.lower()
        for index in take(len(offers), self.rate, rng):
            item = offers[index]
            # Prefer a wording the text does not already lean on.
            fresh = [option for option in item.options if option.lower() not in used and option.lower() not in present]
            choice = rng.choice(fresh or list(item.options))
            used.add(choice.lower())
            replacements.append((item.start, item.end, choice))
            _record(changes, self.name, text[item.start:item.end], choice)
        return TransformResult(replace_spans(text, replacements), changes)
