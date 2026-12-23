"""Hand-checked plain wording for the phrases AI models lean on.

Used by :mod:`ai_engine.refiner`, which measures every option before using it.
The rules follow :mod:`ai_engine.paraphrasing`: each is tied to a slot in the
sentence where the replacement fits, and none adds or removes a claim. ``simple``
wordings are informal and are left out of formal and academic text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial

from ai_engine.paraphrasing import Paraphrase
from ai_engine.paraphrasing import _add as _add_rule
from ai_engine.paraphrasing import _verbs as _add_verbs

PLAIN: list[Paraphrase] = []
_add = partial(_add_rule, into=PLAIN)
_verbs = partial(_add_verbs, into=PLAIN)

_MODALS = "to will can could would may might must should"
_DET = r"(?:the|a|an|this|that|these|those|our|their|your|my|his|her|its|some|any|more|many|new|each|all)"

# --- verbs -----------------------------------------------------------------------
_add(r"serves as(?= an?\b)", "is", not_after="also still")
_add(r"served as(?= an?\b)", "acted as")
_add(r"serve as(?= an?\b)", "act as")
_add(r"remains(?= (?:an? |the (?:main|most)|unclear|uncertain|unknown|important|difficult|possible|high|low|strong|open|one of)\b)", "is still", not_after="the his her their its human")
_add(r"represents(?= an?\b)", "is")
_add(r"has the potential to", "could", "may")
_add(r"have the potential to", "could", "may", not_after=_MODALS)
_add(r"(?:is|are) likely to", "will probably", "may well", "will probably")
_add(r"(?:is|are) able to", "can", "can", "can")
_add(r"(?:was|were) able to", "managed to", "could", "managed to")
_add(r"aims to", "is meant to | tries to", "sets out to", "tries to")
_add(r"seeks to", "tries to", "sets out to", "tries to")
_add(r"aimed to", "tried to | set out to", "set out to", "tried to")
_add(r"sought to", "tried to", "", "tried to")
_add(r"serves to", "helps to", "", "helps to")
_verbs("strive strives strove striven striving", "try tries tried tried trying", after=r"(?= to\b)")
_verbs("ensure ensures ensured ensured ensuring", "make_sure makes_sure made_sure made_sure making_sure", after=r"(?= that\b)")
_verbs("harness harnesses harnessed harnessed harnessing", "use uses used used using", after=rf"(?= {_DET}\b)")
_verbs("garner garners garnered garnered garnering", "win wins won won winning | attract attracts attracted attracted attracting")
_verbs("bolster bolsters bolstered bolstered bolstering", "strengthen strengthens strengthened strengthened strengthening")
_verbs("showcase showcases showcased showcased showcasing", "show shows showed shown showing", after=rf"(?= {_DET}\b)")
_verbs("embark embarks embarked embarked embarking", "set_out sets_out set_out set_out setting_out | start starts started started starting", after=r"(?= on\b)")
_verbs("grapple grapples grappled grappled grappling", "struggle struggles struggled struggled struggling", after=r"(?= with\b)")
_verbs("empower empowers empowered empowered empowering", "help helps helped helped helping", after=r"(?= [a-z]+(?: [a-z]+)? to\b)")
_verbs("enable enables enabled enabled enabling", "allow allows allowed allowed allowing", after=r"(?= [a-z]+(?: [a-z]+)? to\b)")
_verbs("explore explores explored explored exploring", "look_at looks_at looked_at looked_at looking_at", "examine examines examined examined examining", after=r"(?= (?:the|how|whether|ways|what|why)\b)")
_verbs("investigate investigates investigated investigated investigating", "look_at looks_at looked_at looked_at looking_at", "study studies studied studied studying", after=r"(?= (?:the|how|whether|what|why)\b)")
_verbs("address addresses addressed addressed addressing", "deal_with deals_with dealt_with dealt_with dealing_with | tackle tackles tackled tackled tackling", after=r"(?= (?:the|this|these|such|our|their)\b)", not_after="email web home postal ip a an her his")
_verbs("acknowledge acknowledges acknowledged acknowledged acknowledging", "accept accepts accepted accepted accepting", after=r"(?= that\b)")
_verbs("reveal reveals revealed revealed revealing", "show shows showed shown showing", after=r"(?= (?:that|how)\b)")
_verbs("indicate indicates indicated indicated indicating", "show shows showed shown showing", after=r"(?= that\b)")
_verbs("highlight highlights highlighted highlighted highlighting", "point_out points_out pointed_out pointed_out pointing_out", "show shows showed shown showing", after=r"(?= (?:that|how)\b)")
_verbs("highlight highlights highlighted highlighted highlighting", "show shows showed shown showing", after=r"(?= (?:the|a|an|its|their)\b)")
_verbs("emphasize emphasizes emphasized emphasized emphasizing", "stress stresses stressed stressed stressing")
_verbs("emphasise emphasises emphasised emphasised emphasising", "stress stresses stressed stressed stressing")
_verbs("achieve achieves achieved achieved achieving", "reach reaches reached reached reaching", after=r"(?= (?:the|this|these|that|our|their) (?:goals?|targets?|aims?|objectives?|level)\b)")
_verbs("experience experiences experienced experienced experiencing", "have has had had having", after=r"(?= (?:a|an|some|many|more) (?!of\b))", not_after="our the my his her their this work a")
_verbs("adopt adopts adopted adopted adopting", "take_up takes_up took_up taken_up taking_up", after=r"(?= (?:the|this|these|new|such) )", not_after="formally legally")
_verbs("incorporate incorporates incorporated incorporated incorporating", "include includes included included including", after=rf"(?= {_DET}\b)")
_verbs("possess possesses possessed possessed possessing", "have has had had having", after=rf"(?= {_DET}\b)")
_verbs("contribute contributes contributed contributed contributing", "add adds added added adding", after=r"(?= to (?:the|this|these|our|their)\b)")
_verbs("examine examines examined examined examining", "look_at looks_at looked_at looked_at looking_at", "", after=r"(?= (?:the|how|whether|these|this)\b)")
_verbs("discover discovers discovered discovered discovering", "find finds found found finding", after=r"(?= (?:that|a|an|the)\b)")
_verbs("receive receives received received receiving", "get gets got got getting", after=rf"(?= {_DET}\b)")
_verbs("gain gains gained gained gaining", "get gets got got getting", after=r"(?= (?:a|an|the|more|some|access)\b)", not_after="a the weight")
_verbs("maintain maintains maintained maintained maintaining", "keep keeps kept kept keeping", "keep keeps kept kept keeping", after=r"(?= (?:a|an|the|their|our|its|good|high)\b)")
_verbs("create creates created created creating", "make makes made made making", after=r"(?= (?:a|an) (?:more|better|safe|safer|sense|space|new)\b)")
_verbs("stem stems stemmed stemmed stemming", "come comes came come coming", after=r"(?= from\b)", not_after="the a brain")
_add(r"plays an? (?:significant|important|major|vital|crucial|key|critical|pivotal|central) (?:role|part) in", "matters a great deal in | does much to shape", "is central to", "matters a lot in")
_add(r"play an? (?:significant|important|major|vital|crucial|key|critical|pivotal|central) (?:role|part) in", "matter a great deal in", "are central to", "matter a lot in", only_after=" ".join(["can", "could", "may", "will", "they", "that", "which", "also"]))
_add(r"offers valuable insights into|provides valuable insights into|offers insights into|provides insights into", "helps to explain", "helps to explain")
_add(r"offer valuable insights into|provide valuable insights into|offer insights into|provide insights into", "help to explain", "help to explain")
_add(r"offering valuable insights into|providing valuable insights into|offering insights into|providing insights into", "helping to explain", "helping to explain")
_add(r"filled with", "full of", not_after="be been then being and")
_add(r"are often", "tend to be", "tend to be")
_add(r"is often", "tends to be", "tends to be", not_before="that said")
_add(r"it is (?:essential|crucial|vital|imperative|necessary) (?:to|that we)", "we need to", "it is important to", "we have to")

# --- describing words ----------------------------------------------------------------
_MEASURE = r"(?:increase|decrease|reduction|rise|fall|impact|effect|influence|changes?|challenges?|improvements?|part|problems?|concerns?|threats?|advances?|progress|contributions?|shift|growth|step|loss|damage|amounts?|portion|benefits?|risks?|barriers?|factor|role|implications|consequences)"
_add(rf"significant(?= {_MEASURE}\b)", "major | large", "considerable | marked", "big", not_after="statistically most more")
_add(r"significantly(?= (?:improve|reduce|affect|increase|change|influence|enhance|contribute|alter|impact|boost|cut|limit|raise|lower)(?:s|d|ed|ing)?\b)", "greatly", "greatly | considerably", "really", not_after="statistically not more most")
_add(r"significantly(?= (?:more|less|higher|lower|better|larger|smaller|greater|faster|worse)\b)", "much", "considerably", "a lot", not_after="statistically not")
_add(r"crucial(?= (?:role|part|step|factor|aspect|component|element|point|question|issue|difference|time)s?\b)", "key", "important", "big")
_add(r"(?:vital|pivotal|critical)(?= (?:role|part|step|factor|aspect|component|element|issue|moment)s?\b)", "key", "important", "big")
_add(r"potential(?= (?:risks?|benefits?|problems?|solutions?|threats?|dangers?|harms?|causes?|effects?|consequences?|uses?|applications?|impacts?|drawbacks?|issues?|side)\b)", "possible | likely", "possible")
_add(r"potentially(?= [a-z]+)", "possibly | perhaps", "possibly", "maybe")
_add(r"various", "different | several", "several", "all sorts of", not_after="the these of")
_add(r"valuable(?= (?:insights?|information|lessons?|resources?|tools?|skills?|experience|contributions?|data)\b)", "useful", "useful", "useful")
_add(r"comprehensive(?= [a-z]+)", "full | thorough", "thorough", "full")
_add(r"innovative(?= [a-z]+)", "new", "new", "new", not_after="more most")
_add(r"novel(?= (?:approach|method|framework|technique|model|algorithm|architecture|way|solution|application|class|strategy|system)(?:es|s)?\b)", "new", "new", "new")
_add(r"robust(?= [a-z]+)", "strong | solid", "sound", "strong", not_after="more most less")
_add(r"vibrant", "lively", "lively", "lively")
_add(r"diverse(?= [a-z]+s\b)", "different | varied", "varied", "mixed", not_after="more most ethnically culturally")
_add(r"ongoing(?= (?!and\b|or\b|but\b|in\b|at\b|for\b)[a-z]+)", "continuing | current", "continuing", "")
_add(r"complex(?= (?:problems?|issues?|questions?|tasks?|process(?:es)?|systems?|situations?|relationships?)\b)", "complicated | difficult", "", "tricky", not_after="more most")
_add(r"essential(?= (?:part|role|step|tool|skill|element|component|aspect)s?\b)", "necessary | important", "necessary", "important")
_add(r"substantial(?= [a-z]+)", "large | considerable", "considerable", "big", not_after="more most")
_add(r"numerous", "many | several", "many | several", "lots of", not_after="the more")
_add(r"(?<=\bis )challenging|(?<=\bbe )challenging|(?<=\bwas )challenging|(?<=\bare )challenging", "hard | difficult", "difficult", "hard", not_before="the a an our their his")
_add(r"notable(?= [a-z]+)", "clear | marked", "marked", "clear", not_after="most more")
_add(r"profound(?= (?:impact|effect|influence|change|changes|implications|consequences)\b)", "deep | far-reaching", "far-reaching", "huge", not_after="most more")
_add(r"seamless(?= [a-z]+)", "smooth", "smooth", "smooth")
_add(r"seamlessly", "smoothly", "smoothly", "smoothly")
_add(r"effectively(?=[.,;]| (?:and|in|to|by|with)\b)", "well", "", "well", not_after="more most less and")
_add(r"overall(?= (?:quality|performance|experience|health|effect|impact|result|picture)\b)", "general", "general", "general")

# --- things ----------------------------------------------------------------------------
_add(r"challenges", "problems | difficulties", "difficulties", "problems", not_after="new enjoy love welcome it he she which that who also this")
_add(r"challenge", "problem | difficulty", "difficulty", "problem", only_after="a the this main major biggest key significant big serious real another first second one common")
_add(r"concerns(?= (?:about|over|regarding|that)\b)", "worries", "", "worries", not_after="it this which that also")
_add(r"individuals", "people", "people", "people")
_add(r"an individual(?='s\b| (?:who|can|may|is|has|with|to|must|should|will)\b)", "a person", "a person", "a person")
_add(r"the proposed (?:approach|method|technique)", "our method | this method", "this method", "our method")
_add(r"approach(?= (?:is|was|to|for|that|which|has|can|allows|uses|combines)\b)", "method", "method", "way", only_after="a an the this our new proposed novel their its effective better different simple")
_add(r"opportunity(?= to\b)", "chance", "chance", "chance")
_add(r"opportunities(?= to\b)", "chances", "chances", "chances")
_add(r"advancements", "advances", "advances", "advances")
_add(r"methodology", "method", "method", "method")
_add(r"implications(?= for\b)", "consequences", "consequences", "effects")
_add(r"a wide (?:range|array|variety) of|a broad (?:range|array) of|a diverse (?:range|array) of", "many different | many", "many", "lots of")
_add(r"an array of|a range of", "several | many", "several", "lots of")
_add(r"a variety of", "many different | several", "several", "all sorts of")
_add(r"a sense of", "a feeling of", "", "a feeling of", not_after="make makes made")
_add(r"the importance of", "the value of", "the value of", "")
_add(r"understanding of", "grasp of", "", "", only_after="better deeper clear good poor full")

# --- small words -----------------------------------------------------------------------
_add(r"within(?= (?:the|this|our|their|its|his|her|these|a) (?!next|first|last|past|hours?|weeks?|days?|months?|years?|minutes?|few|matter|decade|range|limits?|reach|space))", "in | inside", "in", "in")
_add(r"across(?= (?:various|different|many|several|multiple|all)\b)", "in", "in", "in")
_add(r"throughout(?= (?:the|his|her|their|our|my|its) (?:book|story|essay|film|novel|process|project|text|paper|world|country|year)\b)", "all through | across", "during | across", "all through")
_add(r"upon(?= (?:the|a|an|this|his|her|their|our|its|these)\b)", "on", "on", "on", not_after="once")
_add(r"based upon", "based on", "based on", "based on")
_add(r"amidst|amid", "during | in the middle of", "during", "in the middle of")
_add(r"while also", "and also", "", "and also", not_after="", not_before="")
_add(r"as well as", "and", "and", "and", not_after="just also")
_add(r"in terms of", "for | on", "", "for")
_add(r"with respect to|regarding|concerning", "about | on", "on", "about", not_after="as is was very more")
_add(r"in the context of", "in", "in", "in")
_add(r"therefore", "so", "", "so", only_after="and is are must should can will")
_add(r"solely", "only", "only", "only")
_add(r"merely", "only | just", "only", "just")
_add(r"primarily", "mainly | mostly", "mainly", "mostly")
_add(r"notably(?=,)", "in particular", "in particular", "")

# --- stock verbs and phrases of essays and reports ----------------------------------------
_verbs("engage engages engaged engaged engaging", "take_part takes_part took_part taken_part taking_part", after=r"(?= in\b)")
_verbs("implement implements implemented implemented implementing", "introduce introduces introduced introduced introducing | carry_out carries_out carried_out carried_out carrying_out", "introduce introduces introduced introduced introducing", after=rf"(?= (?:{_DET}|policies|measures|changes|strategies|programmes|programs|laws|rules|stricter|stronger|effective)\b)")
_verbs("prioritize prioritizes prioritized prioritized prioritizing", "focus_on focuses_on focused_on focused_on focusing_on", "focus_on focuses_on focused_on focused_on focusing_on", not_after="be is are was were been being")
_verbs("prioritise prioritises prioritised prioritised prioritising", "focus_on focuses_on focused_on focused_on focusing_on", "focus_on focuses_on focused_on focused_on focusing_on", not_after="be is are was were been being")
_verbs("embrace embraces embraced embraced embracing", "take_up takes_up took_up taken_up taking_up | welcome welcomes welcomed welcomed welcoming", "adopt adopts adopted adopted adopting")
_verbs("transform transforms transformed transformed transforming", "change changes changed changed changing", "change changes changed changed changing", not_before="into from")
_verbs("promote promotes promoted promoted promoting", "encourage encourages encouraged encouraged encouraging | support supports supported supported supporting", "support supports supported supported supporting", not_after="be been was were is are got", not_before="to from")
_verbs("navigate navigates navigated navigated navigating", "deal_with deals_with dealt_with dealt_with dealing_with | work_through works_through worked_through worked_through working_through", after=r"(?= (?:the|this|these|their|our|such|complex|difficult) (?:complex|challenges|problems|issues|difficult|world|process|system|life|lives|changes)\w*)")
_verbs("argue argues argued argued arguing", "say says said said saying | claim claims claimed claimed claiming", "claim claims claimed claimed claiming | maintain maintains maintained maintained maintaining", after=r"(?= that\b)", not_after="i we essay paper article be been is")
_verbs("emphasize emphasizes emphasized emphasized emphasizing", "point_to points_to pointed_to pointed_to pointing_to", after=r"(?= (?:the need|the importance)\b)")
_verbs("demonstrate demonstrates demonstrated demonstrated demonstrating", "show shows showed shown showing", after=rf"(?= (?:that|how|{_DET})\b)")
_verbs("illustrate illustrates illustrated illustrated illustrating", "show shows showed shown showing", after=r"(?= (?:that|how|the|this)\b)")
_verbs("establish establishes established established establishing", "set_up sets_up set_up set_up setting_up", after=r"(?= (?:a|an|new) )")
_verbs("eliminate eliminates eliminated eliminated eliminating", "remove removes removed removed removing | get_rid_of gets_rid_of got_rid_of got_rid_of getting_rid_of", "remove removes removed removed removing", after=rf"(?= (?:{_DET}|poverty|waste|barriers|bias|discrimination)\b)")
_verbs("strengthen strengthens strengthened strengthened strengthening", "build builds built built building", "", after=r"(?= (?:trust|relationships|friendships|resilience|confidence)\b)")
_verbs("reduce reduces reduced reduced reducing", "lower lowers lowered lowered lowering | cut cuts cut cut cutting", "lower lowers lowered lowered lowering", after=r"(?= (?:the|their|our|its|carbon|greenhouse|costs|stress|energy|emissions|risks?|waste|traffic)\b)")
_verbs("undergo undergoes underwent undergone undergoing", "go_through goes_through went_through gone_through going_through", after=r"(?= (?:a|an|the|major|significant|rapid) )")
_verbs("encounter encounters encountered encountered encountering", "meet meets met met meeting | come_across comes_across came_across come_across coming_across", "meet meets met met meeting", after=rf"(?= (?:{_DET}|problems|difficulties|challenges)\b)", not_after="an the this that first chance brief")
_verbs("convey conveys conveyed conveyed conveying", "express expresses expressed expressed expressing | get_across gets_across got_across got_across getting_across", "express expresses expressed expressed expressing")
_verbs("envision envisions envisioned envisioned envisioning", "imagine imagines imagined imagined imagining | picture pictures pictured pictured picturing", "imagine imagines imagined imagined imagining")
_verbs("equip equips equipped equipped equipping", "prepare prepares prepared prepared preparing | give gives gave given giving", after=r"(?= (?:students|people|them|us|children|individuals|learners) with\b)")
_verbs("alleviate alleviates alleviated alleviated alleviating", "ease eases eased eased easing | reduce reduces reduced reduced reducing", "reduce reduces reduced reduced reducing")
_verbs("cultivate cultivates cultivated cultivated cultivating", "develop develops developed developed developing | build builds built built building", "develop develops developed developed developing", after=rf"(?= (?:{_DET}|empathy|trust|resilience|creativity|relationships|good|strong)\b)")
_verbs("nurture nurtures nurtured nurtured nurturing", "support supports supported supported supporting | care_for cares_for cared_for cared_for caring_for", "support supports supported supported supporting", after=rf"(?= {_DET}\b)")
_verbs("shape shapes shaped shaped shaping", "influence influences influenced influenced influencing", "influence influences influenced influenced influencing", after=r"(?= (?:the|our|their|public|how|his|her|my|modern)\b)", not_after="the a in of good bad any")
_verbs("tackle tackles tackled tackled tackling", "deal_with deals_with dealt_with dealt_with dealing_with", after=rf"(?= (?:{_DET}|climate|poverty|crime|inequality|problems)\b)")
_verbs("safeguard safeguards safeguarded safeguarded safeguarding", "protect protects protected protected protecting", "protect protects protected protected protecting", after=rf"(?= (?:{_DET}|public|human|personal|data)\b)")
_verbs("reside resides resided resided residing", "live lives lived lived living", after=r"(?= (?:in|with|near)\b)")
_verbs("strive strives strove striven striving", "work works worked worked working", after=r"(?= (?:for|towards?)\b)")
_verbs("mitigate mitigates mitigated mitigated mitigating", "limit limits limited limited limiting | reduce reduces reduced reduced reducing", "limit limits limited limited limiting")
_verbs("optimize optimizes optimized optimized optimizing", "improve improves improved improved improving", "improve improves improved improved improving", after=rf"(?= {_DET}\b)")
_verbs("streamline streamlines streamlined streamlined streamlining", "simplify simplifies simplified simplified simplifying", "simplify simplifies simplified simplified simplifying")
_verbs("realize realizes realized realized realizing", "see sees saw seen seeing | understand understands understood understood understanding", after=r"(?= (?:that|how|what|why)\b)", not_after="suddenly")
_verbs("realise realises realised realised realising", "see sees saw seen seeing | understand understands understood understood understanding", after=r"(?= (?:that|how|what|why)\b)", not_after="suddenly")
_verbs("recognize recognizes recognized recognized recognizing", "accept accepts accepted accepted accepting | see sees saw seen seeing", "accept accepts accepted accepted accepting", after=r"(?= (?:that|the importance|the need|the value)\b)", not_after="widely internationally is was are")
_verbs("recognise recognises recognised recognised recognising", "accept accepts accepted accepted accepting | see sees saw seen seeing", "accept accepts accepted accepted accepting", after=r"(?= (?:that|the importance|the need|the value)\b)", not_after="widely internationally is was are")
_add(r"paving the way for", "making way for | opening the door to", "making way for")
_add(r"paves? the way for", "opens the door to | makes way for", "makes way for", not_after=_MODALS + " they we")
_add(r"pave the way for", "open the door to | make way for", "make way for", only_after=_MODALS + " they we also")
_add(r"(?<=\bcan )have an? (?:significant|profound|major|huge|big|considerable|substantial|strong|serious) (?:impact|effect|influence) on", "greatly affect | really change", "strongly affect", "really affect")
_add(r"has had an? (?:significant|profound|major|huge|big|considerable|substantial) (?:impact|effect|influence) on|has an? (?:significant|profound|major|huge|big|considerable|substantial) (?:impact|effect|influence) on", "strongly affects | does a lot to shape", "strongly affects")
_add(r"had an? (?:significant|profound|major|huge|big|considerable|substantial) (?:impact|effect|influence) on", "strongly affected | did a lot to shape", "strongly affected", not_after="has have having")
_add(r"have an? (?:negative|harmful|detrimental|adverse) (?:impact|effect) on", "harm | hurt", "harm", only_after=_MODALS + " they that which also")
_add(r"has an? (?:negative|harmful|detrimental|adverse) (?:impact|effect) on", "harms | hurts", "harms")
_add(r"have an? positive (?:impact|effect) on|have a positive influence on", "help | do good for", "benefit", only_after=_MODALS + " they that which also")
_add(r"has an? positive (?:impact|effect) on|has a positive influence on", "helps | does good for", "benefits")
_add(r"is (?:crucial|vital|essential|critical|pivotal)(?= (?:for|to|in|that|because|when|if)\b|[.,;])", "is very important | is necessary", "is very important", "really matters")
_add(r"are (?:crucial|vital|essential|critical|pivotal)(?= (?:for|to|in|because|when|if)\b|[.,;])", "are very important | are necessary", "are very important", "really matter")
_add(r"is (?:very |also )?important(?= (?:for|because|in|when)\b|[.,;])", "matters | counts", "", "matters", not_after="it")
_add(r"are important(?= (?:for|because|in|when)\b|[.,;])", "matter | count", "", "matter")
_add(r"focuses on", "is about | deals with", "deals with", "is about")
_add(r"depends on", "comes down to", "", "comes down to")
_add(r"requires", "takes | calls for | needs", "calls for", "takes", not_after="and", not_before="to that")
_add(r"allows(?= [a-z]+(?: [a-z]+)? to\b)", "helps | makes it possible for", "makes it possible for", "helps", not_before="for")
_add(r"allow(?= [a-z]+(?: [a-z]+)? to\b)", "help | make it possible for", "make it possible for", "help", not_before="for", not_after="not", only_after=_MODALS + " they that which also")

# --- stock phrases -------------------------------------------------------------------------
_add(r"through(?= (?!thing|spring|evening|morning|king|ring|string|ceiling|everything|anything|nothing|something)[a-z]{3,}ing\b)", "by", "by", "by", not_after="go goes going went gone live lived living cut pass run")
_add(r"when it comes to", "with | in", "with regard to", "with")
_add(r"in the face of", "despite | against", "despite")
_add(r"in the midst of", "in the middle of | during", "during")
_add(r"in light of", "because of | given", "given", "because of")
_add(r"at the heart of", "central to", "central to", only_after="is are lies was")
_add(r"in essence,|at its core,", "basically, | put simply,", "", "basically,")
_add(r"by doing so,", "this way,", "in this way,", "this way,")
_add(r"in this way,", "like this, | this way,", "")
_add(r"a growing number of|an increasing number of", "more and more", "", "more and more")
_add(r"increasingly(?= (?:important|common|popular|difficult|complex|clear|aware|dependent|connected|reliant)\b)", "more and more | ever more", "ever more", "more and more", not_after="become becoming an")
_add(r"in the pursuit of", "in search of | looking for", "in search of")
_add(r"tapestry of", "mix of", "mixture of", "mix of")
_add(r"a mix of", "a mixture of", "a mixture of")
_add(r"on a daily basis", "every day", "every day", "every day")
_add(r"on a regular basis", "regularly | often", "regularly", "often")
_add(r"on the rise", "rising | growing", "rising", "going up")
_add(r"the majority of(?= the\b)", "most of", "most of", "most of", not_after="vast in")
_add(r"the (?:vast )?majority of(?= (?!the\b|these\b|those\b|this\b|our\b|their\b|its\b|his\b|her\b)[a-z]+)", "most", "most", "most", not_after="in")
_add(r"in addition to", "besides | on top of", "besides", "on top of")
_add(r"as opposed to", "rather than | instead of", "rather than", "instead of")
_add(r"a sense of(?= (?:community|belonging|purpose|responsibility|unity|identity|pride)\b)", "a feeling of", "a feeling of", "a feeling of", not_after="make")
_add(r"cutting-edge(?= [a-z]+)", "modern", "modern", "modern", not_after="most")
_add(r"ever-evolving|ever-changing|rapidly evolving|rapidly changing|fast-changing", "changing", "changing", "changing")
_add(r"evolving", "changing", "changing", "changing", only_after="the an constantly continually an rapidly this our")
_add(r"groundbreaking", "new | major", "major", "new", not_after="most")
_add(r"game-changing", "major", "major", "big")
_add(r"the aforementioned", "this earlier | the earlier", "the earlier", "the earlier")
_add(r"with the aim of|with the goal of|with the intention of", "in the hope of", "", "hoping for")
_add(r"the ability to", "the power to | the skill to", "", "the skill to", not_after="have has had with")
_add(r"has the ability to|has the capacity to", "can", "can", "can")
_add(r"have the ability to|have the capacity to", "can", "can", "can", not_after=_MODALS + " not")
_add(r"it is evident that|it is clear that|it is apparent that", "clearly,", "", "clearly,")
_add(r"there is a growing", "there is more and more", "", "", not_before="number body")
_add(r"first and foremost", "first of all", "first", "first of all")
_add(r"a myriad of|myriad|a plethora of|a multitude of", "many", "many", "loads of", not_after="the a")
_add(r"a testament to", "proof of | a sign of", "evidence of", "proof of")
_add(r"a beacon of", "a sign of", "a symbol of", "a sign of")
_add(r"goes beyond|extends beyond", "is about more than", "", "is about more than", not_before="the")
_add(r"beyond(?= (?:just|simply|merely)\b)", "to more than", "", "to more than", only_after="goes extends go extend")
_add(r"during(?= the (?:first|last|early|late|summer|winter|spring|autumn|1\d|2\d|[a-z]+ century))", "in", "in", "in")
_add(r"in recent times|in recent decades", "lately | over the last few decades", "over the past few decades", "lately")
_add(r"over the years", "over time", "over time", "over time")
_add(r"in the long run|in the long term", "over time | later on", "over time", "over time")
_add(r"at the same time,", "even so, | then again,", "")
_add(r"to a certain extent|to some extent", "partly | in part", "in part", "partly")
_add(r"a great deal of|a significant amount of|a considerable amount of", "much | plenty of", "much", "a lot of")
_add(r"a significant portion of|a large portion of|a significant part of", "much of | a large part of", "much of", "a lot of")
_add(r"it can be difficult to", "it is not always easy to", "it is not always easy to", "it can be hard to")
_add(r"may(?= (?:not )?(?:be|have|lead|cause|find|also|feel|need|become|help|result|seem|even|affect|struggle)\b)", "might", "might", "might", not_after="in")
_add(r"could(?= (?:be|have|lead|cause|also|help|result|mean|become)\b)", "might", "might", "might", not_after="that who which i he she")
_add(r"can(?= (?:also )?(?:lead|cause|result|affect|create|make)\b)", "may", "may", "", not_after="you we i that how")

# --- stock adjectives and adverbs --------------------------------------------------------------
_add(r"(?:highly|extremely|incredibly|remarkably|immensely|exceptionally)(?= (?!skilled|trained|qualified|educated)[a-z]+(?:ive|ful|ant|ent|al|ous|ed|ing|ble|ult|ex|ique)\b)", "very", "very", "really", not_after="most more")
_add(r"truly|genuinely", "really", "", "really")
_add(r"deeply(?= (?:rooted|held|affected|concerned|personal|connected|committed)\b)", "strongly", "strongly", "really", not_before="rooted")
_add(r"vast(?= (?:amounts?|array|number|quantity|majority|range|network)s?\b)", "huge | large", "large", "huge")
_add(r"immense", "huge | great", "great", "huge", not_after="more most")
_add(r"countless", "many", "many", "loads of", not_after="the")
_add(r"newfound", "new", "new", "new")
_add(r"broader(?= [a-z]+)", "wider", "wider", "wider", not_after="the")
_add(r"deeper(?= (?:understanding|insight|knowledge|appreciation|connection)\b)", "better | fuller", "fuller", "better")
_add(r"(?:remarkable|incredible)(?= [a-z]+)", "striking | amazing", "striking", "amazing", not_after="most more")
_add(r"meticulous", "careful", "careful", "careful")
_add(r"meticulously", "carefully", "carefully", "carefully")
_add(r"captivating", "fascinating | gripping", "fascinating", "gripping", not_after="more most")
_add(r"compelling(?= (?!me\b|us\b|him\b|them\b|her\b|it\b|people\b|the\b)[a-z]+)", "strong | convincing", "convincing", "strong", not_after="more most")
_add(r"pressing(?= (?:issues?|problems?|concerns?|challenges?|needs?|matters?|questions?)\b)", "urgent", "urgent", "urgent", not_after="most more")
_add(r"specific(?= [a-z]+)", "particular | certain", "particular", "", not_after="more most a very")
_add(r"key(?= (?:factor|reason|part|point|issue|component|aspect|element|feature|difference|benefit|idea|theme|finding|concept)s?\b)", "main", "main", "main")
_add(r"crucial", "important", "important", "important", not_after="most more is are be was were")
_add(r"innovative", "new", "new", "new", not_after="more most is are and")
_add(r"detrimental|adverse(?= effects?\b)", "harmful", "harmful", "bad")
_add(r"beneficial", "useful | helpful", "useful", "good", not_after="more most")
_add(r"sufficient|adequate(?= [a-z]+)", "enough", "enough", "enough", not_after="a an the more not is are be")
_add(r"increased(?= (?:risk|demand|competition|pressure|access|use|awareness|productivity|efficiency|stress|levels|costs|investment|awareness)\b)", "more | higher", "higher", "more", not_after="has have had is are was were be been")
_add(r"modern(?= (?:society|world|life|times)\b)", "today's", "", "today's", only_after="in our of to")
_add(r"entire(?= [a-z]+)", "whole", "whole", "whole", not_after="an")
_add(r"undoubtedly|undeniably", "certainly | clearly", "certainly", "no doubt")
_add(r"effectively(?= [a-z]+(?:e|t|n|k|l|p|d|s|y)\b)", "properly", "properly", "properly", only_after="to")
_add(r"currently", "now", "at present", "now", not_after="is are")
_add(r"initially,?(?= (?:i|the|he|she|they|it|we)\b)", "at first", "at first", "at first")
_add(r"gradually", "slowly | little by little", "slowly", "bit by bit")
_add(r"subsequently", "later | then", "later", "then", not_after="and")
_add(r"consistently(?= [a-z]+)", "always | regularly", "regularly", "always")
_add(r"swiftly", "quickly", "quickly", "fast")
_add(r"further(?= (?:research|studies|work|investigation|analysis|study)\b)", "more", "more", "more")
_add(r"overarching", "main | overall", "main", "main")
_add(r"nuanced(?= [a-z]+)", "subtle | detailed", "subtle", "detailed", not_after="more")
_add(r"holistic(?= [a-z]+)", "complete | all-round", "complete", "all-round", not_after="more")
_add(r"tangible", "real | concrete", "concrete", "real", not_after="more")
_add(r"daunting(?= [a-z]+)", "difficult | frightening", "difficult", "scary", not_after="more most")
_add(r"imperative(?= (?:that|to)\b)", "necessary | important", "necessary", "important")
_add(r"underlying(?= (?:causes?|problems?|issues?|reasons?)\b)", "root | deeper", "deeper", "real", not_after="more")

# --- stock nouns ---------------------------------------------------------------------------------
_add(r"factors", "things | causes", "causes", "things", only_after="many several other these such different main")
_add(r"significance(?= of\b)", "importance", "importance", "importance")
_add(r"importance(?= of\b)", "value", "value", "", not_after="of utmost")
_add(r"commitment(?= to\b)", "dedication", "dedication", "")
_add(r"dedication(?= to\b)", "commitment", "commitment", "")
_add(r"strategies", "plans | methods", "methods", "plans", not_after="these investment")
_add(r"initiatives", "projects | schemes", "schemes", "projects")
_add(r"stakeholders", "those involved | the people involved", "those involved", "everyone involved", not_after="the all key and other of")
_add(r"resilience", "strength", "strength", "strength")
_add(r"reliance(?= on\b)", "dependence", "dependence", "dependence")
_add(r"collaboration", "cooperation | teamwork", "cooperation", "teamwork", not_after="a in")
_add(r"aspects(?= of\b)", "parts | sides", "parts", "parts")
_add(r"aspect(?= of\b)", "part | side", "part", "part")
_add(r"era(?= (?:of|where|in|when)\b)", "age | time", "age", "time", not_after="new")
_add(r"shift(?= (?:towards?|from|in)\b)", "move | change", "move", "change", only_after="a the this major significant big recent gradual large")
_add(r"healthcare", "health care", "health care", "health care", not_after="mental")
_add(r"essence(?= of\b)", "heart | core", "core", "heart", not_after="in")
_add(r"solace", "comfort", "comfort", "comfort")
_add(r"endeavou?rs", "efforts | projects", "efforts", "projects")
_add(r"endeavou?r", "effort | project", "effort", "project", not_after="to we they will")
_add(r"perspectives(?= on\b)", "views", "views", "views")
_add(r"perspective(?= on\b)", "view | outlook", "view", "view")
_add(r"obstacles", "barriers | hurdles", "barriers", "hurdles")
_add(r"outcomes", "results", "results", "results", not_after="health clinical patient")
_add(r"outcome", "result", "result", "result")
_add(r"disparities", "gaps | differences", "differences", "gaps")
_add(r"proficiency", "skill", "skill", "skill")
_add(r"necessity(?= (?:of|for)\b)", "need", "need", "need")
_add(r"insights?(?= (?:into|on|about)\b)", "understanding", "understanding", "understanding", only_after="valuable deeper better more greater gain new")
_add(r"advancement(?= (?:of|in)\b)", "progress", "progress", "progress", not_after="the an")
_add(r"interactions", "contact | dealings", "contact", "contact", not_after="these complex social between the")
_add(r"component(?= of\b)", "part", "part", "part")
_add(r"components(?= of\b)", "parts", "parts", "parts")
_add(r"utili[sz]ation(?= of\b)", "use", "use", "use")

# --- more essay wording ---------------------------------------------------------------------------
_verbs("lead_to leads_to led_to led_to leading_to", "cause causes caused caused causing | bring_about brings_about brought_about brought_about bringing_about", "result_in results_in resulted_in resulted_in resulting_in", after=r"(?= (?:a|an|the|more|less|better|higher|lower|greater|increased|reduced|poor|serious|new|many|rapid|delays?|problems|confusion|conflict|stress|anxiety)\b)", not_after="roads road paths path stairs door streets")
_add(r"(?<=, )such as", "for example | like | including", "for example | including", "like")
_add(r"such as", "like", "", "like", not_after="is are was were be and")
_add(r"challenging(?= [a-z]+)", "hard | difficult", "difficult", "hard", only_after="a an very most especially particularly these")
_add(r"consequences", "effects", "effects", "effects", not_after="face suffer the")
_verbs("reshape reshapes reshaped reshaped reshaping", "change changes changed changed changing", "alter alters altered altered altering")
_verbs("revolutionize revolutionizes revolutionized revolutionized revolutionizing", "change changes changed changed changing", "change changes changed changed changing")
_verbs("revolutionise revolutionises revolutionised revolutionised revolutionising", "change changes changed changed changing", "change changes changed changed changing")
_add(r"has emerged as", "has become", "has become", "has become")
_add(r"have emerged as", "have become", "have become", "have become")
_add(r"emerged as(?= an?\b)", "became", "became", "became", not_after="has have had")
_add(r"(?:enabled|empowered)(?= (?:people|users|students|them|us|workers|companies|individuals|learners) to\b)", "helped", "helped", "helped")
_verbs("lack lacks lacked lacked lacking", "have_no has_no had_no had_no having_no", "", after=r"(?= (?:access|protection|support|clear|proper|adequate|basic|experience|evidence)\b)", not_after="a the this of")
_verbs("undermine undermines undermined undermined undermining", "weaken weakens weakened weakened weakening | damage damages damaged damaged damaging", "weaken weakens weakened weakened weakening")
_verbs("yield yields yielded yielded yielding", "bring brings brought brought bringing | produce produces produced produced producing", "produce produces produced produced producing", not_after="the a crop bond high dividend")
_verbs("articulate articulates articulated articulated articulating", "set_out sets_out set_out set_out setting_out | explain explains explained explained explaining", "set_out sets_out set_out set_out setting_out", after=rf"(?= {_DET}\b)")
_verbs("transcend transcends transcended transcended transcending", "go_beyond goes_beyond went_beyond gone_beyond going_beyond", "go_beyond goes_beyond went_beyond gone_beyond going_beyond")
_verbs("generate generates generated generated generating", "produce produces produced produced producing | make makes made made making", "produce produces produced produced producing", not_before="by", not_after="ai computer")
_verbs("employ employs employed employed employing", "use uses used used using", "use uses used used using", after=r"(?= (?:a|an|the|vivid|various|several|different|rich|strong|both|many|imagery|techniques|methods|language|symbolism)\b)", not_after="be are is was were been")
_verbs("portray portrays portrayed portrayed portraying", "show shows showed shown showing | describe describes described described describing", "present presents presented presented presenting", after=r"(?= (?:the|a|an|how|his|her|their|women|men)\b)")
_verbs("depict depicts depicted depicted depicting", "show shows showed shown showing | describe describes described described describing", "describe describes described described describing", after=r"(?= (?:the|a|an|how|his|her|their|women|men)\b)")
_verbs("symbolize symbolizes symbolized symbolized symbolizing", "stand_for stands_for stood_for stood_for standing_for", "represent represents represented represented representing")
_verbs("symbolise symbolises symbolised symbolised symbolising", "stand_for stands_for stood_for stood_for standing_for", "represent represents represented represented representing")
_verbs("unfold unfolds unfolded unfolded unfolding", "go_on goes_on went_on gone_on going_on | develop develops developed developed developing", "develop develops developed developed developing", not_before="the a his her", not_after="to")
_add(r"contribute to(?= (?:poor|climate|global|higher|stress|pollution|inequality|social|the problem|a)\b)", "help cause | add to", "add to", "add to")
_add(r"contributes to(?= (?:poor|climate|global|higher|stress|pollution|inequality|social|the problem|a)\b)", "helps cause | adds to", "adds to", "adds to")
_add(r"contribute", "help | do their part", "help", "help", only_after="also", not_before="to a an the")
_verbs("collaborate collaborates collaborated collaborated collaborating", "work_together works_together worked_together worked_together working_together | cooperate cooperates cooperated cooperated cooperating", "cooperate cooperates cooperated cooperated cooperating", not_before="with")
_verbs("collaborate collaborates collaborated collaborated collaborating", "work works worked worked working", "work works worked worked working", after=r"(?= with\b)")
_verbs("tailor tailors tailored tailored tailoring", "adapt adapts adapted adapted adapting | fit fits fitted fitted fitting", "adapt adapts adapted adapted adapting", after=r"(?= (?:[a-z]+ )?[a-z]+ to\b)")
_verbs("establish establishes established established establishing", "set sets set set setting", "set sets set set setting", after=r"(?= (?:clear|realistic|high|new) (?:expectations|goals|rules|standards|boundaries|targets|limits)\b)")
_add(r"poses an? (?:significant|serious|major|grave|considerable|real|growing) (?:threat|risk|danger) to", "is a serious threat to | threatens", "threatens", "is a real threat to")
_add(r"pose an? (?:significant|serious|major|grave|considerable|real|growing) (?:threat|risk|danger) to", "are a serious threat to | threaten", "threaten", "are a real threat to", not_after=_MODALS)
_add(r"poses a (?:challenge|problem) (?:for|to)", "is a problem for", "is a problem for", "is a problem for")
_add(r"(?:poses|presents|brings) (?:several|a number of|many|some|various|numerous|significant|serious|its own|unique|new) challenges", "brings problems of its own | has its problems", "brings its own difficulties", "has its problems")
_add(r"(?:poses|presents) challenges (?:for|to)", "causes problems for | makes things harder for", "causes problems for", "makes things harder for")
_add(r"(?:pose|present) challenges (?:for|to)", "cause problems for", "cause problems for", "make things harder for", not_after="that which")
_add(r"one of the most (?:pressing|significant|critical|important|urgent|serious) (?:challenges|issues|problems)", "one of the biggest problems", "one of the most serious problems", "one of the biggest problems")
_add(r"(?:is|serves as|stands as) a (?:timeless |stark |powerful |constant |poignant |sobering )?reminder that", "reminds us that", "reminds the reader that", "reminds us that")
_add(r"(?:is|serves as|stands as) a (?:timeless |stark |powerful |constant |poignant |sobering )?reminder of", "reminds us of", "recalls", "reminds us of")
_add(r"also plays an? (?:significant|important|major|vital|crucial|key|critical|pivotal|central|essential) (?:role|part)(?=[.,;])", "matters a great deal too | is also very important", "is also very important", "matters a lot too")
_add(r"plays an? (?:significant|important|major|vital|crucial|key|critical|pivotal|central|essential) (?:role|part)(?=[.,;])", "matters a great deal | is very important", "is very important", "matters a lot", not_after="also")
_add(r"play an? (?:significant|important|major|vital|crucial|key|critical|pivotal|central|essential) (?:role|part)(?=[.,;])", "matter a great deal", "", "matter a lot", only_after=_MODALS + " they that which also")
_add(r"higher levels of", "more | greater", "greater", "more")
_add(r"lower levels of", "less", "less", "less")
_add(r"high levels of|a high level of", "a lot of | much", "considerable", "lots of")
_add(r"greater(?= (?:flexibility|autonomy|efficiency|freedom|control|awareness|independence|access|understanding|transparency|equality|security|support|emphasis|confidence|cooperation|productivity)\b)", "more", "more", "more", not_after="a the far much")
_add(r"improved(?= (?:access|productivity|efficiency|communication|performance|health|quality|outcomes|results|work-life|living)\b)", "better", "better", "better", not_after="has have had is are was were be been greatly significantly the")
_add(r"enhanced(?= [a-z]+)", "better | improved", "improved", "better", not_after="has have had is are was were be been greatly significantly the it they we")
_add(r"employment opportunities|job opportunities", "jobs", "", "jobs")
_add(r"in search of (?:employment|work)", "to look for work | to find work", "to find work", "to look for work")
_add(r"employment(?= (?:benefits|rights)\b)", "work", "", "work")
_add(r"adolescents", "teenagers | young people", "young people", "teenagers")
_add(r"educators", "teachers", "teachers", "teachers", not_after="and")
_add(r"learners", "students", "students", "students", not_after="english language")
_add(r"each learner|every learner", "each student", "each student", "every student")
_add(r"employees", "workers | staff", "staff", "workers", not_after="and their the")
_add(r"nations", "countries", "countries", "countries", not_after="united first")
_add(r"adolescence", "the teenage years", "", "the teenage years")
_add(r"humanity(?= (?:today|faces|has|is|will|must|can)\b)", "the human race | mankind", "", "the human race")
_add(r"facing (?:humanity|the world|society) today", "we face today | in the world today", "in the world today", "we face today")
_add(r"in contemporary society|in modern society|in today's society", "today | in society today", "today", "these days")
_add(r"contemporary(?= [a-z]+)", "modern | present-day", "modern", "modern", not_after="most more")
_add(r"(?<=\bthe )(?:contemporary|modern)(?= (?:workplace|world|economy|classroom|age)\b)", "present-day", "present-day", "")
_add(r"fundamentally", "completely | deeply", "completely", "totally")
_add(r"disproportionately", "unfairly", "", "", only_after="are is")
_add(r"particularly following|especially following", "especially after | most of all after", "especially after", "especially since")
_add(r"following(?= the (?:[A-Z]|war|pandemic|death|release|publication|collapse|introduction|crisis))", "after", "after", "after", not_after="by are is were was and in of on")
_add(r"in times of (?:uncertainty|crisis)", "when times are hard", "", "when times are hard")
_add(r"in the long run", "over time | later", "over time", "over time")
_add(r"at the (?:cost|expense) of", "at the price of", "", "")
_add(r"on their own terms", "in their own way", "", "")
_add(r"is needed to|is required to", "will be needed to", "will be needed to", "is needed to")
_add(r"requires a (?:collective|concerted|joint) effort", "needs everyone to work together", "calls for joint work", "needs everyone to work together", not_before="that")
_add(r"collective(?= (?:effort|action|responsibility)\b)", "joint | shared", "joint", "shared")
_add(r"excessive(?= (?:use|consumption|drinking|spending|exposure|screen|time|noise)\b)", "too much", "heavy", "too much", not_after="an the")
_add(r"limited(?= (?:access|funding|support|time|money|space|evidence|information|knowledge|experience)\b)", "little", "little", "little", not_after="a the very more with is are")
_add(r"inadequate(?= [a-z]+)", "poor", "poor", "poor", not_after="an more")
_add(r"insufficient(?= [a-z]+)", "too little | not enough", "too little", "not enough", not_after="an more is are be was were been")
_add(r"a shortage of", "a lack of | too few", "a lack of", "too few")
_add(r"appropriate(?= [a-z]+)", "suitable | proper", "suitable", "proper", not_after="an more most is are not and")
_add(r"unprecedented(?= (?:opportunities|challenges|access|ways|changes|possibilities)\b)", "new", "new", "new")
_add(r"unprecedented(?= (?:growth|levels?|scale|rate|speed|economic|demand|heat)\b)", "record", "record", "record", not_after="an")
_add(r"promising(?= (?:solution|approach|results?|direction|future|way|alternative)s?\b)", "hopeful | good", "good", "good", not_after="more most")
_add(r"transition(?= (?:to|towards?|from)\b)", "move", "move", "move", only_after="a the this global gradual energy smooth")
_add(r"towards(?= (?:a|an|the|better|greater|more)\b)", "to", "", "", only_after="move shift transition step moving progress")
_add(r"narrative(?= (?:of|is|unfolds|develops|goes)\b)", "story", "story", "story", not_after="grand dominant")
_add(r"protagonist", "main character | hero", "main character", "main character")
_add(r"exploration(?= of\b)", "study | account", "study", "look", not_after="space oil")
_add(r"an exploration of", "a study of | an account of", "a study of", "a look at")
_add(r"in pursuit of", "in search of | to get", "in search of", "to get")
_add(r"ultimately(?! [a-z]+ing\b)", "in the end", "in the end", "in the end")
_add(r"laid the (?:foundation|foundations|groundwork) for", "led the way to | were the start of", "prepared the way for", "led the way to", only_after="that which reforms they changes events")
_add(r"marked a (?:significant |major |key |crucial )?turning point in", "changed the course of", "changed the course of", "changed the course of")
_add(r"marks a (?:significant |major |key |crucial )?turning point in", "changes the course of", "changes the course of", "changes the course of")
_add(r"continues to be", "is still", "is still", "is still")
_add(r"continues to grow", "is still growing", "is still growing", "keeps growing")
_add(r"continues to (?:evolve|change)", "is still changing", "is still changing", "keeps changing")
_add(r"continue to(?= (?:influence|shape|affect|face|play|grow|struggle|suffer|use|rely|exist)\b)", "still", "still", "still", only_after="that they which we people many")
_add(r"which in turn", "which", "which", "which")
_add(r"well-being", "health | welfare", "welfare", "health", not_after="and health mental physical emotional of")
_add(r"mental well-being", "mental health", "mental health", "mental health")
_add(r"foster(?= (?:a|an|the|trust|empathy|creativity|innovation|cooperation|collaboration|understanding|resilience)\b)", "build | encourage", "encourage", "build")
_add(r"fosters(?= (?:a|an|the|trust|empathy|creativity|innovation|cooperation|collaboration|understanding|resilience)\b)", "builds | encourages", "encourages", "builds")
_add(r"fostering(?= (?:a|an|the|trust|empathy|creativity|innovation|cooperation|collaboration|understanding|resilience)\b)", "building | encouraging", "encouraging", "building")
_add(r"a culture of(?= (?:innovation|learning|respect|openness|trust)\b)", "a habit of | a climate of", "a climate of", "a habit of")
_add(r"instances of", "cases of", "cases of", "cases of", not_after="other")
_add(r"in recent years,", "lately, | over the past few years,", "over the past few years,", "lately,")
_add(r"the introduction of(?= [a-z]+)", "bringing in", "", "bringing in", not_after="to since with after before following")
_add(r"it is widely (?:accepted|believed|recogni[sz]ed) that", "most people accept that", "it is generally accepted that", "most people think that")
_add(r"alongside", "along with | next to", "along with", "along with", not_after="work worked working")
_add(r"obtain", "get", "", "get", only_after=_MODALS)
_add(r"possess", "have", "have", "have", only_after=_MODALS + " they we people students who")

# Sentence openers: (opener, replacement openers, informal ones). "" drops it.
OPENERS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("Overall,", ("", "In general,"), ("All in all,",)),
    ("Ultimately,", ("", "In the end,"), ()),
    ("Additionally,", ("", "Also,"), ()),
    ("Furthermore,", ("", "Also,"), ()),
    ("Moreover,", ("", "Also,"), ()),
    ("In addition,", ("", "Also,"), ()),
    ("Notably,", ("",), ()),
    ("Importantly,", ("",), ()),
    ("Interestingly,", ("",), ()),
    ("Indeed,", ("",), ()),
    ("In conclusion,", ("", "To conclude,"), ()),
    ("In summary,", ("", "To sum up,"), ()),
    ("To summarize,", ("",), ()),
    ("However,", ("Even so,", "Yet"), ("But", "Still,")),
    ("Nevertheless,", ("Even so,", "Yet"), ("Still,",)),
    ("Nonetheless,", ("Even so,", "Yet"), ("Still,",)),
    ("Therefore,", ("For this reason,", "As a result,"), ("So",)),
    ("Thus,", ("For this reason,",), ("So",)),
    ("Hence,", ("For this reason,",), ("So",)),
    ("Consequently,", ("For this reason,", "As a result,"), ("So",)),
    ("As a result,", ("Because of this,",), ("So",)),
    ("In contrast,", ("By contrast,",), ("But",)),
    ("On the other hand,", ("Then again,", "By contrast,"), ("But",)),
    ("Similarly,", ("In the same way,", "Likewise,"), ()),
    ("For instance,", ("For example,",), ()),
    ("For example,", ("For instance,",), ()),
    ("Specifically,", ("In particular,", ""), ()),
    ("Firstly,", ("First,",), ()),
    ("Secondly,", ("Second,",), ()),
    ("Lastly,", ("Finally,",), ()),
    ("Finally,", ("Last,", "Lastly,"), ()),
    ("Clearly,", ("",), ()),
    ("Essentially,", ("", "In short,"), ("Basically,",)),
    ("Consequently,", ("", "Because of this,"), ()),
    ("Unfortunately,", ("Sadly,",), ()),
    ("As such,", ("For this reason,",), ("So",)),
    ("In essence,", ("", "In short,"), ()),
    ("In fact,", ("",), ()),
    ("Meanwhile,", ("At the same time,", ""), ()),
    ("At the same time,", ("", "Then again,"), ("But",)),
    ("To begin with,", ("First,",), ()),
    ("First and foremost,", ("First,",), ()),
    ("Despite this,", ("Even so,", "Yet"), ("Still,", "But")),
    ("Despite these challenges,", ("Even so,",), ("Still,",)),
    ("By contrast,", ("Then again,",), ("But",)),
)

_INSTITUTION = r"(?:country|city|company|government|world|nation|region|organi[sz]ation|state|university|school|economy|planet|book|story|film|system|model|paper|article|study|town|industry|society|community|project|programme|program|author|novel)"


def _possessive(match: re.Match[str]) -> str:
    return f"the {match[3]} of {match[1].lower()} {match[2]}"


def _not_only(match: re.Match[str]) -> str:
    return f"both {match[1]} and {match[2]}"


# Things that take a singular verb, for "the impact of X on" -> "how X affects".
_MASS = (r"(?:(?:the )?(?:social media|technology|climate change|education|globali[sz]ation|artificial intelligence|AI|"
         r"tourism|pollution|music|sport|exercise|stress|poverty|inequality|immigration|advertising|the internet|television|"
         r"automation|urbani[sz]ation|the pandemic|remote work|online learning|social isolation|deforestation|inflation|"
         r"unemployment|sleep|diet|culture|religion|language|racism|discrimination|bullying|homework))")


_GIVE = {"provide": "give", "provides": "gives", "providing": "giving"}
_GERUNDS = {
    "use": "using", "implementation": "introducing", "creation": "creating", "adoption": "adopting",
    "promotion": "promoting", "reduction": "reducing", "protection": "protecting", "establishment": "setting up",
    "development": "developing", "introduction": "introducing", "removal": "removing", "integration": "combining",
}


def _affects(match: re.Match[str]) -> str:
    return f"how {match[1]} affects"


_PEOPLE = r"(?:man|woman|person|boy|girl|child|people|player|teacher|student|leader|author|character|friend|teams?|writer|doctor|patient)"
_CLAUSE_NOUNS = r"(?:fact|idea|belief|claim|view|hope|fear|sense|feeling|way|day|time|moment|reason|proof|evidence|notion|assumption|news|sign|chance|risk|possibility|conclusion|point|extent|thing|argument|one|same|theory|knowledge)"

# Whole constructions: (pattern, builder, formal text allowed).
CONSTRUCTIONS: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], str], bool], ...] = (
    # "the country's economy" -> "the economy of the country"
    (re.compile(rf"\b(the|this|our) ({_INSTITUTION})['’]s ([a-z]+)(?= (?:is|are|was|were|has|have|had|will|can|in|on|and|to|by|for|from|with|at)\b|[.,;])", re.IGNORECASE), _possessive, True),
    # "not only X but also Y" -> "both X and Y"
    (re.compile(r"\bnot only ([a-z]+(?: [a-z]+)?) but also ([a-z]+)\b"), _not_only, True),
    # "not only harms X but also costs Y" -> "harms X and also costs Y"
    (re.compile(r"\bnot only (?!(?:is|are|was|were|do|does|did|has|have|had|can|will|would|because|when|if|in|on|for|by|to|the|a|an)\b)([a-z]+(?:s|ed)\b[^,;.]{2,70}?),? but (?:also )?(?=[a-z]+(?:s|ed)\b)"), lambda m: f"{m[1]} and also ", True),
    # "the impact of social media on" -> "how social media affects"
    (re.compile(rf"\bthe (?:impact|effects?|influence) of ({_MASS}) on(?= (?!how\b)[a-z]+)", re.IGNORECASE), _affects, True),
    # "plays a key role in" keeps its verb: "a key role in" -> "a key part in"
    (re.compile(r"\b(an? (?:[a-z]+ )?)role in\b"), lambda m: f"{m[1]}part in", True),
    # "This approach" -> "The approach", for nouns that only point back
    (re.compile(r"\b(This)(?= (?:approach|method|process|situation|problem|idea|change|shift|trend|strategy|system|practice|decision|result|finding|difference|growth|success|failure|debate|lack|relationship|knowledge|information|development|transformation|movement|project|event)\b)"), lambda m: "The", True),
    (re.compile(r"\b(These)(?= (?:changes|methods|problems|results|findings|challenges|differences|strategies|issues|factors|developments|ideas|measures|policies|systems|events|skills|benefits|experiences|efforts)\b)"), lambda m: "The", True),
    # "that are", "who are" + participle: "people who are affected" -> "people affected"
    (re.compile(r"(?<=[a-z]s )(?:that|which|who) (?:are|were) (?=(?:affected|used|needed|required|made|given|based|caused|involved|associated|related|linked|found|produced|created|designed)\b)"), lambda m: "", True),
    # "the use of X" -> "using X"
    (re.compile(r"(?<!\bto )(?<!\bmake )(?<!\bmakes )(?<!\bincrease )\bthe (use|implementation|creation|adoption|promotion|reduction|protection|establishment|development|introduction|removal|integration) of (?=(?!the\b|this\b|a\b|an\b)[a-zA-Z])", re.IGNORECASE), lambda m: _GERUNDS[m[1].lower()] + " ", True),
    # ", thereby encouraging" -> ", encouraging"
    (re.compile(r"(?<=, )(?:thereby|thus|hence) (?=[a-z]+ing\b)"), lambda m: "", True),
    # "Employers, in turn, benefit" -> "Employers also benefit"
    (re.compile(r", in turn, (?=[a-z]+)"), lambda m: " also ", True),
    # "disproportionately affect poor families." -> "hit poor families hardest."
    (re.compile(r"\bdisproportionately affect (?!by\b)((?:[a-z-]+ ){0,3}[a-z-]+)(?=[.,;])"), lambda m: f"hit {m[1]} hardest", True),
    # "It is essential for governments to act" -> "Governments must act"
    (re.compile(r"\bit is (therefore |also |thus )?(?:essential|crucial|important|vital|necessary|imperative) for ((?:(?!\bto\b|\bthat\b)[\w’',-]+ ){1,12}?)to (?=[a-z]+)", re.IGNORECASE), lambda m: f"{m[2]}must {'also ' if (m[1] or '').strip().lower() == 'also' else ''}", True),
    # "providing workers with greater" -> "giving workers greater"
    (re.compile(r"\b(provid(?:e|es|ing)) ((?:the |our |their |its )?(?:workers|people|students|employees|users|children|them|us|patients|individuals|readers|learners|teachers|companies|businesses|others)) with (?=[a-z]+)"), lambda m: f"{_GIVE[m[1]]} {m[2]} ", True),
    # "a system that is" -> "a system which is"
    (re.compile(rf"\b((?:an?|the) (?!{_PEOPLE}\b|{_CLAUSE_NOUNS}\b)[a-z]+) that(?= (?:is|was|has|can|could|will|would)\b)", re.IGNORECASE), lambda m: f"{m[1]} which", True),
    # "In 2013, the" -> "In 2013 the"
    (re.compile(r"(?:(?<=^)|(?<=[.!?] )|(?<=\n))((?:In|On|At|During|After|Before|By|Since) (?:the |this |that )?[\w’']+(?: [\w’']+)?), (?=(?:the|a|an|this|he|she|it|we|they|there|many|some|people|his|her|their|my|I)\b)"), lambda m: f"{m[1]} ", True),
    # "aside — detail — rest" -> "aside (detail) rest"
    (re.compile(r"(?<=\w) ?[—–] ?([^—–.!?()\n]{4,90}?) ?[—–] ?(?=[a-z])"), lambda m: f" ({m[1]}) ", True),
    # "is, therefore, important" -> "is therefore important"
    (re.compile(r", (therefore|thus|indeed|too|perhaps),(?= [a-z])"), lambda m: f" {m[1]}", True),
)

# Oxford comma in a short list: "a, b, and c" -> "a, b and c".
SERIAL = re.compile(r"(?<=, )((?:[\w’'-]+ ){0,3}[\w’'-]+), (and|or) (?=(?:[\w’'-]+ ){0,4}[\w’'-]+(?:[.;:]| (?:is|are|was|were|has|have|had|can|will|to|in|on|for|that|which)\b))")

# ", making it easier" -> ", which makes it easier". Only verbs whose subject can be
# the whole statement before the comma.
RESULTS: dict[str, tuple[str, str]] = {
    "making": ("makes", "made"), "allowing": ("allows", "allowed"), "leading to": ("leads to", "led to"),
    "resulting in": ("results in", "resulted in"), "causing": ("causes", "caused"),
    "ensuring": ("makes sure", "made sure"), "enabling": ("allows", "allowed"),
    "highlighting": ("shows", "showed"), "demonstrating": ("shows", "showed"), "showing": ("shows", "showed"),
    "creating": ("creates", "created"), "providing": ("gives", "gave"), "offering": ("offers", "offered"),
    "contributing to": ("adds to", "added to"), "reflecting": ("reflects", "reflected"),
    "suggesting": ("suggests", "suggested"), "underscoring": ("shows", "showed"),
    "emphasizing": ("stresses", "stressed"), "emphasising": ("stresses", "stressed"),
    "fostering": ("encourages", "encouraged"), "reinforcing": ("reinforces", "reinforced"),
    "helping": ("helps", "helped"),
}
RESULT_RE = re.compile(r", (?:thereby |thus |ultimately |potentially |further )?(" + "|".join(RESULTS) + r")(?= (?:it|them|us|people|the|a|an|this|that|how|users?|students|for|more|better|both|significant|new)\b)")

# "X. This means" -> "X, which means"
WHICH_RE = re.compile(r"\.( )This (?=(?:means|makes|shows|allows|helps|leads|gives|creates|causes|suggests|can|could|will|would|made|led|gave|showed|allowed|meant|helped)\b)")
PRONOUN_START = re.compile(r"(?:It|They|He|She|We|You|There|This|These) ")
