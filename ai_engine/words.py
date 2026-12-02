"""The set of words this engine will write, and the words it must never touch.

Two curated lists, both small enough to audit:

``is_known_word``    every word form the project is allowed to emit. It is built
                     from the vocabulary the project already ships (lexicon keys
                     and values, phrasing banks, contraction and spelling tables)
                     plus the function words. A generated form outside this set is
                     a probable non-word such as "liking" (for "like" + -ing) or
                     "saided", so the engine keeps the dictionary form instead.
``CLOSED_CLASS_WORDS`` determiners, prepositions and conjunctions. No thesaurus
                     may swap them: "including" -> "like" changes the grammar,
                     not the style.
"""

from __future__ import annotations

from functools import lru_cache

from ai_engine import resources

# Common English words the engine may emit that no shipped table contains
# (plural nouns, past tenses and comparatives of curated targets).
KNOWN_PAST_FORMS = frozenset(
    ["said", "found", "made", "took", "gave", "got", "went", "saw", "came", "knew", "thought", "told", "bought", "brought", "held", "kept", "left", "lost", "met", "paid", "ran", "sent", "spent", "taught", "wrote", "built", "began", "became", "chose", "spoke", "felt", "heard", "led", "grew", "stood", "understood", "won", "broke", "drove", "rose", "fell"]
)

COMMON_WORDS = frozenset(
    ["a", "able", "about", "above", "accept", "according", "account", "achieve", "across", "act", "action", "activity", "actually", "add", "addition", "additional", "address", "adopt", "adult", "advance", "advantage", "advice", "affect", "after", "again", "against", "age", "agency", "agent", "ago", "agree", "agreement", "ahead", "air", "all", "allow", "almost", "alone", "along", "already", "also", "although", "always", "among", "amount", "analysis", "and", "animal", "another", "answer", "any", "anyone", "anything", "appear", "apply", "approach", "area", "argue", "argument", "arm", "around", "arrive", "art", "article", "artist", "as", "ask", "assume", "attack", "attention", "attitude", "author", "authority", "available", "avoid", "away", "baby", "back", "bad", "bag", "ball", "bank", "bar", "base", "be", "beat", "beauty", "because", "become", "bed", "before", "begin", "behaviour", "behavior", "behind", "being", "belief", "believe", "benefit", "best", "better", "between", "beyond", "big", "bill", "billion", "bit", "black", "blood", "blue", "board", "body", "book", "born", "both", "box", "boy", "break", "bring", "brother", "budget", "build", "building", "business", "but", "buy", "by", "call", "camera", "campaign", "can", "candidate", "capital", "car", "card", "care", "career", "carry", "case", "catch", "cause", "cell", "center", "central", "century", "certain", "certainly", "chair", "challenge", "chance", "change", "character", "charge", "check", "child", "choice", "choose", "church", "citizen", "city", "civil", "claim", "class", "clear", "clearly", "close", "coach", "cold", "collection", "college", "color", "colour", "come", "commercial", "common", "community", "company", "compare", "computer", "concern", "condition", "conference", "consider", "consumer", "contain", "continue", "control", "cost", "could", "country", "couple", "course", "court", "cover", "create", "crime", "cultural", "culture", "cup", "current", "customer", "cut", "dark", "data", "daughter", "day", "dead", "deal", "death", "debate", "decade", "decide", "decision", "deep", "defense", "defence", "degree", "describe", "design", "despite", "detail", "determine", "develop", "development", "die", "difference", "different", "difficult", "dinner", "direction", "director", "discover", "discuss", "discussion", "disease", "do", "doctor", "dog", "door", "down", "draw", "dream", "drive", "drop", "drug", "during", "each", "early", "east", "easy", "eat", "economic", "economy", "edge", "education", "effect", "effort", "eight", "either", "election", "else", "employee", "end", "energy", "enjoy", "enough", "enter", "entire", "environment", "environmental", "especially", "establish", "even", "evening", "event", "ever", "every", "everyone", "everything", "evidence", "exactly", "example", "executive", "exist", "expect", "experience", "expert", "explain", "eye", "face", "fact", "factor", "fail", "fall", "family", "far", "fast", "father", "fear", "federal", "feel", "feeling", "few", "field", "fight", "figure", "fill", "film", "final", "finally", "financial", "find", "fine", "finger", "finish", "fire", "firm", "first", "fish", "five", "floor", "fly", "focus", "follow", "food", "foot", "for", "force", "foreign", "forget", "form", "former", "forward", "four", "free", "friend", "from", "front", "full", "fund", "future", "game", "garden", "general", "generation", "get", "girl", "give", "glass", "go", "goal", "good", "government", "great", "green", "ground", "group", "grow", "growth", "guess", "gun", "guy", "hair", "half", "hand", "hang", "happen", "happy", "hard", "have", "he", "head", "health", "hear", "heart", "heat", "heavy", "help", "her", "here", "herself", "high", "him", "himself", "his", "history", "hit", "hold", "home", "hope", "hospital", "hot", "hotel", "hour", "house", "how", "however", "huge", "human", "hundred", "husband", "idea", "identify", "if", "image", "imagine", "impact", "important", "improve", "in", "include", "including", "increase", "indeed", "indicate", "individual", "industry", "information", "inside", "instead", "institution", "interest", "interesting", "international", "interview", "into", "investment", "involve", "issue", "it", "item", "its", "itself", "job", "join", "just", "keep", "key", "kid", "kill", "kind", "kitchen", "know", "knowledge", "land", "language", "large", "last", "late", "later", "laugh", "law", "lawyer", "lay", "lead", "leader", "learn", "least", "leave", "left", "leg", "legal", "less", "let", "letter", "level", "lie", "life", "light", "like", "likely", "line", "list", "listen", "little", "live", "local", "long", "look", "lose", "loss", "lot", "love", "low", "machine", "magazine", "main", "maintain", "major", "majority", "make", "man", "manage", "management", "manager", "many", "market", "marriage", "material", "matter", "may", "maybe", "me", "mean", "measure", "media", "medical", "meet", "meeting", "member", "memory", "mention", "message", "method", "middle", "might", "military", "million", "mind", "minute", "miss", "mission", "model", "modern", "moment", "money", "month", "more", "morning", "most", "mother", "mouth", "move", "movement", "movie", "mr", "much", "music", "must", "my", "myself", "name", "nation", "national", "natural", "nature", "near", "nearly", "necessary", "need", "network", "never", "new", "news", "newspaper", "next", "nice", "night", "no", "none", "nor", "north", "not", "note", "nothing", "notice", "now", "number", "occur", "of", "off", "offer", "office", "officer", "official", "often", "oh", "oil", "ok", "old", "on", "once", "one", "only", "onto", "open", "operation", "opportunity", "option", "or", "order", "organization", "organisation", "other", "others", "otherwise", "our", "out", "outside", "over", "own", "owner", "page", "pain", "painting", "paper", "parent", "part", "participant", "particular", "particularly", "partner", "party", "pass", "past", "patient", "pattern", "pay", "peace", "people", "per", "perform", "performance", "perhaps", "period", "person", "personal", "phone", "physical", "pick", "picture", "piece", "place", "plan", "plant", "play", "player", "point", "police", "policy", "political", "politics", "poor", "popular", "population", "position", "positive", "possible", "power", "practice", "practise", "prepare", "present", "president", "pressure", "pretty", "prevent", "price", "private", "probably", "problem", "process", "produce", "product", "production", "professional", "professor", "program", "programme", "project", "property", "protect", "prove", "provide", "public", "pull", "purpose", "push", "put", "quality", "question", "quickly", "quite", "race", "radio", "raise", "range", "rate", "rather", "reach", "read", "ready", "real", "reality", "realize", "realise", "really", "reason", "receive", "recent", "recently", "recognize", "record", "red", "reduce", "reflect", "region", "relate", "relationship", "religious", "remain", "remember", "remove", "report", "represent", "republican", "require", "research", "resource", "respond", "response", "responsibility", "rest", "result", "return", "reveal", "rich", "right", "rise", "risk", "road", "rock", "role", "room", "rule", "run", "safe", "same", "save", "say", "scene", "school", "science", "scientist", "score", "sea", "season", "seat", "second", "section", "security", "see", "seek", "seem", "sell", "send", "senior", "sense", "series", "serious", "serve", "service", "set", "seven", "several", "shake", "share", "she", "shoot", "short", "shot", "should", "shoulder", "show", "side", "sign", "significant", "similar", "simple", "simply", "since", "sing", "single", "sister", "sit", "site", "situation", "six", "size", "skill", "small", "smile", "social", "society", "soldier", "some", "somebody", "someone", "something", "sometimes", "son", "song", "soon", "sort", "sound", "source", "south", "space", "speak", "special", "specific", "speech", "spend", "sport", "spring", "staff", "stage", "stand", "standard", "star", "start", "state", "statement", "station", "stay", "step", "still", "stock", "stop", "store", "story", "strategy", "street", "strong", "structure", "student", "study", "stuff", "style", "subject", "success", "successful", "such", "suddenly", "suffer", "suggest", "summer", "support", "sure", "surface", "system", "table", "take", "talk", "task", "tax", "teach", "teacher", "team", "technology", "television", "tell", "ten", "tend", "term", "test", "than", "thank", "that", "the", "their", "them", "themselves", "then", "theory", "there", "these", "they", "thing", "think", "third", "this", "those", "though", "thought", "thousand", "threat", "three", "through", "throughout", "throw", "thus", "time", "to", "today", "together", "tonight", "too", "top", "total", "tough", "toward", "towards", "town", "trade", "traditional", "training", "travel", "treat", "treatment", "tree", "trial", "trip", "trouble", "true", "truth", "try", "turn", "two", "type", "under", "understand", "unit", "until", "up", "upon", "us", "use", "usually", "value", "various", "very", "victim", "view", "violence", "visit", "voice", "wait", "walk", "wall", "want", "war", "watch", "water", "way", "we", "weapon", "wear", "week", "weight", "well", "west", "what", "whatever", "when", "where", "whether", "which", "while", "white", "who", "whole", "whom", "whose", "why", "wide", "wife", "will", "win", "wind", "window", "wish", "with", "within", "without", "woman", "wonder", "word", "work", "worker", "world", "worry", "would", "write", "writer", "wrong", "yard", "yeah", "year", "yes", "yet", "you", "young", "your", "yourself", "say", "says", "said", "state", "stated", "states", "show", "shows", "showed", "shown", "report", "reports", "reported", "note", "notes", "noted", "find", "finds", "found", "think", "thinks", "thought", "see", "sees", "seen", "take", "takes", "taken", "make", "makes", "made", "give", "gives", "given", "become", "becomes", "became", "begin", "begins", "began", "keep", "keeps", "kept", "hold", "holds", "held", "bring", "brings", "brought", "lead", "leads", "led", "set", "sets", "put", "puts", "run", "runs", "ran", "meet", "meets", "met", "pay", "pays", "paid", "sell", "sells", "sold", "send", "sends", "sent", "build", "builds", "built", "grow", "grows", "grown", "draw", "draws", "drew", "feel", "feels", "felt", "hear", "hears", "heard", "leave", "leaves", "left", "lose", "loses", "lost", "mean", "means", "meant", "read", "reads", "rise", "rises", "rose", "speak", "speaks", "spoke", "spend", "spends", "spent", "teach", "teaches", "taught", "tell", "tells", "told", "understand", "understands", "understood", "win", "wins", "won", "write", "writes", "wrote", "written", "break", "breaks", "broke", "choose", "chooses", "chose", "drive", "drives", "drove", "fall", "falls", "fell", "fly", "flies", "flew", "forget", "forgets", "forgot", "forget", "gotten", "get", "gets", "gotten", "go", "goes", "gone", "lie", "lies", "lay", "lay", "lays", "laid", "sit", "sits", "sat", "stand", "stands", "stood", "wear", "wears", "wore"]
)


@lru_cache(maxsize=1)
def known_words() -> frozenset[str]:
    vocabulary: set[str] = set()

    def add(value: str) -> None:
        for token in str(value).lower().replace("/", " ").split():
            cleaned = token.strip(".,;:!?()[]{}\"'“”‘’—-")
            if cleaned:
                vocabulary.add(cleaned)

    for table in (
        resources.ai_isms(),
        resources.ai_isms_formal(),
        resources.ai_isms_casual(),
        resources.ai_isms_simple(),
        resources.phrase_bank("neutral"),
        resources.phrase_bank("formal"),
        resources.phrase_bank("casual"),
        resources.phrase_bank("simple"),
        resources.condensations(),
        resources.contractions(),
        resources.lexicon_formal(),
        resources.lexicon_casual(),
        resources.lexicon_simple(),
        resources.function_words(),
    ):
        items = table.items() if isinstance(table, dict) else ((item, item) for item in table)
        for key, value in items:
            add(key)
            add(value)
    # The learned lexicon's *targets* are the words it may produce, so they
    # belong in the vocabulary; its noisy sources do not.
    lexicon = resources.builtin_lexicon()
    for table in lexicon.get("substitutions", {}).values():
        for target in table:
            add(target)
    for key, value in resources.us_to_gb_spelling().items():
        add(key)
        add(value)
    vocabulary.update(COMMON_WORDS)
    # Regular inflections of every known word, so "groups" and "changing" pass
    # while "liking" (from a preposition) and "saided" still fail.
    for word in list(vocabulary):
        for suffix in ("s", "es", "ed", "ing", "ly", "er", "est"):
            vocabulary.add(word + suffix)
    vocabulary.update({"studies", "studied", "policies", "policy", "agencies",
                       "agency", "companies", "company", "countries", "country"})
    return frozenset(vocabulary)


def is_known_word(word: str) -> bool:
    cleaned = word.strip(".,;:!?()[]{}\"'“”‘’—-").lower()
    if not cleaned:
        return True
    if " " in cleaned or "-" in cleaned:
        return all(is_known_word(part) for part in cleaned.replace("-", " ").split())
    # Irregular past forms never take -ed: "said" + "ed" = "saided" is not a
    # word, so the check looks for a doubled inflection before anything else.
    for suffix in ("ed", "ing", "s"):
        if cleaned.endswith(suffix) and cleaned[: -len(suffix)] in KNOWN_PAST_FORMS:
            return False
    # Generated inflections are accepted only when the stem is a real word and
    # the ending is one the engine itself produces. Otherwise "liking" (from a
    # preposition) would pass.
    for suffix in ("es", "s", "ed", "ing", "ly", "er", "est"):
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix) + 2:
            stem = cleaned[: -len(suffix)]
            if stem in COMMON_WORDS or stem in known_words():
                return True
    return cleaned in known_words()


CLOSED_CLASS_WORDS = frozenset(
    {
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "his",
        "her", "its", "our", "their", "some", "any", "no", "every", "each",
        "either", "neither", "both", "all", "more", "most", "much", "many",
        "few", "several", "such", "another", "enough", "less", "least", "own",
        "same", "and", "but", "or", "nor", "so", "yet", "because", "although",
        "though", "while", "whereas", "if", "unless", "since", "whether",
        "than", "as", "of", "in", "on", "at", "by", "for", "with", "about",
        "against", "between", "into", "through", "during", "before", "after",
        "above", "below", "to", "from", "up", "down", "out", "off", "over",
        "under", "again", "further", "then", "once", "here", "there", "when",
        "where", "why", "how", "via", "per", "upon", "within", "without",
        "among", "toward", "towards", "across", "along", "behind", "beyond",
        "despite", "except", "including", "excluding", "regarding",
        "concerning", "is", "are", "was", "were", "be", "been", "being", "am",
        "do", "does", "did", "have", "has", "had", "can", "could", "will",
        "would", "shall", "should", "may", "might", "must", "ought", "become",
        "becomes", "became", "not", "very", "too", "also", "just", "only",
        "even", "still", "already", "always", "never", "often", "sometimes",
        "usually", "well", "i", "you", "he", "she", "it", "we", "they", "me",
        "him", "us", "them", "who", "which", "what", "whose", "whom",
    }
)

# Words whose meaning is relational enough that a same-class swap changes the
# claim ("significant" -> "large" turns a statistical statement into a size
# statement). These are never rewritten, whatever a dataset says.
MEANING_CRITICAL = frozenset(
    {
        "significant", "significantly", "essential", "vital", "crucial",
        "pivotal", "critical", "fundamental", "necessary", "sufficient",
        "may", "might", "could", "would", "should", "must", "not", "no",
        "none", "never", "always", "all", "every", "each", "some", "most",
        "less", "least", "more", "fewer", "only", "approximately", "about",
        "roughly", "nearly", "almost", "at least", "at most", "up to",
    }
)
