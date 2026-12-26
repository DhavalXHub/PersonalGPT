"""What the person types about memory, read by the app itself, never by the model.

The person's own words decide what is stored, and the stored text is what they typed: the model
neither words a memory nor decides that one is kept. A model's suggestion still waits for approval
(`assistant/memory.py`).

- save: "Remember that …", "Save this to memory: …", "… , remember that", "Can you remember that …?",
  and the same in Hindi, Gujarati and Hinglish ("याद रखना कि …", "… યાદ રાખજે", "… yaad rakhna").
- save_previous: "Remember that" or "Save it to memory" on its own: the person's previous message.
- list: "What do you remember about me?", "Show my memories", "मेरे बारे में क्या याद है?".
- forget: "Forget my plot number", "Delete the memory about Pepper": the matching memories are
  offered with a Delete button, and nothing is deleted until the person chooses one.
- forget_previous: "Forget that" on its own, right after a memory was saved.

Not instructions, so the model answers: questions ("Remember when we went to Lisbon?", "Can you
remember things for me?"); things said in passing ("Don't forget your umbrella", "We went to Goa,
remember", "Remember to water the beans"); a fact with a request after it ("Remember, I'm vegetarian,
so suggest a recipe"); a refusal ("My PIN is 1234, do not save this to memory", decision 52); and pasted
text of 100 characters or more, which is sent apart from the typed message. An instruction must start
the message, or end a single paragraph the person typed with no question in it.

Every pattern runs in time linear in the message: endings are found from the end in code, not by a
pattern that tries every split (round 8, audit 8.16).
"""

import re
from dataclasses import dataclass
from typing import Literal

MAX_MEMORY = 500
MAX_INSTRUCTION = 2 * MAX_MEMORY
_BLANK_LINE = re.compile(r"\n[^\S\n]*\n")

Kind = Literal["save", "save_previous", "list", "forget", "forget_previous"]


@dataclass(frozen=True)
class Command:
    kind: Kind
    text: str = ""  # the fact to save, or the words that pick a memory to forget


_FLAGS = re.IGNORECASE | re.DOTALL
_POLITE_WORDS = frozenset({"please", "pls", "kindly", "ok", "okay", "hey", "so", "and", "also", "now"})
_POLITE = r"(?:(?:please|pls|kindly|ok|okay|hey|so|and|also|now)[\s,]+)*"
_ASK = r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)"
_IT = r"(?:(?:this|that|it|these|those)\s+)?"
_MEMORY = r"(?:(?:your|my|the)\s+)?memory"
_TO_MEMORY = (
    rf"(?:save|store|add|put|keep|write|commit)\s+{_IT}(?:as\s+a\s+memory|(?:to|in|into|on)\s+{_MEMORY})"
)
# "Don't forget" and "never forget" start an instruction only before "that" or ":" ("Don't forget that
# my bike lock is on the red bike"): "Don't forget to buy milk" and "Don't forget your umbrella" are not.
_FORGET_NOT = r"(?:don'?t|do\s+not|never)\s+forget"
_REMEMBER = rf"(?:remember|memori[sz]e|keep\s+in\s+mind|{_FORGET_NOT})"
_PRONOUN = r"(?:this|that|it|these|those|the\s+above)"
# Facts that are not facts: "Remember when…", "remember what I said", "Remember me to Ruth", and
# "Remember to water the beans", a reminder rather than something to know.
NOT_AN_INSTRUCTION = re.compile(r"^(when|what|how|who|where|why|if|whether|the time|me|to)\b", re.IGNORECASE)
# A request after the fact means the person wants an answer: "Remember, I'm vegetarian, so suggest a
# recipe for dinner" is answered by the model, which may offer the fact for approval.
_REQUEST_IN_FACT = re.compile(
    r"(?:^|[\s,;.])(?:so|and|then|but|also)\s+(?:please\s+)?(?:can|could|would|will|suggest|tell|give|"
    r"write|make|find|show|recommend|help|plan|list|explain|create|draft|translate|summari[sz]e|cook|"
    r"what|how|which|where|when|who|why)\b",
    re.IGNORECASE,
)
# A message that asks for something rather than stating a fact (for "Remember that" on its own).
_REQUEST = re.compile(
    rf"^\s*{_POLITE}(?:(?:can|could|would|will)\s+you\b|i\s+(?:want|need|would\s+like)\s+you\s+to\b|"
    r"(?:summari[sz]e|translate|write|draft|rewrite|explain|tell|give|make|find|search|read|compare|"
    r"create|add|delete|remove|calculate|convert|describe|suggest|recommend|generate|define|remind|"
    r"shorten|proofread|correct|improve|send|show|list|check|help|plan|answer|open|look)\b)",
    _FLAGS,
)
# Words that say "no" to the instruction they stand next to.
# fmt: off
_NEGATIONS = frozenset({
    "not", "never", "no", "dont",
    "मत", "नहीं", "नही", "ना", "मना", "ન", "ના", "નહીં", "નહિ", "મત",
    "mat", "na", "nahi", "nahin", "nai",
})
# fmt: on

_LEADING = re.compile(
    rf"^\s*{_POLITE}(?P<ask>{_ASK})?(?P<verb>{_TO_MEMORY}|{_REMEMBER})\b(?P<rest>.*)$", _FLAGS
)
_REST = re.compile(
    r"^[\s,:;\-\u2013\u2014]*(?P<that>that\b|the\s+following\b|this\s*:|:)?[\s,:;\-\u2013\u2014]*(?P<fact>.*)$",
    _FLAGS,
)
# Words that only point at something said before ("remember this please"). Checked word by word: as a
# pattern, a long run of spaces made it backtrack for seconds.
# fmt: off
_POINTERS = frozenset({
    "this", "that", "it", "these", "those", "the", "above", "for", "me", "please",
    "यह", "ये", "इसे", "इसको", "उसे", "वो", "वह", "આ", "એ", "આને", "તે",
    "ye", "yeh", "ise", "isko", "use", "wo",
})
# fmt: on
# "My locker is 52, remember that." The verb ends the message. "Remember" needs a word that points
# ("that", "this") or "please" ("I prefer metric units. Please remember."): "We went to Goa, remember"
# is said in passing. A phrase that names memory may follow a plain space ("My locker is 52 save this to
# memory"); any other needs punctuation or "please" before it, so "I'll remember that" is not one.
_TRAILING_VERB = re.compile(
    rf"(?P<verb>(?P<bare>remember|memori[sz]e)(?P<pointer>\s+{_PRONOUN})?|keep\s+(?:this|that|it)\s+in\s+mind"
    rf"|don'?t\s+forget\s+{_PRONOUN}|(?P<names>{_TO_MEMORY}|(?:save|store|add|put)\s+(?:to|in|into)\s+{_MEMORY}))"
    r"(?:\s+(?:please|for\s+me|for\s+later))*[\s.!)]*",
    re.IGNORECASE,
)
_TRAILING_START = re.compile(
    r"(?<![\w'])(?:remember|memori[sz]e|keep|don'?t|save|store|add|put|write|commit)\b", re.IGNORECASE
)
_SEPARATORS = ",;:.!-\u2013\u2014("

# Hindi, Gujarati and Hinglish put the verb last: "मेरा लॉकर 52 है, याद रखना". The phrase is specific,
# so a space before it is enough. No \b: Python does not count Indic vowel signs as word characters.
_HI = r"याद\s+(?:रखना|रखो|रखिए|रखिये|रखें|रख\s+लो|रख\s+लेना|रख\s+लीजिए|रख\s+लीजिये|कर\s+लो|कर\s+लेना)"
_GU = r"યાદ\s+(?:રાખજે|રાખજો|રાખો|રાખ|રાખી\s+લે|રાખી\s+લો|રાખી\s+લેજે|રાખી\s+લેજો)"
_HINGLISH = r"yaad\s+(?:rakhna|rakho|rakh\s+lo|rakh\s+lena|rakhiye|rakhiyega|kar\s+lo|kar\s+lena)"
_INDIC = rf"(?:{_HI}|{_GU}|{_HINGLISH})"
_INDIC_THAT = r"(?:कि|की|કે|ki|ke)"
_INDIC_THIS = r"(?:यह|ये|इसे|इसको|इस\s+बात\s+को|ये\s+बात|આ|એ|આને|આ\s+વાત|ye|yeh|ise|isko|ye\s+baat)"
_INDIC_LEADING = re.compile(rf"^\s*{_INDIC}(?:\s+{_INDIC_THAT})?[\s,:;।]+(?P<fact>.+)$", _FLAGS)
_INDIC_TRAILING_VERB = re.compile(rf"{_INDIC}[\s.।!]*", re.IGNORECASE)
_INDIC_START = re.compile(r"याद|યાદ|(?<![\w])yaad\b", re.IGNORECASE)
_INDIC_THIS_END = re.compile(rf"(?:^|\s){_INDIC_THIS}\s*$", re.IGNORECASE)
_INDIC_ONLY = re.compile(rf"^\s*(?:{_INDIC_THIS}\s+)?{_INDIC}[\s.।!]*$", _FLAGS)

_ABOUT_ME = r"(?:\s+(?:about|of)\s+me)?"
_LIST = re.compile(
    rf"^\s*{_POLITE}(?:"
    rf"what\s+(?:do|did)\s+you\s+(?:remember|have\s+(?:saved|stored|remembered)){_ABOUT_ME}"
    r"|what\s+(?:do|did)\s+you\s+know\s+(?:about|of)\s+me"
    rf"|what\s+(?:have|did)\s+you\s+(?:saved|stored|remembered|save|store|remember){_ABOUT_ME}"
    rf"|what(?:'s|\s+is|\s+do\s+you\s+have)\s+in\s+{_MEMORY}"
    rf"|what\s+memories\s+do\s+you\s+have{_ABOUT_ME}"
    rf"|(?:(?:can|could)\s+you\s+)?(?:show|list|tell)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:my|your|the)\s+(?:saved\s+)?memories{_ABOUT_ME}"
    rf"|(?:तुम्हें|तुमको|आपको)?\s*मेरे\s+बारे\s+में\s+(?:तुम्हें\s+|आपको\s+)?क्या\s+(?:याद\s+है|पता\s+है)"
    rf"|(?:તને|તમને)?\s*મારા\s+(?:વિશે|વિષે)\s+(?:તને\s+|તમને\s+)?શું\s+(?:યાદ\s+છે|ખબર\s+છે)"
    rf"|(?:tumhe|tumhein|aapko)?\s*mere\s+(?:baare|bare)\s+(?:mein|me|main)\s+kya\s+(?:yaad|pata)\s+hai"
    r")\s*[?.!।]*\s*$",
    _FLAGS,
)

_FORGET_ALL = re.compile(
    rf"^\s*{_POLITE}{_ASK}?(?:forget|delete|remove|erase|clear)\s+(?:everything|all\s+(?:of\s+)?(?:my\s+|your\s+|the\s+)?memories|(?:my|your|the)\s+(?:whole\s+|entire\s+)?memory)"
    r"(?:\s+(?:about|of)\s+me)?\s*[.!?]*\s*$",
    _FLAGS,
)
# "Forget my plot number", "Delete the memory about my bike", "remove Pepper's allergy from memory". A
# bare "remove …" counts only when it ends "from memory": "Remove the memory card from my camera" is not
# one. What follows the verb is taken whole and trimmed in code.
_FORGET = re.compile(
    rf"^\s*{_POLITE}(?P<ask>{_ASK})?(?:"
    r"(?P<forget>forget)\s+(?:about\s+|that\s+)?"
    r"|(?:delete|remove|erase|drop)\s+(?:the\s+|my\s+)?(?:memory|memories|fact)(?:\s+(?:about|that|of|saying)\s+|\s*:\s*)"
    r"|(?P<bare>delete|remove|erase|drop)\s+"
    r")(?P<rest>.+)$",
    _FLAGS,
)
_FROM_MEMORY_END = re.compile(rf"\s+(?:from|in)\s+{_MEMORY}$", re.IGNORECASE)
# A question or a second request after Forget: "Forget it, what is 2+2?", "Forget the last thing I said
# and tell me about Paris". The model answers those.
_MORE_THAN_FORGET = re.compile(
    r"\?|[,;]\s*(?:what|how|who|where|why|when|which|can|could|would|will|is|are|do|does|tell|and|but)\b"
    r"|\b(?:and|then)\s+(?:then\s+)?(?:tell|show|give|write|explain|what|how|help|make|find|answer|say)\b",
    re.IGNORECASE,
)
_INDIC_FORGET_END = re.compile(
    r"(?:भूल\s+(?:जाओ|जाना|जाइए|जाइये|जा)|ભૂલી\s+(?:જા|જાઓ|જજે|જજો)|bhool\s+(?:jao|jana|jaiye|ja))[\s.।!]*$",
    re.IGNORECASE,
)
_WORD = re.compile(r"\w")


def _clean(fact: str) -> str:
    return " ".join(fact.split()).removesuffix(".").removesuffix("।").strip()  # checked for length when kept


def _only_pointers(text: str) -> bool:
    """Whether the text holds nothing but words that point back ("this", "that", "it"), or nothing."""
    return all(word.strip(".!,").lower() in _POINTERS for word in text.split())


def _is_fact(fact: str) -> bool:
    return (
        _WORD.search(fact) is not None  # "Remember that .." or an invisible character is not a fact
        and NOT_AN_INSTRUCTION.match(fact) is None
        and not _only_pointers(fact)
        and _REQUEST_IN_FACT.search(fact) is None
    )


def _says_no(text: str) -> bool:
    """Whether the clause right before an instruction at the end holds a word that says no ("do not",
    "मत", "ना"): "My PIN is 1234, do not save this to memory" is a refusal. A clause ends at punctuation,
    so "I don't eat meat, remember that" is saved; with none, the whole message is that clause, and "I
    don't want you to save this to memory" stores nothing."""
    cut = max(text.rfind(mark) for mark in _SEPARATORS + "?।")
    for word in text[cut + 1 :].split():
        word = word.strip(",:-()\"'").lower()
        if word in _NEGATIONS or word.endswith(("n't", "n\u2019t")):
            return True
    return False


def is_request(text: str) -> bool:
    """Whether the message asks for something ("Summarise this", "Can you…") rather than stating a fact."""
    return _REQUEST.match(" ".join(text.split())) is not None


def _trailing(text: str) -> str | None:
    """The fact before an instruction that ends the message, or None. Candidates are tried from the last
    one, each with a pattern anchored at it, so no pattern tries every split of the message."""
    for start in reversed([m.start() for m in _TRAILING_START.finditer(text)]):
        verb = _TRAILING_VERB.fullmatch(text, start)
        if verb is None:
            continue
        words = text[:start].split()
        polite = []
        # Only a bare word is polite ("…, please remember"): "…pot now, remember that" keeps "now,".
        while words and words[-1].lower() in _POLITE_WORDS:
            polite.append(words.pop().lower())
        before = " ".join(words)
        if not (before.endswith(tuple(_SEPARATORS)) or "please" in polite or verb.group("names")):
            return None
        if verb.group("bare") and not verb.group("pointer") and "please" not in polite:
            return None  # "We went to Goa, remember" is said in passing
        if _says_no(before):
            return None
        return before.rstrip(" " + _SEPARATORS)
    return None


def _indic_trailing(text: str) -> str | None:
    for start in reversed([m.start() for m in _INDIC_START.finditer(text)]):
        if _INDIC_TRAILING_VERB.fullmatch(text, start) is None:
            continue
        before = text[:start]
        pointer = _INDIC_THIS_END.search(before)
        if pointer is not None:
            before = before[: pointer.start()]
        if _says_no(before):
            return None  # "मेरा पिन 1234 है, इसे मत याद रखना": "do not remember it"
        return before.rstrip(" ,;:.।!-\u2013\u2014")
    return None


def _save(text: str, paragraphs: bool) -> Command | None:
    question = text.rstrip().endswith("?")
    lead = _LEADING.match(text)
    if lead is not None:
        rest = _REST.match(lead.group("rest"))
        assert rest is not None  # every part of it is optional
        fact = rest.group("fact").strip()
        verb = lead.group("verb")
        names_memory = re.match(_TO_MEMORY, verb, re.IGNORECASE) is not None
        if re.match(_FORGET_NOT, verb, re.IGNORECASE) and not rest.group("that"):
            return None  # "Don't forget to buy milk", "Please don't forget my birthday"
        if not fact or _only_pointers(fact):
            # "Remember that", "remember this", "save it to memory": the previous message. A bare
            # "remember" or "don't forget" points at nothing.
            pointed = (
                names_memory or bool(fact) or (rest.group("that") or "").lower().startswith(("that", "this"))
            )
            return Command("save_previous") if pointed and not question else None
        # "Can you remember that X?" asks for something; "Remember when…?" and "Can you remember things
        # for me?" do not. A question counts only when it asks and says "that", ":" or names memory.
        if question and not (lead.group("ask") and (rest.group("that") or names_memory)):
            return None
        fact = fact.removesuffix("?").strip() if question else fact
        return Command("save", _clean(fact)) if _is_fact(fact) else None
    if question or paragraphs:  # a trailing instruction ends one typed paragraph
        return None
    fact = _trailing(text)
    if fact is not None and len(fact.split()) >= 2 and _is_fact(fact):
        return Command("save", _clean(fact))
    return None


def _save_indic(text: str, paragraphs: bool) -> Command | None:
    if text.rstrip().endswith("?"):
        return None
    if _INDIC_ONLY.match(text):
        return Command("save_previous")
    if paragraphs:
        return None
    lead = _INDIC_LEADING.match(text)
    fact = lead.group("fact").strip(" ,;:-\u2013\u2014") if lead is not None else _indic_trailing(text)
    # "हाँ, याद रखना" ("yes, remember") holds no fact
    if fact is not None and len(fact.split()) >= 2 and _WORD.search(fact) is not None:
        return Command("save", _clean(fact))
    return None


def _forget(text: str) -> Command | None:
    if _FORGET_ALL.match(text):
        return Command("forget", "")
    match = _FORGET.match(text)
    if match is not None:
        what = match.group("rest").strip().rstrip(".!")
        if what.endswith("?") and match.group("ask"):
            what = what[:-1].rstrip()  # "Can you forget my sister's birthday?"
        if match.group("bare"):
            ended = _FROM_MEMORY_END.search(what)
            if ended is None:
                return None  # "delete the file report.docx", "Remove the memory card from my camera"
            what = what[: ended.start()]
        elif match.group("forget"):
            ended = _FROM_MEMORY_END.search(what)
            what = what[: ended.start()] if ended is not None else what
        if _MORE_THAN_FORGET.search(what):
            return None
    else:
        ended = _INDIC_FORGET_END.search(text)
        if ended is None or ended.start() == 0:
            return None
        what = text[: ended.start()].rstrip(" ,")
    what = what.strip()
    if _only_pointers(what):
        return Command("forget_previous")  # "Forget it", "इसे भूल जाओ"
    return Command("forget", _clean(what)) if _WORD.search(what) else None


def parse(text: str) -> Command | None:
    """The memory instruction in a typed message, or None if it holds none."""
    # Longer messages are not instructions: a memory holds MAX_MEMORY characters.
    if not text.strip() or len(text) > MAX_INSTRUCTION:
        return None
    # Runs of white space become one space before any pattern runs: the patterns stay simple, and no
    # run of spaces can make them backtrack. A blank line, as pasted text has, is noted first.
    paragraphs = _BLANK_LINE.search(text.strip()) is not None
    flat = " ".join(text.split())
    if _LIST.match(flat):
        return Command("list")
    return _forget(flat) or _save(flat, paragraphs) or _save_indic(flat, paragraphs)
