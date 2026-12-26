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

Questions ("Remember when we went to Lisbon?", "Do you remember my plot?", "Can you remember things
for me?") are not instructions. Text pasted into a message is never read as one: an instruction must
start the message, or end a single paragraph the person typed with no question in it.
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
_POLITE = r"(?:(?:please|pls|kindly|ok|okay|hey|so|and|also|now)[\s,]+)*"
_ASK = r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)"
_IT = r"(?:(?:this|that|it|these|those)\s+)?"
_MEMORY = r"(?:(?:your|my|the)\s+)?memory"
_TO_MEMORY = (
    rf"(?:save|store|add|put|keep|write|commit)\s+{_IT}(?:as\s+a\s+memory|(?:to|in|into|on)\s+{_MEMORY})"
)
_REMEMBER = r"(?:remember|memori[sz]e|keep\s+in\s+mind|don'?t\s+forget|do\s+not\s+forget|never\s+forget)"
_PRONOUN = r"(?:this|that|it|these|those|the\s+above)"
# Facts that are not facts: "Remember when…", "remember what I said", "Remember me to Ruth".
NOT_AN_INSTRUCTION = re.compile(r"^(when|what|how|who|where|why|if|whether|the time|me)\b", re.IGNORECASE)

_LEADING = re.compile(
    rf"^\s*{_POLITE}(?P<ask>{_ASK})?(?P<verb>{_TO_MEMORY}|{_REMEMBER})\b(?P<rest>.*)$", _FLAGS
)
_REST = re.compile(
    r"^[\s,:;\-\u2013\u2014]*(?P<that>that\b|the\s+following\b|this\s*:|:)?[\s,:;\-\u2013\u2014]*(?P<fact>.*)$",
    _FLAGS,
)
# Words that only point at something said before ("remember this please"). Checked word by word: as a
# pattern, a long run of spaces made it backtrack for seconds.
_POINTERS = frozenset({"this", "that", "it", "these", "those", "the", "above", "for", "me", "please"})
# "My locker is 52, remember that." The bare verb needs punctuation (or "please") before it, so "I can
# never remember" is not an instruction; a phrase naming memory may follow a space.
_TRAILING_VERB = (
    rf"(?:{_REMEMBER}|keep\s+{_IT}in\s+mind|don'?t\s+forget\s+{_PRONOUN}|{_TO_MEMORY}"
    rf"|(?:save|store|add|put)\s+(?:to|in|into)\s+{_MEMORY})"
)
_TAIL = rf"(?:\s+{_PRONOUN})?(?:\s+(?:please|for\s+me|for\s+later))*[\s.!)]*$"
_TRAILING = re.compile(
    rf"^(?P<fact>.+?)(?:[\s]*[,;:.!\-\u2013\u2014(]+\s*{_POLITE}|\s+please\s+|\s+(?=(?:{_TO_MEMORY})))"
    rf"{_TRAILING_VERB}{_TAIL}",
    _FLAGS,
)

# Hindi, Gujarati and Hinglish put the verb last: "मेरा लॉकर 52 है, याद रखना". The phrase is specific,
# so a space before it is enough. No \b: Python does not count Indic vowel signs as word characters.
_HI = r"याद\s+(?:रखना|रखो|रखिए|रखिये|रखें|रख\s+लो|रख\s+लेना|रख\s+लीजिए|रख\s+लीजिये|कर\s+लो|कर\s+लेना)"
_GU = r"યાદ\s+(?:રાખજે|રાખજો|રાખો|રાખ|રાખી\s+લે|રાખી\s+લો|રાખી\s+લેજે|રાખી\s+લેજો)"
_HINGLISH = r"yaad\s+(?:rakhna|rakho|rakh\s+lo|rakh\s+lena|rakhiye|rakhiyega|kar\s+lo|kar\s+lena)"
_INDIC = rf"(?:{_HI}|{_GU}|{_HINGLISH})"
_INDIC_THAT = r"(?:कि|की|કે|ki|ke)"
_INDIC_THIS = r"(?:यह|ये|इसे|इसको|इस\s+बात\s+को|ये\s+बात|આ|એ|આને|આ\s+વાત|ye|yeh|ise|isko|ye\s+baat)"
_INDIC_LEADING = re.compile(rf"^\s*{_INDIC}(?:\s+{_INDIC_THAT})?[\s,:;।]+(?P<fact>.+)$", _FLAGS)
_INDIC_TRAILING = re.compile(
    rf"^(?P<fact>.+?)[\s,;:.।!\-\u2013\u2014]+(?:{_INDIC_THIS}\s+)?{_INDIC}[\s.।!]*$", _FLAGS
)
_INDIC_ONLY = re.compile(rf"^\s*(?:{_INDIC_THIS}\s+)?{_INDIC}[\s.।!]*$", _FLAGS)

_ABOUT_ME = r"(?:\s+(?:about|of)\s+me)?"
_LIST = re.compile(
    rf"^\s*{_POLITE}(?:"
    rf"what\s+(?:do|did)\s+you\s+(?:remember|know|have\s+(?:saved|stored|remembered)){_ABOUT_ME}"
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
_FORGET = re.compile(
    rf"^\s*{_POLITE}{_ASK}?(?:"
    rf"forget\s+(?:about\s+|that\s+)?(?P<a>.+?)(?:\s+(?:from|in)\s+{_MEMORY})?"
    rf"|(?:delete|remove|erase|drop)\s+(?:the\s+|my\s+)?(?:memory|memories|fact)\s+(?:about\s+|that\s+|of\s+|saying\s+)?(?P<b>.+?)"
    rf"|(?:delete|remove|erase|drop)\s+(?P<c>.+?)\s+from\s+{_MEMORY}"
    r")\s*[.!]*\s*$",
    _FLAGS,
)
_INDIC_FORGET = re.compile(
    r"^(?P<a>.+?)[\s,]+(?:भूल\s+(?:जाओ|जाना|जाइए|जाइये|जा)|ભૂલી\s+(?:જા|જાઓ|જજે|જજો)|bhool\s+(?:jao|jana|jaiye|ja))[\s.।!]*$",
    _FLAGS,
)


def _clean(fact: str) -> str:
    return " ".join(fact.split()).removesuffix(".").removesuffix("।").strip()  # checked for length when kept


def _only_pointers(text: str) -> bool:
    """Whether the text holds nothing but words that point back ("this", "that", "it"), or nothing."""
    return all(word.strip(".!,").lower() in _POINTERS for word in text.split())


def _is_fact(fact: str) -> bool:
    return bool(fact) and NOT_AN_INSTRUCTION.match(fact) is None and not _only_pointers(fact)


def _save(text: str, paragraphs: bool) -> Command | None:
    question = text.rstrip().endswith("?")
    lead = _LEADING.match(text)
    if lead is not None:
        rest = _REST.match(lead.group("rest"))
        assert rest is not None  # every part of it is optional
        fact = rest.group("fact").strip()
        names_memory = re.match(_TO_MEMORY, lead.group("verb"), re.IGNORECASE) is not None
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
    trail = _TRAILING.match(text)
    if trail is not None:
        fact = trail.group("fact").strip(" ,;:-\u2013\u2014(")
        if len(fact.split()) >= 2 and _is_fact(fact):
            return Command("save", _clean(fact))
    return None


def _save_indic(text: str, paragraphs: bool) -> Command | None:
    if text.rstrip().endswith("?"):
        return None
    if _INDIC_ONLY.match(text):
        return Command("save_previous")
    for pattern in (_INDIC_LEADING, _INDIC_TRAILING):
        match = pattern.match(text)
        if match is not None and not paragraphs:
            fact = match.group("fact").strip(" ,;:-\u2013\u2014")
            if len(fact.split()) >= 2:  # "हाँ, याद रखना" ("yes, remember") holds no fact
                return Command("save", _clean(fact))
    return None


def _forget(text: str) -> Command | None:
    if _FORGET_ALL.match(text):
        return Command("forget", "")
    match = _FORGET.match(text) or _INDIC_FORGET.match(text)
    if match is None:
        return None
    what = next(g for g in match.groups() if g is not None).strip()
    if _only_pointers(what):
        return Command("forget_previous")
    return Command("forget", _clean(what))


def parse(text: str) -> Command | None:
    """The memory instruction in a typed message, or None if it holds none."""
    # Longer messages are not instructions: a memory holds MAX_MEMORY characters, and the trailing
    # patterns take time that grows with the square of the length.
    if not text.strip() or len(text) > MAX_INSTRUCTION:
        return None
    # Runs of white space become one space before any pattern runs: the patterns stay simple, and no
    # run of spaces can make them backtrack. A blank line, as pasted text has, is noted first.
    paragraphs = _BLANK_LINE.search(text.strip()) is not None
    flat = " ".join(text.split())
    if _LIST.match(flat):
        return Command("list")
    return _forget(flat) or _save(flat, paragraphs) or _save_indic(flat, paragraphs)
