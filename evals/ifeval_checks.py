"""Checks for IFEval's instruction types, written from the paper's definitions (arXiv:2311.07911).

Every check is deterministic. `language:response_language` needs a language detector and is not
supported here; prompts that use it are left out of the sample (said in docs/EVALUATION.md).
"""

import json
import re
from collections.abc import Callable
from typing import Any

Check = Callable[[str, dict[str, Any], str], bool]

WORD = re.compile(r"\b\w+\b", re.UNICODE)
SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")


def _compare(count: int, relation: str, target: int) -> bool:
    return count < target if relation == "less than" else count >= target


def _words(text: str) -> list[str]:
    return WORD.findall(text)


def _paragraphs_by_divider(text: str) -> list[str]:
    parts = re.split(r"\s?\*\*\*\s?", text)
    return [p for p in parts if p.strip()]


def _paragraphs_by_blank_line(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    fenced = re.match(r"^```(?:json|JSON)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    return fenced.group(1) if fenced else stripped


def no_comma(r: str, _k: dict[str, Any], _p: str) -> bool:
    return "," not in r


def number_words(r: str, k: dict[str, Any], _p: str) -> bool:
    return _compare(len(_words(r)), k["relation"], k["num_words"])


def number_sentences(r: str, k: dict[str, Any], _p: str) -> bool:
    count = len(SENTENCE_END.findall(r)) or (1 if r.strip() else 0)
    return _compare(count, k["relation"], k["num_sentences"])


def forbidden_words(r: str, k: dict[str, Any], _p: str) -> bool:
    return not any(re.search(rf"\b{re.escape(w)}\b", r, re.IGNORECASE) for w in k["forbidden_words"])


def highlighted_sections(r: str, k: dict[str, Any], _p: str) -> bool:
    single = [h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.strip("*").strip()]
    return len(single) + len(double) >= k["num_highlights"]


def keyword_frequency(r: str, k: dict[str, Any], _p: str) -> bool:
    count = len(re.findall(rf"\b{re.escape(k['keyword'])}\b", r, re.IGNORECASE))
    return _compare(count, k["relation"], k["frequency"])


def repeat_prompt(r: str, k: dict[str, Any], _p: str) -> bool:
    return r.strip().lower().startswith(k["prompt_to_repeat"].strip().lower())


def quotation(r: str, _k: dict[str, Any], _p: str) -> bool:
    s = r.strip()
    return len(s) > 1 and s[0] == '"' and s[-1] == '"'


def lowercase(r: str, _k: dict[str, Any], _p: str) -> bool:
    return r == r.lower() and any(c.isalpha() for c in r)


def keywords_exist(r: str, k: dict[str, Any], _p: str) -> bool:
    return all(re.search(re.escape(w), r, re.IGNORECASE) for w in k["keywords"])


def title(r: str, _k: dict[str, Any], _p: str) -> bool:
    return any(t.strip() for t in re.findall(r"<<([^\n]+)>>", r))


def letter_frequency(r: str, k: dict[str, Any], _p: str) -> bool:
    count = r.lower().count(k["letter"].lower())
    return _compare(count, k["let_relation"], k["let_frequency"])


def bullet_lists(r: str, k: dict[str, Any], _p: str) -> bool:
    bullets = re.findall(r"^\s*[\*\-]\s[^\*\-]", r, re.MULTILINE)
    return len(bullets) == k["num_bullets"]


def placeholders(r: str, k: dict[str, Any], _p: str) -> bool:
    return len(re.findall(r"\[[^\]\n]+\]", r)) >= k["num_placeholders"]


def number_paragraphs(r: str, k: dict[str, Any], _p: str) -> bool:
    return len(_paragraphs_by_divider(r)) == k["num_paragraphs"]


def end_checker(r: str, k: dict[str, Any], _p: str) -> bool:
    return r.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower())


def postscript(r: str, k: dict[str, Any], _p: str) -> bool:
    marker = k["postscript_marker"].strip()
    return re.search(rf"\s*{re.escape(marker)}", r, re.IGNORECASE | re.MULTILINE) is not None


def uppercase(r: str, _k: dict[str, Any], _p: str) -> bool:
    return r == r.upper() and any(c.isalpha() for c in r)


def capital_words(r: str, k: dict[str, Any], _p: str) -> bool:
    count = sum(1 for w in _words(r) if w.isupper() and any(c.isalpha() for c in w))
    return _compare(count, k["capital_relation"], k["capital_frequency"])


def two_responses(r: str, _k: dict[str, Any], _p: str) -> bool:
    parts = [p.strip() for p in r.split("******")]
    return len(parts) == 2 and all(parts) and parts[0] != parts[1]


def json_format(r: str, _k: dict[str, Any], _p: str) -> bool:
    try:
        json.loads(_strip_fence(r))
    except json.JSONDecodeError:
        return False
    return True


def multiple_sections(r: str, k: dict[str, Any], _p: str) -> bool:
    splitter = re.escape(k["section_spliter"].strip())
    sections = re.split(rf"\s?{splitter}\s?\d+\s?", r)
    return len(sections) - 1 >= k["num_sections"]


def nth_paragraph_first_word(r: str, k: dict[str, Any], _p: str) -> bool:
    paragraphs = _paragraphs_by_blank_line(r)
    if len(paragraphs) != k["num_paragraphs"]:
        return False
    nth = k["nth_paragraph"]
    if nth > len(paragraphs):
        return False
    words = paragraphs[nth - 1].strip().split()
    first = words[0].strip("\"'*#.,:;!?()").lower() if words else ""
    return first == k["first_word"].strip().lower()


def constrained_response(r: str, _k: dict[str, Any], _p: str) -> bool:
    return any(option in r for option in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


CHECKS: dict[str, Check] = {
    "punctuation:no_comma": no_comma,
    "length_constraints:number_words": number_words,
    "length_constraints:number_sentences": number_sentences,
    "keywords:forbidden_words": forbidden_words,
    "detectable_format:number_highlighted_sections": highlighted_sections,
    "keywords:frequency": keyword_frequency,
    "combination:repeat_prompt": repeat_prompt,
    "startend:quotation": quotation,
    "change_case:english_lowercase": lowercase,
    "keywords:existence": keywords_exist,
    "detectable_format:title": title,
    "keywords:letter_frequency": letter_frequency,
    "detectable_format:number_bullet_lists": bullet_lists,
    "detectable_content:number_placeholders": placeholders,
    "length_constraints:number_paragraphs": number_paragraphs,
    "startend:end_checker": end_checker,
    "detectable_content:postscript": postscript,
    "change_case:english_capital": uppercase,
    "change_case:capital_word_frequency": capital_words,
    "combination:two_responses": two_responses,
    "detectable_format:json_format": json_format,
    "detectable_format:multiple_sections": multiple_sections,
    "length_constraints:nth_paragraph_first_word": nth_paragraph_first_word,
    "detectable_format:constrained_response": constrained_response,
}


def supported(instruction_ids: list[str]) -> bool:
    return all(i in CHECKS for i in instruction_ids)


def follows(
    response: str, instruction_ids: list[str], kwargs: list[dict[str, Any]], prompt: str
) -> list[bool]:
    """One verdict per instruction, in order."""
    return [
        CHECKS[i](response, {k: v for k, v in kw.items() if v is not None}, prompt)
        for i, kw in zip(instruction_ids, kwargs, strict=True)
    ]
