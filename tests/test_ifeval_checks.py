"""Each IFEval check accepts a response that follows the rule and rejects one that does not."""

import pytest

from evals.ifeval_checks import CHECKS, follows, supported

CASES = [
    ("punctuation:no_comma", {}, "No commas here.", "One, two."),
    ("length_constraints:number_words", {"relation": "at least", "num_words": 3}, "one two three", "one two"),
    (
        "length_constraints:number_words",
        {"relation": "less than", "num_words": 3},
        "one two",
        "one two three",
    ),
    (
        "length_constraints:number_sentences",
        {"relation": "less than", "num_sentences": 2},
        "Just one.",
        "One. Two.",
    ),
    ("keywords:forbidden_words", {"forbidden_words": ["kettle"]}, "A copper pot.", "A copper Kettle."),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*a* and *b*", "*a* only"),
    (
        "keywords:frequency",
        {"keyword": "bean", "frequency": 2, "relation": "at least"},
        "bean and Bean",
        "bean",
    ),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi"}, "Say hi. Hi!", "Hi!"),
    ("startend:quotation", {}, '"Quoted."', "Not quoted."),
    ("change_case:english_lowercase", {}, "all lower", "Not lower"),
    ("keywords:existence", {"keywords": ["fence", "beans"]}, "Beans by the fence", "Beans only"),
    ("detectable_format:title", {}, "<<Garden notes>>\nText", "Garden notes\nText"),
    (
        "keywords:letter_frequency",
        {"letter": "z", "let_frequency": 2, "let_relation": "at least"},
        "zz top",
        "z top",
    ),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n* two", "* one"),
    ("detectable_content:number_placeholders", {"num_placeholders": 1}, "Dear [name],", "Dear friend,"),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "First.\n***\nSecond.", "Only one."),
    (
        "startend:end_checker",
        {"end_phrase": "Is there anything else?"},
        "Done. Is there anything else?",
        "Done.",
    ),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hi.\nP.S. Bye", "Hi."),
    ("change_case:english_capital", {}, "ALL CAPS", "Not caps"),
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "at least"},
        "BIG and LOUD",
        "BIG only",
    ),
    ("combination:two_responses", {}, "First answer.\n******\nSecond answer.", "Only one answer."),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{a: 1}"),
    (
        "detectable_format:multiple_sections",
        {"section_spliter": "SECTION", "num_sections": 2},
        "SECTION 1\na\nSECTION 2\nb",
        "SECTION 1\na",
    ),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
        "First.\n\nThen more.",
        "First.\n\nAfter.",
    ),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "Yes."),
]


@pytest.mark.parametrize(("instruction", "kwargs", "good", "bad"), CASES)
def test_check_accepts_and_rejects(instruction: str, kwargs: dict[str, object], good: str, bad: str) -> None:
    check = CHECKS[instruction]
    assert check(good, kwargs, "")
    assert not check(bad, kwargs, "")


def test_every_check_has_a_case() -> None:
    assert {c[0] for c in CASES} == set(CHECKS)


def test_unsupported_instructions_are_reported() -> None:
    assert not supported(["language:response_language"])
    assert follows("lower", ["change_case:english_lowercase"], [{}], "") == [True]
