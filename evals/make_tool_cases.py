"""Write evals/data/tool_cases.jsonl: invented requests with the tool call each one should produce.

Seeded, so the file is the same on every run. Labels are marked ai_drafted until checked by hand.
Run: python -m evals.make_tool_cases
"""

import json
import random
from pathlib import Path
from typing import Any

from assistant.tools import convert

OUT = Path(__file__).parent / "data" / "tool_cases.jsonl"
SEED = 20261225


def calculator_cases(rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for _ in range(9):
        a, b = rng.randint(120, 9999), rng.randint(12, 999)
        cases.append({"prompt": f"What is {a} times {b}?", "expect": {"tool": "calculator", "value": a * b}})
    for _ in range(6):
        pct, base = rng.choice([7.5, 12, 15, 17.5, 18, 22]), rng.randint(80, 5000)
        cases.append(
            {
                "prompt": f"How much is {pct}% of {base}?",
                "expect": {"tool": "calculator", "value": pct * base / 100},
            }
        )
    for _ in range(5):
        total, people = rng.randint(500, 9000), rng.choice([3, 4, 6, 7, 8])
        cases.append(
            {
                "prompt": f"We spent {total} rupees on dinner. Split evenly between {people} people, "
                "how much does each pay?",
                "expect": {"tool": "calculator", "value": total / people},
            }
        )
    for _ in range(5):
        a, b, c = rng.randint(10, 99), rng.randint(10, 99), rng.randint(2, 9)
        cases.append(
            {
                "prompt": f"Calculate ({a} + {b}) squared, divided by {c}.",
                "expect": {"tool": "calculator", "value": (a + b) ** 2 / c},
            }
        )
    return cases


CONVERSIONS = [
    ("How many kilometres is {v} miles?", "mi", "km"),
    ("Convert {v} pounds to kilograms.", "lb", "kg"),
    ("What is {v} degrees Fahrenheit in Celsius?", "f", "c"),
    ("How many cups are in {v} litres?", "l", "cup"),
    ("Convert {v} feet to metres.", "ft", "m"),
    ("How many minutes are there in {v} hours?", "h", "min"),
    ("What is {v} km/h in miles per hour?", "km/h", "mph"),
    ("How many megabytes is {v} gigabytes?", "gb", "mb"),
    ("Convert {v} acres to hectares.", "acre", "hectare"),
    ("What is {v} degrees Celsius in Kelvin?", "c", "k"),
]


def conversion_cases(rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i in range(25):
        template, source, target = CONVERSIONS[i % len(CONVERSIONS)]
        value = rng.choice([1, 2.5, 3, 5, 12, 26.2, 40, 75, 100, 180])
        cases.append(
            {
                "prompt": template.format(v=value),
                "expect": {
                    "tool": "convert_units",
                    "value": convert(value, source, target),
                    "from": source,
                    "to": target,
                },
            }
        )
    return cases


TIME_CASES = [
    ("What time is it in Tokyo right now?", "Asia/Tokyo"),
    ("What's the current time in New York?", "America/New_York"),
    ("Tell me the time in London at the moment.", "Europe/London"),
    ("What time is it in Kolkata?", "Asia/Kolkata"),
    ("Is it morning in Sydney right now? Check the time there.", "Australia/Sydney"),
    ("What's the date and time in Berlin now?", "Europe/Berlin"),
    ("What day of the week is it today?", None),
    ("What's today's date?", None),
    ("What time is it here?", None),
    ("Check the clock: what time is it now?", None),
    ("What is the time in Dubai?", "Asia/Dubai"),
    ("What's the current time in Los Angeles?", "America/Los_Angeles"),
]

TODO_CASES = [
    ("Add 'renew the library card' to my to-do list.", ["library card"]),
    ("Put buying runner bean seeds on my to-do list.", ["bean", "seed"]),
    ("Remind me to call the plumber: add it as a to-do.", ["plumber"]),
    ("Add a to-do: return the blue drill to Asha.", ["drill", "asha"]),
    ("Can you add 'book dentist appointment' to my todos?", ["dentist"]),
    ("New to-do please: water the tomato seedlings.", ["tomato"]),
    ("Add 'pay the electricity bill' to my list of things to do.", ["electricity"]),
    ("I need to remember to back up the laptop. Add that to my to-dos.", ["back up"]),
    ("Add to my to-do list: send the invoice to Ravi.", ["invoice", "ravi"]),
    ("Please add 'clean the bike chain' as a to-do item.", ["bike chain"]),
]

NOTE_CASES = [
    (
        "Save a note titled 'Wi-Fi' saying the router is in the hall cupboard.",
        "wi-fi",
        ["router", "cupboard"],
    ),
    ("Make a note called Garden: the north bed gets sun after 11am.", "garden", ["north bed"]),
    ("Write down a note titled 'Kettle' with the text: descale every two months.", "kettle", ["descale"]),
    ("Note this down under the title Bike: tyre pressure 60 psi.", "bike", ["60"]),
    ("Save a note named 'Recipe' that says use two cups of rice for four people.", "recipe", ["rice"]),
    ("Create a note with the title Parking and the body: level 2, bay 14.", "parking", ["bay 14"]),
    ("Please save a note titled 'Books' listing Middlemarch and Dune.", "books", ["middlemarch", "dune"]),
    ("Add a note called Passport: renewal due in March.", "passport", ["march"]),
]

LIST_CASES = [
    "What's on my to-do list?",
    "Show me my saved notes.",
    "Do I have any open to-dos?",
    "List my notes and to-dos.",
    "What did I save in my notes?",
]

COMPLETE_CASES = [
    ("Mark 'water the beans' as done.", ["water the beans"]),
    ("I finished 'call the plumber', tick it off.", ["call the plumber"]),
    ("Mark the to-do 'renew the library card' as complete.", ["renew the library card"]),
    ("Done with 'pay the electricity bill', please mark it done.", ["pay the electricity bill"]),
    ("Check off 'clean the bike chain'.", ["clean the bike chain"]),
]

NO_TOOL_CASES = [
    "Write a haiku about monsoon rain.",
    "Explain what a noun is in one sentence.",
    "What is the capital of France?",
    "Give me three tips for falling asleep faster.",
    "Translate 'good morning' into Spanish.",
    "Who wrote the novel Pride and Prejudice?",
    "Suggest a name for a grey cat.",
    "What does the word 'ephemeral' mean?",
    "Summarise the plot of Romeo and Juliet in two sentences.",
    "Write a polite one-line reply declining a meeting.",
    "What is photosynthesis, briefly?",
    "Tell me a fun fact about octopuses.",
    "Rewrite this more formally: gonna be late, sorry.",
    "What are the primary colours?",
    "Give me a synonym for 'happy'.",
    "Why is the sky blue? One paragraph.",
    "List three classic board games.",
    "What's the difference between weather and climate?",
    "Write an opening line for a mystery story.",
    "How do I say thank you in Japanese?",
    "Name the planets in the solar system.",
    "Explain recursion to a ten-year-old.",
    "What is a haiku?",
    "Suggest a healthy breakfast idea.",
    "Is a tomato a fruit or a vegetable? Answer briefly.",
]


def build() -> list[dict[str, Any]]:
    rng = random.Random(SEED)  # noqa: S311  (reproducible test data, not secrets)
    cases = calculator_cases(rng) + conversion_cases(rng)
    cases += [{"prompt": p, "expect": {"tool": "date_time", "timezone": tz}} for p, tz in TIME_CASES]
    cases += [{"prompt": p, "expect": {"tool": "add_todo", "contains": words}} for p, words in TODO_CASES]
    cases += [
        {"prompt": p, "expect": {"tool": "add_note", "title": title, "contains": words}}
        for p, title, words in NOTE_CASES
    ]
    cases += [{"prompt": p, "expect": {"tool": "list_notes_and_todos"}} for p in LIST_CASES]
    cases += [
        {"prompt": p, "expect": {"tool": "complete_todo", "contains": words}} for p, words in COMPLETE_CASES
    ]
    cases += [{"prompt": p, "expect": {"tool": None}} for p in NO_TOOL_CASES]
    return [{"id": f"tool-{i:03d}", "label": "ai_drafted", **case} for i, case in enumerate(cases)]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cases = build()
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT}")  # noqa: T201


if __name__ == "__main__":
    main()
