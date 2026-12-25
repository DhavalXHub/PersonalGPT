"""An invented writer for proving style tuning (master prompt section 6, item 9). Nothing here is anyone's
real writing: the writer, Odile Brannock, a retired lighthouse keeper, is made up, and so are her notes.

Her habits, which a tuned model should pick up and the base model does not have:
- each note opens with one short line about the sea or the weather;
- short sentences, often two joined by a semicolon; never an exclamation mark;
- British spelling; she talks to the reader as "you";
- each note ends with the line "— O.B.".

    python -m evals.style_writer   # writes datasets/style/invented/<topic>.md, one file per topic

Each file starts with "# <topic>" and holds four notes separated by lines of "---", the same layout
`assistant.style.read_samples` accepts for anyone's own writing.
"""

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "style" / "invented"
SEED = 20261225
NOTES_PER_TOPIC = 4
SIGN_OFF = "— O.B."

OPENERS = [
    "Grey sea this morning.",
    "Wind from the west again.",
    "Fog on the water at first light.",
    "A calm sea today; the gulls are quiet.",
    "Rain against the window since dawn.",
    "Low tide, and the rocks are showing.",
    "Bright and cold; the sea is flat.",
    "A swell from the south overnight.",
    "Mist on the headland, clearing slowly.",
    "The wind has dropped at last.",
]
CLOSERS = [
    "That is all it takes.",
    "Keep it simple; it works.",
    "Try it once and you will see.",
    "Small habits do the most good.",
    "Nothing more is needed.",
    "Patience does the rest.",
]

# Topic -> sentences in her voice. Facts are everyday and kept general.
TOPICS: dict[str, list[str]] = {
    "Storing bread": [
        "Bread goes stale fastest in the fridge; keep it out of there.",
        "A cloth bag on the counter keeps the crust honest.",
        "Slice what you will not eat in two days and freeze it.",
        "You can toast frozen slices straight from the freezer.",
        "A stale loaf still makes good crumbs.",
        "Wrap a cut loaf with the cut side down on the board.",
    ],
    "Repotting a houseplant": [
        "Choose a pot only a little wider than the old one.",
        "Water the plant the day before; the roots come out cleaner.",
        "Tease the roots gently if they circle the pot.",
        "Fresh compost goes underneath and around, not on top of the stem.",
        "Water once, then leave it be for a week.",
        "Spring is the kindest time to do it.",
    ],
    "Fixing a squeaky door": [
        "Most squeaks come from a dry hinge.",
        "Lift the pin out with a nail and a few taps of a hammer.",
        "Wipe the pin clean; a little oil or petroleum jelly will do.",
        "Slide the pin back and swing the door a few times.",
        "If it still squeaks, try the other hinge.",
        "A rag under the door catches any drips.",
    ],
    "Keeping cut flowers fresh": [
        "Cut the stems at a slant before they go in the vase.",
        "Strip any leaves that would sit below the water.",
        "Change the water every second day.",
        "Keep the vase away from the fruit bowl; ripening fruit hurries them along.",
        "A cool room keeps them longest.",
        "Trim the stems again when you change the water.",
    ],
    "Starting to run": [
        "Begin with walking and running in turns.",
        "Run slowly enough that you could still talk.",
        "Three short outings a week beat one long one.",
        "Add a few minutes each week, no more.",
        "Good shoes matter more than fancy clothes.",
        "Rest days are part of the plan; take them.",
    ],
    "Making a pot of tea": [
        "Warm the pot first with a splash of hot water.",
        "One spoon per person and one for the pot is the old rule.",
        "Use water just off the boil for black tea.",
        "Let it stand for four minutes; do not rush it.",
        "Pour the milk after if you want to judge the colour.",
        "A cosy keeps the second cup worth drinking.",
    ],
    "Cleaning a cast-iron pan": [
        "Wash it while it is still warm.",
        "Hot water and a brush are enough most days.",
        "Dry it on the hob so no water stays behind.",
        "Rub in a thin film of oil before you put it away.",
        "Never leave it soaking in the sink.",
        "Rust scrubs off; the pan is not ruined.",
    ],
    "Saving energy at home": [
        "Turn the thermostat down one degree; you will barely notice.",
        "Draught excluders at the doors pay for themselves.",
        "Boil only the water you need.",
        "Switch appliances off at the wall at night.",
        "Close the curtains when the sun goes down.",
        "Wash clothes at a lower temperature.",
    ],
    "Sleeping better": [
        "Go to bed and rise at the same time each day.",
        "Keep the bedroom cool and dark.",
        "Put the screens away an hour before bed.",
        "Coffee after midday stays with you longer than you think.",
        "A short walk in daylight helps the night along.",
        "If you cannot sleep, get up and read for a while.",
    ],
    "Packing for a short trip": [
        "Lay everything out first; then put half of it back.",
        "Roll your clothes; they crease less and take less room.",
        "Pack the heavy things near the wheels.",
        "Keep medicines and documents in your hand luggage.",
        "One pair of shoes on your feet and one in the bag is plenty.",
        "Leave a little room for the way home.",
    ],
    "Growing herbs on a windowsill": [
        "Most herbs want the sunniest window you have.",
        "Use pots with holes; soggy roots kill more herbs than drought.",
        "Water when the top of the soil feels dry.",
        "Pinch the tips often; the plant grows bushier.",
        "Basil likes warmth; keep it away from cold glass.",
        "Mint spreads, so give it a pot of its own.",
    ],
    "Writing a thank-you note": [
        "Write it soon; a late note is still better than none.",
        "Name the gift or the kindness plainly.",
        "Say how you used it or what it meant.",
        "Three or four sentences are enough.",
        "End with a line about seeing them again.",
        "Your own handwriting matters more than neat handwriting.",
    ],
    "Caring for a wooden chopping board": [
        "Wash it by hand and stand it on its edge to dry.",
        "Never put it in the dishwasher; it will split.",
        "Rub it with food-safe oil once a month.",
        "Salt and half a lemon lift stains and smells.",
        "Use one side for raw meat and the other for bread.",
        "Sand out deep cuts when they gather dirt.",
    ],
    "Walking in the hills": [
        "Check the forecast before you leave, and again at the car park.",
        "Tell someone your route and when you will be back.",
        "Carry a layer more than you think you need.",
        "A paper map works when the phone does not.",
        "Turn back early; the hill will still be there.",
        "Water and something sweet belong in every bag.",
    ],
    "Keeping a notebook": [
        "Carry it everywhere; ideas do not wait.",
        "Date every page.",
        "Write in full sentences now and then; it sharpens the thinking.",
        "Do not tear pages out, even the bad ones.",
        "Read back through it once a month.",
        "A cheap notebook gets used; a fine one gets saved.",
    ],
    "Feeding garden birds": [
        "Put food out at the same time each day.",
        "Seed mixes with sunflower hearts suit most small birds.",
        "Clean the feeders every fortnight.",
        "A dish of fresh water matters as much as food.",
        "Place feeders near cover, but away from where cats hide.",
        "Never put out salted nuts or bread alone.",
    ],
    "Learning to swim as an adult": [
        "Start in water where you can stand.",
        "Learn to float before you learn to swim.",
        "Breathe out slowly with your face in the water.",
        "Short sessions often beat long ones rarely.",
        "A lesson or two with a teacher saves months.",
        "Fear fades with every visit; keep going back.",
    ],
    "Mending a button": [
        "Use doubled thread and knot the end.",
        "Put a pin across the button; it leaves room for a shank.",
        "Six or seven passes through each hole is enough.",
        "Take the pin out and wind the thread under the button.",
        "Finish with a few small stitches on the back.",
        "Keep the spare buttons that come with new clothes.",
    ],
    "Making soup from leftovers": [
        "Start with an onion softened in a little butter.",
        "Add whatever vegetables need using up.",
        "Cover with stock and simmer until all is soft.",
        "Blend half and leave half chunky.",
        "Season at the end, not the start.",
        "A spoon of yoghurt on top makes it a meal.",
    ],
    "Clearing a cluttered drawer": [
        "Tip the whole drawer out onto a towel.",
        "Make three piles: keep, give away, throw out.",
        "Be honest about the things you have not touched in a year.",
        "Use small boxes inside the drawer to divide it.",
        "Put back only what earns its place.",
        "Do one drawer a day; not the whole house.",
    ],
    "Getting started with bread baking": [
        "Weigh the flour; cups are not reliable.",
        "Water at body warmth wakes the yeast.",
        "Knead until the dough is smooth and springs back.",
        "Let it rise somewhere warm until it has doubled.",
        "A hot oven and a tray of water give a better crust.",
        "Tap the bottom; a hollow sound means it is done.",
    ],
    "Looking after your eyes at a screen": [
        "Every twenty minutes, look at something far away.",
        "Keep the screen an arm's length from your face.",
        "Set the top of the screen at eye level or a little below.",
        "Blink more than you think you need to.",
        "Match the screen's brightness to the room.",
        "Have your eyes tested every couple of years.",
    ],
    "Brewing coffee in a cafetière": [
        "Use coarse grounds; fine ones slip past the mesh.",
        "Rinse the jug with hot water first.",
        "Let the kettle rest a minute after boiling.",
        "Stir once, then leave it for four minutes.",
        "Press slowly and steadily.",
        "Pour it all out at once, or it keeps brewing and turns bitter.",
    ],
    "Planting spring bulbs": [
        "Plant them in autumn, before the ground freezes.",
        "Set each bulb about three times its own depth.",
        "Pointed end up; if unsure, lay it on its side.",
        "Plant in clumps; single rows look thin.",
        "Water them in once after planting.",
        "Let the leaves die back on their own after flowering.",
    ],
    "Saving money on food": [
        "Plan the week's meals before you shop.",
        "Write a list and keep to it.",
        "Cook once and eat twice.",
        "Frozen vegetables are as good as fresh for most dishes.",
        "Check the cupboard before you buy more of anything.",
        "Use leftovers for the next day's lunch.",
    ],
    "Removing a stain from a shirt": [
        "Act quickly; old stains set.",
        "Blot the stain; rubbing spreads it.",
        "Rinse from the back of the fabric with cold water.",
        "A little washing-up liquid lifts grease.",
        "Check the stain is gone before you put it in the dryer.",
        "Heat fixes a stain for good.",
    ],
    "Sharpening a kitchen knife": [
        "A sharp knife is safer than a blunt one.",
        "Soak a whetstone before you use it.",
        "Hold the blade at a low, steady angle.",
        "Work the whole edge, from heel to tip.",
        "Turn the knife and do the same on the other side.",
        "A honing steel between sharpenings keeps the edge straight.",
    ],
    "Watching the night sky": [
        "Get away from street lights if you can.",
        "Give your eyes twenty minutes to adjust.",
        "Use a red torch; white light undoes the waiting.",
        "Start with the Moon and the brightest planets.",
        "Binoculars show more than you would expect.",
        "Dress warmly; the cold creeps in when you sit still.",
    ],
    "Painting a room": [
        "Move the furniture to the middle and cover it.",
        "Wash the walls; paint does not stick to grease.",
        "Tape the edges, and take the tape off while the paint is wet.",
        "Cut in around the edges with a brush first.",
        "Two thin coats beat one thick one.",
        "Keep a window open while you work.",
    ],
    "Teaching a child to ride a bike": [
        "Take the pedals off at first; let them glide.",
        "A gentle slope on grass makes falls soft.",
        "Hold the shoulders, not the saddle.",
        "Teach them to look ahead, not at their feet.",
        "Put the pedals back once they can glide and steer.",
        "Stop while it is still fun.",
    ],
}


def note(rng: random.Random, sentences: list[str]) -> str:
    """One note: an opener, a few of the topic's sentences in order, a closer and the sign-off."""
    count = rng.randint(3, 5)
    chosen = sorted(rng.sample(range(len(sentences)), count))
    body = [sentences[i] for i in chosen]
    if len(body) >= 4 and rng.random() < 0.5:  # sometimes two short sentences run on with a semicolon
        a, b = body[1], body[2]
        if ";" not in a and ";" not in b:
            body[1:3] = [a.rstrip(".") + "; " + b[0].lower() + b[1:]]
    lines = [rng.choice(OPENERS), "", " ".join(body), "", rng.choice(CLOSERS), "", SIGN_OFF]
    return "\n".join(lines)


def write(out: Path = OUT) -> list[Path]:
    rng = random.Random(SEED)  # noqa: S311  (a fixed set of invented notes, not a secret)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for topic, sentences in TOPICS.items():
        notes = [note(rng, sentences) for _ in range(NOTES_PER_TOPIC)]
        slug = "-".join(topic.lower().replace("'", "").split())
        path = out / f"{slug}.md"
        path.write_text(f"# {topic}\n\n" + "\n\n---\n\n".join(notes) + "\n", encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def main() -> None:
    paths = write()
    print(f"{len(paths)} files, {len(paths) * NOTES_PER_TOPIC} notes in {OUT}")  # noqa: T201


if __name__ == "__main__":
    main()
