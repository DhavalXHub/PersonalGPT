"""Save a fixed set of samples from a run's newest checkpoint, for reading and for the local judge.

Usage: python -m forge.sample --run runs/f2-tinystories [--n 50] [--device cuda]
Writes runs/<run>/samples_final.jsonl and samples_final.md. Prompts and seeds are fixed, so the
same checkpoint always gives the same file.
"""

import argparse
import json
from pathlib import Path

from forge.export import load_run_model
from forge.generate import SamplingParams, stream_text
from forge.tokenizer import ENDOFTEXT, load_tokenizer

STORY_PROMPTS = (
    "Once upon a time",
    "Lily wanted to",
    "One day, a little dog",
    "Tom and his mom went to the park.",
    "The sun was shining and",
    "Sam had a red ball.",
    "There was a big tree in the garden.",
    "Mia was sad because",
    "A small bird lived",
    "Ben found a box",
)


def write_samples(
    run_dir: Path, n: int, device: str, prompts: tuple[str, ...] = STORY_PROMPTS, best: bool = False
) -> Path:
    from forge.train import resolve

    model, config = load_run_model(run_dir, best=best)
    model.to(device)
    tok = load_tokenizer(resolve(str(config["tokenizer"])))
    stop_ids: tuple[int, ...] = ()
    specials = getattr(tok, "specials", {})
    if ENDOFTEXT in specials:
        stop_ids = (specials[ENDOFTEXT],)
    rows: list[dict[str, object]] = []
    for i in range(n):
        prompt = prompts[i % len(prompts)]
        params = SamplingParams(max_new_tokens=256, temperature=0.8, top_k=50, top_p=0.95, seed=1000 + i)
        text = "".join(stream_text(model, tok, prompt, params, stop_ids=stop_ids))
        rows.append({"index": i, "prompt": prompt, "seed": params.seed, "text": prompt + text})
    out = run_dir / "samples_final.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    settings = "Temperature 0.8, top-k 50, top-p 0.95, seed 1000 + index."
    md = [f"# Samples from {run_dir.name}", "", settings, ""]
    for r in rows:
        md += [f"## {r['index']}", "", str(r["text"]), ""]
    (run_dir / "samples_final.md").write_text("\n".join(md), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--device", default="cpu", help="cpu by default, so it never competes with training")
    parser.add_argument("--best", action="store_true", help="use the lowest-validation-loss weights")
    parser.add_argument("--prompt", action="append", help="replace the story prompts (repeatable)")
    args = parser.parse_args()
    prompts = tuple(args.prompt) if args.prompt else STORY_PROMPTS
    print(write_samples(args.run, args.n, args.device, prompts, best=args.best))  # noqa: T201


if __name__ == "__main__":
    main()
