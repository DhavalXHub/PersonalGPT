"""Check that a Forge model exported to GGUF gives the same next-token probabilities in llama.cpp.

    python -m forge.llamacpp --run runs/f2-tinystories [--best]

Exports the run to GGUF (F32), starts llama-server on the CPU at 127.0.0.1 with a random API key,
lets both sides continue the same prompts greedily, and compares the top-5 log-probabilities at
every generated position (F32 KV cache, flash attention off, so only rounding differs). The pass mark
is on the differences between alternatives at the same position (log-probability ratios), which is
what the model decides; the plain difference is reported too. Writes runs/<run>/llamacpp_check.json.
"""

import argparse
import contextlib
import json
import secrets
import socket
import subprocess
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import torch

from forge.export import export_gguf, load_run_model
from forge.model import GPT
from forge.paths import MODELS
from forge.tokenizer import Tokenizer

# Difference in log-probability ratio between two of the top five at one position. With F32 weights, an
# F32 KV cache and flash attention off, llama.cpp matches us to about 2e-6 (docs/FORGE.md); flash
# attention's F16 path alone adds ~5e-4. The plain log-probabilities also carry llama.cpp's normaliser,
# a float32 sum over the whole vocabulary in which the smallest probabilities are lost: the same shift for
# every token at a position, up to 2.4e-4 at 32,768 tokens (docs/FORGE.md, failure 11).
TOLERANCE = 1e-4
TOP = 5


def find_llama_server() -> Path | None:
    found = sorted((MODELS / "engines").glob("llama.cpp-*/llama-server.exe"))
    return found[-1] if found else None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Server:
    url: str
    key: str

    def post(self, path: str, body: Mapping[str, object]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.key}"}
        r = httpx.post(self.url + path, json=body, headers=headers, timeout=120, trust_env=False)
        r.raise_for_status()
        return r.json()


@contextlib.contextmanager
def cpu_server(binary: Path, gguf: Path, ctx: int) -> Generator[Server]:
    """llama-server on the CPU only (`--device none`), so it never touches a training run's GPU."""
    port, key = _free_port(), secrets.token_urlsafe(24)
    args = [str(binary), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port)]
    args += ["--api-key", key, "--device", "none", "-ngl", "0", "-c", str(ctx), "-np", "1"]
    args += ["--no-webui", "--no-warmup", "--offline", "-t", "4", "--log-disable"]
    args += ["--cache-type-k", "f32", "--cache-type-v", "f32", "--flash-attn", "off"]  # exact arithmetic
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        server = Server(f"http://127.0.0.1:{port}", key)
        deadline = time.monotonic() + 60
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {proc.returncode}")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(server.url + "/health", timeout=2, trust_env=False).status_code == 200:
                    break
            if time.monotonic() > deadline:
                raise TimeoutError("llama-server did not become ready in 60 s")
            time.sleep(0.25)
        yield server
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@dataclass
class Comparison:
    prompts: int
    positions: int
    same_greedy_tokens: bool
    same_tokenization: bool
    max_abs_logprob_diff: float
    max_logprob_ratio_diff: float
    tolerance: float

    @property
    def ok(self) -> bool:
        close = self.max_logprob_ratio_diff <= self.tolerance
        return self.same_greedy_tokens and self.same_tokenization and close


def ratio_diff(theirs: Sequence[float], ours: Sequence[float]) -> float:
    """Largest disagreement on a log-probability ratio between two alternatives at one position:
    max over i, j of |(theirs_i - theirs_j) - (ours_i - ours_j)|. A shift shared by every token (the
    softmax normaliser) cancels; a change to the logits does not."""
    diffs = [t - o for t, o in zip(theirs, ours, strict=True)]
    return max(diffs) - min(diffs)


@torch.no_grad()
def _ours(model: GPT, prompt: list[int], n: int) -> tuple[list[int], list[torch.Tensor]]:
    ids, logprobs = list(prompt), []
    for _ in range(n):
        logits, _, _ = model(torch.tensor([ids[-model.cfg.block_size :]]))
        lp = torch.log_softmax(logits[0, -1].double(), dim=-1)
        logprobs.append(lp)
        ids.append(int(torch.argmax(lp)))
    return ids[len(prompt) :], logprobs


def compare(model: GPT, tok: Tokenizer, gguf: Path, prompts: Sequence[str], n: int = 16) -> Comparison:
    binary = find_llama_server()
    if binary is None:
        raise FileNotFoundError("llama-server not found under models/engines")
    model = model.float().cpu().eval()
    worst, worst_ratio, positions, same_tokens, same_tok = 0.0, 0.0, 0, True, True
    with cpu_server(binary, gguf, ctx=model.cfg.block_size) as server:
        for text in prompts:
            prompt = tok.encode(text)
            theirs_tok = server.post("/tokenize", {"content": text, "add_special": False})["tokens"]
            same_tok &= theirs_tok == prompt
            ours_ids, ours_lp = _ours(model, prompt, n)
            body = {
                "prompt": prompt,
                "n_predict": n,
                "temperature": 0,
                "n_probs": TOP,
                "post_sampling_probs": False,
                "cache_prompt": False,
                "ignore_eos": True,
            }
            result = server.post("/completion", body)
            probs = result["completion_probabilities"]
            assert isinstance(probs, list)
            theirs_ids = [int(p["id"]) for p in probs]
            same_tokens &= theirs_ids == ours_ids
            for step, p in enumerate(probs):
                theirs_lp = [float(alt["logprob"]) for alt in p["top_logprobs"]]
                ours_at = [float(ours_lp[step][int(alt["id"])]) for alt in p["top_logprobs"]]
                worst = max([worst] + [abs(t - o) for t, o in zip(theirs_lp, ours_at, strict=True)])
                worst_ratio = max(worst_ratio, ratio_diff(theirs_lp, ours_at))
                positions += 1
    return Comparison(len(prompts), positions, same_tokens, same_tok, worst, worst_ratio, TOLERANCE)


def check_run(run_dir: Path, best: bool, prompts: Sequence[str]) -> Comparison:
    from forge.train import resolve

    model, config = load_run_model(run_dir, best=best)
    tok = Tokenizer.load(resolve(str(config["tokenizer"])))
    with tempfile.TemporaryDirectory() as tmp:
        gguf = export_gguf(model, tok, Path(tmp) / "model-f32.gguf", run_dir.name)
        result = compare(model, tok, gguf, prompts)
    record = {**asdict(result), "ok": result.ok, "weights": "best" if best else "latest"}
    (run_dir / "llamacpp_check.json").write_text(json.dumps(record, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--prompt", action="append", default=None)
    args = parser.parse_args()
    prompts = args.prompt or ["Once upon a time", "The little dog saw a big", "Lily and Ben went to"]
    result = check_run(args.run, args.best, prompts)
    print(json.dumps({**asdict(result), "ok": result.ok}, indent=1))  # noqa: T201
    raise SystemExit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
