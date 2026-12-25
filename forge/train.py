"""Train a Forge model from a JSON config, with exact resume.

Usage: python -m forge.train --config forge/configs/f1_shakespeare.json [--max-steps N] [--device cpu]
Logs, samples, status and checkpoints go to runs/<run_id>/.
"""

import argparse
import contextlib
import json
import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forge.data import BatchSampler, eval_windows, open_mask, open_tokens
from forge.generate import SamplingParams, generate_ids
from forge.gpulock import GpuLock
from forge.guard import STOP_REQUESTED, Action, TrainingGuard
from forge.model import GPT, ModelConfig, parameter_groups
from forge.paths import ROOT, RUNS
from forge.tokenizer import CharTokenizer, Tokenizer, load_tokenizer

# RTX 4050 Laptop: 20 SMs x 4 tensor cores x 128 bf16 FLOPs per clock (FP32 accumulate, the Ada
# whitepaper rate). MFU uses the SM clock nvidia-smi reports during the step, else 2,370 MHz boost.
BF16_FLOPS_PER_CLOCK = 20 * 4 * 128
DEFAULT_CLOCK_MHZ = 2370.0


@dataclass
class TrainConfig:
    run_id: str
    stage: str
    train_tokens: str
    val_tokens: str
    tokenizer: str
    model: dict[str, Any]
    batch_size: int = 32
    grad_accum: int = 1
    max_steps: int = 1000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100
    decay_steps: int | None = None
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 50
    log_interval: int = 10
    sample_interval: int = 0
    sample_prompts: list[str] = field(default_factory=lambda: [""])
    sample_tokens: int = 200
    checkpoint_minutes: float = 15.0
    checkpoint_steps: int = 0
    seed: int = 1337
    dtype: str = "bfloat16"
    device: str = "cuda"
    compile: bool = False
    notes: str = ""
    train_mask: str | None = None  # F6: 1 where a token is a target (the assistant's words)
    val_mask: str | None = None
    init_from: str | None = None  # F6: start from this checkpoint's weights (F5's best.pt)

    @classmethod
    def load(cls, path: Path) -> "TrainConfig":
        return cls(**json.loads(path.read_text()))

    def tokens_per_step(self, block_size: int) -> int:
        return self.batch_size * self.grad_accum * block_size


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    decay = cfg.decay_steps or cfg.max_steps
    if step >= decay:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, decay - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg.lr - cfg.min_lr)


def token_byte_lengths(tok: Tokenizer | CharTokenizer, vocab_size: int) -> torch.Tensor:
    """Bytes of text each token stands for; special tokens count as zero (they are not text)."""
    lengths = torch.zeros(vocab_size, dtype=torch.float64)
    if isinstance(tok, CharTokenizer):
        for i, ch in enumerate(tok.chars):
            lengths[i] = len(ch.encode("utf-8"))
    else:
        for i, b in tok.vocab.items():
            lengths[i] = len(b)
    return lengths


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@torch.no_grad()
def evaluate(
    model: GPT,
    val: np.ndarray,
    cfg: TrainConfig,
    byte_len: torch.Tensor,
    device: torch.device,
    ctx: contextlib.AbstractContextManager[Any],
    val_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Mean validation loss (nats per token) and bits per byte over fixed windows; with a mask (F6),
    over the assistant's words only."""
    model.eval()
    nats = torch.zeros((), dtype=torch.float64)
    n_tokens = 0
    n_bytes = 0.0
    for x, y in eval_windows(val, model.cfg.block_size, cfg.batch_size, cfg.eval_batches, val_mask):
        x, y = x.to(device), y.to(device)
        with ctx:
            logits, _, _ = model(x)
        flat = y.reshape(-1)
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), flat, reduction="none", ignore_index=-1
        )
        weights = byte_len.to(device)[flat.clamp(min=0)] * (flat >= 0)  # masked targets weigh nothing
        text = weights > 0
        nats += loss[text].double().sum().cpu()
        n_tokens += int(text.sum())
        n_bytes += float(weights.sum())
    model.train()
    mean = float(nats) / max(n_tokens, 1)
    return {"val_loss": mean, "val_bpb": float(nats) / math.log(2) / max(n_bytes, 1.0)}


class Run:
    """Everything that belongs to one training run: config, model, optimizer, data and files."""

    def __init__(self, cfg: TrainConfig, run_dir: Path) -> None:
        self.cfg, self.dir = cfg, run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        self.model_cfg = ModelConfig(**cfg.model)
        self.model = GPT(self.model_cfg).to(self.device)
        fused = self.device.type == "cuda"
        self.opt = torch.optim.AdamW(
            parameter_groups(self.model, cfg.weight_decay),
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            fused=fused,
        )
        self.train_data = open_tokens(resolve(cfg.train_tokens)).array()
        self.val_data = open_tokens(resolve(cfg.val_tokens)).array()
        self.train_mask = open_mask(resolve(cfg.train_mask), len(self.train_data)) if cfg.train_mask else None
        self.val_mask = open_mask(resolve(cfg.val_mask), len(self.val_data)) if cfg.val_mask else None
        self.sampler = BatchSampler(
            self.train_data, self.model_cfg.block_size, cfg.batch_size, cfg.seed, self.train_mask
        )
        self.tokenizer = load_tokenizer(resolve(cfg.tokenizer))
        self.byte_len = token_byte_lengths(self.tokenizer, self.model_cfg.vocab_size)
        use_amp = self.device.type == "cuda" and cfg.dtype == "bfloat16"
        self.amp: contextlib.AbstractContextManager[Any] = (
            torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
        )
        self.forward = torch.compile(self.model) if cfg.compile else self.model
        self.step = 0
        self.gpu_seconds = 0.0
        self.best_val: float | None = None

    @property
    def ckpt_dir(self) -> Path:
        return self.dir / "ckpt"

    def offload(self) -> None:
        """Move the model and optimizer state to system RAM, so a paused run holds no VRAM."""
        self._move(torch.device("cpu"))
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def return_to_device(self) -> None:
        self._move(self.device)

    def _move(self, device: torch.device) -> None:
        if self.device.type != "cuda":
            return
        self.model.to(device)  # parameters keep their identity, so the optimizer still points at them
        for state in self.opt.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)

    def save(self) -> Path:
        self.ckpt_dir.mkdir(exist_ok=True)
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "step": self.step,
            "gpu_seconds": self.gpu_seconds,
            "best_val": self.best_val,
            "sampler": self.sampler.state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python_rng": list(random.getstate()[1]),
            "config": asdict(self.cfg),
        }
        path = self.ckpt_dir / f"step_{self.step:07d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        for old in sorted(self.ckpt_dir.glob("step_*.pt"))[:-2]:
            old.unlink()
        return path

    def save_best(self) -> Path:
        """Weights only, at the lowest validation loss so far (runs that overfit keep their best)."""
        self.ckpt_dir.mkdir(exist_ok=True)
        path = self.ckpt_dir / "best.pt"
        tmp = path.with_suffix(".tmp")
        state = {"model": self.model.state_dict(), "step": self.step, "val_loss": self.best_val}
        torch.save({**state, "config": asdict(self.cfg)}, tmp)
        tmp.replace(path)
        return path

    def latest_checkpoint(self) -> Path | None:
        found = sorted(self.ckpt_dir.glob("step_*.pt")) if self.ckpt_dir.exists() else []
        return found[-1] if found else None

    def init_weights(self, path: Path) -> None:
        """Start from another run's weights (F6 from F5): the model only, with a fresh optimizer."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])

    def restore(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        self.step, self.gpu_seconds, self.best_val = state["step"], state["gpu_seconds"], state["best_val"]
        self.sampler.load_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate((3, tuple(state["python_rng"]), None))

    def log(self, name: str, record: dict[str, Any]) -> None:
        with (self.dir / name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def status(self, state: str, **extra: Any) -> None:
        record = {
            "run_id": self.cfg.run_id,
            "stage": self.cfg.stage,
            "state": state,
            "step": self.step,
            "max_steps": self.cfg.max_steps,
            "updated": time.time(),
            **TRAINER,
            **extra,
        }
        _write_status(self.dir, record)

    def control(self) -> str:
        return _control(self.dir)

    def samples(self) -> None:
        params = SamplingParams(
            max_new_tokens=self.cfg.sample_tokens, temperature=0.8, top_k=50, top_p=0.95, seed=self.step
        )
        for prompt in self.cfg.sample_prompts:
            ids = list(generate_ids(self.model, self.tokenizer.encode(prompt), params))
            self.log(
                "samples.jsonl", {"step": self.step, "prompt": prompt, "text": self.tokenizer.decode(ids)}
            )
        self.model.train()


def train(
    cfg: TrainConfig,
    run_dir: Path | None = None,
    *,
    guard: TrainingGuard | None = None,
    lock: GpuLock | None = None,
    max_steps: int | None = None,
    on_step: Callable[[int, float], None] | None = None,
) -> dict[str, Any]:
    run_dir = run_dir or RUNS / cfg.run_id
    if lock is not None and not _take_gpu(cfg, run_dir, lock):
        return {"run_id": cfg.run_id, "outcome": "stopped", "reason": STOPPED_WAITING}
    try:
        run = Run(cfg, run_dir)
    except BaseException:
        if lock is not None:
            lock.release()
        raise
    ckpt = run.latest_checkpoint()
    if ckpt is not None:
        run.restore(ckpt)
    else:
        if cfg.init_from:
            run.init_weights(resolve(cfg.init_from))
        (run.dir / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    stop_at = min(cfg.max_steps, max_steps) if max_steps is not None else cfg.max_steps
    block = run.model_cfg.block_size
    flops_per_token = run.model.flops_per_token(block)
    tokens_per_step = cfg.tokens_per_step(block)
    last_ckpt = time.monotonic()
    window_start, window_tokens = time.perf_counter(), 0
    run.model.train()
    run.status("running")
    outcome, stop_reason = "done", ""
    try:
        while run.step < stop_at:
            reason, stop = _should_pause(run, guard, lock)
            if stop:
                outcome, stop_reason = "stopped", reason
                break
            if reason:
                run.save()
                last_ckpt = time.monotonic()
                run.status("paused", reason=reason)
                stop_reason = _wait(run, guard, lock)
                if stop_reason:
                    outcome = "stopped"
                    break
                run.status("running")
                window_start, window_tokens = time.perf_counter(), 0
            step_start = time.perf_counter()
            lr = lr_at(run.step, cfg)
            for group in run.opt.param_groups:
                group["lr"] = lr
            total = 0.0
            for _ in range(cfg.grad_accum):
                x, y = run.sampler.next()
                x, y = x.to(run.device, non_blocking=True), y.to(run.device, non_blocking=True)
                with run.amp:
                    _, loss, _ = run.forward(x, y)
                assert loss is not None
                (loss / cfg.grad_accum).backward()
                total += float(loss.detach()) / cfg.grad_accum
            grad_norm = float(torch.nn.utils.clip_grad_norm_(run.model.parameters(), cfg.grad_clip))
            run.opt.step()
            run.opt.zero_grad(set_to_none=True)
            run.step += 1
            run.gpu_seconds += time.perf_counter() - step_start
            window_tokens += tokens_per_step
            if on_step is not None:
                on_step(run.step, total)
            if run.step % cfg.log_interval == 0 or run.step == stop_at:
                _log_step(
                    run,
                    total,
                    lr,
                    grad_norm,
                    window_tokens / max(time.perf_counter() - window_start, 1e-9),
                    flops_per_token,
                    guard,
                    stop_at,
                )
                window_start, window_tokens = time.perf_counter(), 0
            if run.step % cfg.eval_interval == 0 or run.step == stop_at:
                metrics = evaluate(
                    run.model, run.val_data, cfg, run.byte_len, run.device, run.amp, run.val_mask
                )
                if run.best_val is None or metrics["val_loss"] < run.best_val:
                    run.best_val = metrics["val_loss"]
                    run.save_best()
                run.log("metrics.jsonl", {"step": run.step, "tokens": run.step * tokens_per_step, **metrics})
            if cfg.sample_interval and (run.step % cfg.sample_interval == 0 or run.step == stop_at):
                run.samples()
            due = cfg.checkpoint_steps and run.step % cfg.checkpoint_steps == 0
            if due or time.monotonic() - last_ckpt > cfg.checkpoint_minutes * 60:
                run.save()
                last_ckpt = time.monotonic()
    finally:
        if outcome == "done" and run.step < cfg.max_steps:
            outcome = "partial"
        run.save()
        _ledger(run, outcome)
        if lock is not None:
            lock.release()
    summary = _summary(run, outcome, flops_per_token, tokens_per_step)
    run.status(outcome, summary=summary, **({"reason": stop_reason} if stop_reason else {}))
    if outcome == "done":
        (run.dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


STOPPED_WAITING = "stop requested from the app while waiting for the GPU"
# Which process works on a run, in status.json: the app then knows a paused or waiting trainer it did
# not start is still alive, and never starts a second one on the same run (gpulock.process_alive).
TRAINER = {"pid": os.getpid(), "since": time.time()}


def _control(run_dir: Path) -> str:
    try:
        return str(json.loads((run_dir / "control.json").read_text()).get("action", "run"))
    except (FileNotFoundError, json.JSONDecodeError):
        return "run"


def _take_gpu(cfg: TrainConfig, run_dir: Path, lock: GpuLock) -> bool:
    """Take the GPU before touching it, so a queued run holds no VRAM. While it waits the run says so,
    and Stop works: then the result is False."""

    def waiting(holder: str) -> bool:
        stop = _control(run_dir) == "stop"
        reason = STOPPED_WAITING if stop else f"waiting for the GPU (held by {holder})"
        record = {"run_id": cfg.run_id, "stage": cfg.stage, "state": "stopped" if stop else "waiting",
                  "max_steps": cfg.max_steps, "reason": reason, "updated": time.time()}  # fmt: skip
        record |= TRAINER
        _write_status(run_dir, _read_status(run_dir) | record)
        return not stop

    return lock.wait_to_resume(cfg.run_id, waiting=waiting)


def _read_status(run_dir: Path) -> dict[str, Any]:
    try:
        return dict(json.loads((run_dir / "status.json").read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        return {"step": 0}


def _write_status(run_dir: Path, record: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "status.tmp"
    tmp.write_text(json.dumps(record))
    tmp.replace(run_dir / "status.json")


def _should_pause(run: Run, guard: TrainingGuard | None, lock: GpuLock | None) -> tuple[str, bool]:
    """Why the run should pause, and whether it should stop for good instead. A stop goes straight to
    the final save: pausing first moved model and optimizer state into RAM, which adds to the very
    commit charge a page-file stop reacts to (round 5, row 5.8)."""
    action = run.control()
    if action == "stop":
        return STOP_REQUESTED, True
    if action == "pause":
        return "pause requested from the app", False
    if guard is not None:
        decision = guard.check()
        if decision.action is not Action.RUN:
            return decision.reason, decision.action is Action.STOP
    if lock is not None and lock.pause_requested():
        return "another job asked for the GPU", False
    return "", False


PAUSE_POLL_S = 15.0  # how often a paused run looks again at the guard and the GPU
PAUSE_MAX_S = 300.0  # the longest wait between asks while another program keeps the run out (decision 43)


def _wait(run: Run, guard: TrainingGuard | None, lock: GpuLock | None) -> str:
    """Block until the run may continue, holding no VRAM meanwhile. A non-empty result is the reason
    to stop for good (kept in status.json, so a stopped run says why). The GPU is taken back before the
    guard looks for other programs on it: the assistant lets go only when the lock asks it to, and until
    then its models would count as another program's, so the run would never resume."""
    run.offload()
    if lock is not None:
        lock.release()
    backoff = PAUSE_POLL_S
    while True:
        action = run.control()
        if action == "stop":
            return STOP_REQUESTED
        if action == "pause":
            time.sleep(2)
            continue
        if guard is not None:  # heat, battery and disk first: they need no GPU
            decision = guard.hold(poll_s=PAUSE_POLL_S, stop=lambda: run.control() == "stop", other_gpu=False)
            if decision.action is Action.STOP:
                return decision.reason
        if lock is not None and not _take_gpu(run.cfg, run.dir, lock):
            return STOPPED_WAITING
        decision = guard.check(force=True) if guard is not None else None  # holding the GPU now
        if decision is None or decision.action is Action.RUN:
            run.return_to_device()
            return ""
        if lock is not None:
            lock.release()  # the assistant may use the GPU while another program keeps this run out
        if decision.action is Action.STOP:
            return decision.reason
        run.status("paused", reason=decision.reason)
        # Each ask makes an idle assistant unload its model, so while another program stays on the GPU
        # ask less and less often: 15 s, 30 s, ... up to 5 minutes. Stop is still read every 2 s.
        until = time.monotonic() + backoff
        while time.monotonic() < until and run.control() != "stop":
            time.sleep(min(2.0, backoff))
        backoff = min(backoff * 2, PAUSE_MAX_S)


def _log_step(
    run: Run,
    loss: float,
    lr: float,
    grad_norm: float,
    tokens_per_s: float,
    flops_per_token: float,
    guard: TrainingGuard | None,
    stop_at: int,
) -> None:
    record: dict[str, Any] = {
        "step": run.step,
        "loss": loss,
        "lr": lr,
        "grad_norm": grad_norm,
        "tokens_per_s": tokens_per_s,
        "time": time.time(),
    }
    reading = guard.last_reading if guard else None
    if reading is not None:
        record.update(
            gpu_temp_c=reading.gpu_temp_c,
            gpu_power_w=reading.gpu_power_w,
            gpu_clock_mhz=reading.gpu_clock_mhz,
        )
    if run.device.type == "cuda":
        clock = (reading.gpu_clock_mhz if reading else None) or DEFAULT_CLOCK_MHZ
        record["mfu"] = tokens_per_s * flops_per_token / (BF16_FLOPS_PER_CLOCK * clock * 1e6)
        record["vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    run.log("train.jsonl", record)
    steps_left = stop_at - run.step
    tokens_left = steps_left * run.cfg.tokens_per_step(run.model_cfg.block_size)
    run.status(
        "running",
        loss=loss,
        tokens_per_s=tokens_per_s,
        eta_s=tokens_left / max(tokens_per_s, 1e-9),
        gpu_temp_c=record.get("gpu_temp_c"),
    )


def _ledger(run: Run, outcome: str) -> None:
    entry = {
        "run_id": run.cfg.run_id,
        "stage": run.cfg.stage,
        "outcome": outcome,
        "step": run.step,
        "gpu_seconds_total": run.gpu_seconds,
        "device": run.device.type,
        "time": time.time(),
    }
    with (run.dir.parent / "gpu_ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _summary(run: Run, outcome: str, flops_per_token: float, tokens_per_step: int) -> dict[str, Any]:
    tokens = run.step * tokens_per_step
    last = None
    metrics = run.dir / "metrics.jsonl"
    if metrics.exists():
        lines = metrics.read_text().strip().splitlines()
        last = json.loads(lines[-1]) if lines else None
    return {
        "run_id": run.cfg.run_id,
        "stage": run.cfg.stage,
        "outcome": outcome,
        "steps": run.step,
        "tokens": tokens,
        "params": run.model.num_params(),
        "params_non_embedding": run.model.num_params(non_embedding=True),
        "gpu_hours": run.gpu_seconds / 3600,
        "train_flops": flops_per_token * tokens,
        "final": last,
        "best_val_loss": run.best_val,
    }


def run_config(cfg: TrainConfig, max_steps: int | None = None, use_guard: bool = True) -> dict[str, Any]:
    """Train with the safety rails on: no network, the heat/power/disk guard and the GPU lock."""
    from assistant import netguard  # training needs no network, on any device: refuse it outright

    netguard.install()
    on_gpu = cfg.device == "cuda" and torch.cuda.is_available()
    guard = TrainingGuard() if on_gpu and use_guard else None
    lock = GpuLock() if on_gpu else None
    return train(cfg, guard=guard, lock=lock, max_steps=max_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-guard", action="store_true", help="CPU smoke runs only")
    args = parser.parse_args()
    cfg = TrainConfig.load(args.config)
    if args.run_id:
        cfg.run_id = args.run_id
    if args.device:
        cfg.device = args.device
    summary = run_config(cfg, max_steps=args.max_steps, use_guard=not args.no_guard)
    print(json.dumps(summary, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
