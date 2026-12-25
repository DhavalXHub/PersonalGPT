"""Style tuning: QLoRA on a writer's samples, exported as a llama.cpp LoRA adapter, then compared with the
untuned model and turned on only if it wins (master prompt section 6, item 9).

    scripts\\style-tune.ps1            # your writing: personal\\writing -> personal\\style
    python -m assistant.style_train --samples datasets/style/invented --out runs/style/invented

The base model stays unchanged: llama-server loads the adapter with --lora. LoRA sits only on the MLP
projections (gate, up, down) of every layer, which map one to one onto llama.cpp's tensors, so the
export needs no reordering. Training checkpoints at least every 10 minutes and resumes exactly; it
pauses for the machine guard and gives the GPU up when another job asks for it.
"""

import argparse
import dataclasses
import json
import math
import random
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import gguf
import torch
from safetensors.torch import load_file

from assistant import style

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
# Catalogued chat model -> its original safetensors (from the publisher), used only for tuning.
BASES = {"qwen3.5-0.8b": "tune/qwen3.5-0.8b", "qwen3.5-4b": "tune/qwen3.5-4b"}
TARGETS = r".*\bmodel\.layers\.\d+\.mlp\.(gate|up|down)_proj"
_ADAPTER_TENSOR = re.compile(r"(?:^|\.)model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.lora_([AB])\.weight$")


@dataclass(frozen=True)
class TuneConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 2e-4
    warmup_steps: int = 5
    epochs: int = 3
    batch: int = 4
    max_tokens: int = 512
    seed: int = 1234
    checkpoint_s: float = 600.0  # the rule is at most 20 minutes; 10 keeps a lost stretch short


class Tokenizer(Protocol):
    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...
    def __call__(self, text: str, **kwargs: Any) -> Any: ...


def encode(tokenizer: Tokenizer, example: dict[str, str], max_tokens: int) -> tuple[list[int], list[int]]:
    """Token ids of the prompt and answer, and labels that score only the answer (and its end token)."""
    user = [{"role": "user", "content": example["prompt"]}]
    prompt = tokenizer.apply_chat_template(
        user, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    whole = tokenizer.apply_chat_template(
        [*user, {"role": "assistant", "content": example["answer"]}], tokenize=False, enable_thinking=False
    )
    if not whole.startswith(prompt):
        raise ValueError("the chat template does not put the answer after the prompt")
    prompt_ids: list[int] = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    answer_ids: list[int] = list(
        tokenizer(whole[len(prompt) :].rstrip("\n"), add_special_tokens=False)["input_ids"]
    )
    ids = (prompt_ids + answer_ids)[:max_tokens]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_tokens]
    return ids, labels


def learning_rate(step: int, total: int, cfg: TuneConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def add_lora(model: Any, cfg: TuneConfig) -> Any:
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=TARGETS, bias="none",
        task_type="CAUSAL_LM",
    )  # fmt: skip
    return get_peft_model(model, config)


def load_base(base_dir: Path, cfg: TuneConfig, quantize: bool) -> tuple[Any, Any]:
    """The base model in 4-bit NF4 on the GPU (QLoRA), or full precision on the CPU, with LoRA added."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    if quantize:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )  # fmt: skip
        model = AutoModelForCausalLM.from_pretrained(
            base_dir,
            quantization_config=bnb,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            use_safetensors=True,
            use_kernels=False,  # no kernel code fetched from the Hub: offline, and nothing unreviewed runs
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_dir, dtype=torch.float32, local_files_only=True, use_safetensors=True, use_kernels=False
        )
    model.config.use_cache = False
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return add_lora(model, cfg), tokenizer


# -- training ----------------------------------------------------------------------------------------------
@dataclass
class Outcome:
    state: str  # "done", "paused" or "stopped"
    step: int
    total: int
    reason: str = ""


def _save(model: Any, optimizer: torch.optim.Optimizer, folder: Path, state: dict[str, Any]) -> None:
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps(state), encoding="utf-8")
    shutil.rmtree(folder, ignore_errors=True)
    tmp.rename(folder)


def _resume(model: Any, optimizer: torch.optim.Optimizer, folder: Path) -> dict[str, Any]:
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, load_file(str(folder / "adapter_model.safetensors")))
    optimizer.load_state_dict(torch.load(folder / "optimizer.pt", weights_only=True))
    return json.loads((folder / "state.json").read_text(encoding="utf-8"))


def train(
    model: Any,
    tokenizer: Tokenizer,
    data: list[dict[str, str]],
    out: Path,
    cfg: TuneConfig,
    should_pause: Callable[[], str] = lambda: "",
    max_steps: int | None = None,
    log: Callable[[dict[str, Any]], None] = lambda _: None,
) -> Outcome:
    """Train the LoRA weights, resuming from out/checkpoint if it exists. `should_pause` returns a reason
    to stop for now; the state is then saved so a later call carries on from the same step."""
    encoded = [encode(tokenizer, ex, cfg.max_tokens) for ex in data]
    per_epoch = math.ceil(len(encoded) / cfg.batch)
    total = per_epoch * cfg.epochs
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    checkpoint = out / "checkpoint"
    state: dict[str, Any] = {"step": 0, "losses": [], "seconds": 0.0, "config": dataclasses.asdict(cfg)}
    if (checkpoint / "state.json").exists():
        state = _resume(model, optimizer, checkpoint)
        if state["config"] != dataclasses.asdict(cfg):
            raise ValueError("the checkpoint was made with other settings; delete it to start again")
    device = params[0].device
    model.train()
    saved_at = started = time.monotonic()
    seconds = float(state["seconds"])

    def save() -> None:
        state["seconds"] = seconds + time.monotonic() - started
        _save(model, optimizer, checkpoint, state)

    while state["step"] < total and (max_steps is None or state["step"] < max_steps):
        step = int(state["step"])
        epoch, k = divmod(step, per_epoch)
        order = random.Random(cfg.seed + epoch).sample(range(len(encoded)), len(encoded))  # noqa: S311
        batch = [encoded[i] for i in order[k * cfg.batch : (k + 1) * cfg.batch]]
        lr = learning_rate(step, total, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        torch.manual_seed(cfg.seed * 100_003 + step)  # dropout depends only on the step: exact resume
        scored = [sum(1 for x in labels[1:] if x != -100) for _, labels in batch]
        tokens = max(1, sum(scored))
        loss_sum = 0.0
        for (ids, labels), n in zip(batch, scored, strict=True):
            if n == 0:
                continue
            x = torch.tensor([ids], device=device)
            y = torch.tensor([labels], device=device)
            loss = model(input_ids=x, labels=y).loss * (n / tokens)  # a per-token mean over the batch
            loss.backward()
            loss_sum += float(loss.item())
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        state["step"] = step + 1
        state["losses"].append(round(loss_sum, 5))
        log(
            {"step": step + 1, "of": total, "loss": round(loss_sum, 4), "lr": lr, "grad_norm": round(norm, 4)}
        )
        if state["step"] < total:
            reason = should_pause()
            if reason:
                save()
                return Outcome("paused", int(state["step"]), total, reason)
            if time.monotonic() - saved_at >= cfg.checkpoint_s:
                save()
                saved_at = time.monotonic()
    save()
    model.save_pretrained(out / "adapter")
    (out / "train.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    done = state["step"] >= total
    return Outcome("done" if done else "stopped", int(state["step"]), total, "" if done else "step limit")


# -- export ------------------------------------------------------------------------------------------------
def gguf_name(adapter_tensor: str) -> str:
    """PEFT name to llama.cpp name: ...layers.3.mlp.up_proj.lora_A.weight -> blk.3.ffn_up.weight.lora_a"""
    match = _ADAPTER_TENSOR.search(adapter_tensor)
    if match is None:
        raise ValueError(f"no llama.cpp name for adapter tensor {adapter_tensor}")
    layer, kind, which = match.groups()
    return f"blk.{layer}.ffn_{kind}.weight.lora_{which.lower()}"


def export_gguf(adapter_dir: Path, out: Path, arch: str) -> dict[str, Any]:
    """Write a PEFT LoRA adapter as a llama.cpp adapter GGUF (float32 tensors)."""
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("use_rslora") or config.get("use_dora"):
        raise ValueError("only plain LoRA adapters can be exported")
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    writer = gguf.GGUFWriter(tmp, arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(config["lora_alpha"]))
    names: list[str] = []
    for key in sorted(tensors):
        name = gguf_name(key)
        writer.add_tensor(name, tensors[key].float().numpy())
        names.append(name)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tmp.replace(out)
    return {
        "tensors": len(names),
        "rank": config["r"],
        "alpha": config["lora_alpha"],
        "bytes": out.stat().st_size,
    }


def gguf_arch(path: Path) -> str:
    reader = gguf.GGUFReader(path)
    return str(reader.fields["general.architecture"].contents())


# -- the one command ---------------------------------------------------------------------------------------
def _ledger(seconds: float, outcome: str) -> None:
    record = {"run_id": "style-tuning", "stage": "tune", "outcome": outcome, "gpu_seconds_total": seconds,
              "device": "cuda", "time": time.time()}  # fmt: skip
    with (ROOT / "runs" / "gpu_ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def run(
    samples: Path, out: Path, model_id: str, cfg: TuneConfig, limit: int | None, skip_eval: bool = False
) -> dict[str, Any]:
    from assistant import netguard
    from assistant.catalog import entry
    from forge.gpulock import GpuLock
    from forge.guard import Action, TrainingGuard

    netguard.install()  # tuning and evaluation need no network: refuse it outright
    base_dir = MODELS / BASES[model_id]
    base_gguf = entry(model_id).path(MODELS)
    found = style.read_samples(samples)
    train_passages, held_out = style.split(found)
    if len(train_passages) < 8 or not held_out:
        raise SystemExit(
            f"Need more writing: {len(train_passages)} training passages from {len(found)} files."
        )
    out.mkdir(parents=True, exist_ok=True)
    held_files = sorted({p.source for p in held_out})
    (out / "split.json").write_text(json.dumps({"held_out_files": held_files}, indent=1), encoding="utf-8")
    learned, held = len(train_passages), len(held_out)
    print(f"{learned} passages to learn from; {held} held back in {len(held_files)} files")  # noqa: T201

    lock, guard = GpuLock(), TrainingGuard()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with lock.acquire("style tuning", timeout=24 * 3600, ask_pause=True):
        while True:
            decision = guard.hold()
            if decision.action is Action.STOP:
                raise SystemExit(f"Stopped by the machine guard: {decision.reason}")
            model, tokenizer = load_base(base_dir, cfg, quantize=True)

            def pause_reason() -> str:
                d = guard.check()
                if d.action is not Action.RUN:
                    return d.reason
                return "another job asked for the GPU" if lock.pause_requested() else ""

            outcome = train(model, tokenizer, style.examples(train_passages), out, cfg, pause_reason,
                            log=lambda r: print(json.dumps(r), flush=True))  # noqa: T201  # fmt: skip
            peak = torch.cuda.max_memory_reserved() / 2**20
            del model
            torch.cuda.empty_cache()
            if outcome.state == "done":
                break
            print(f"paused at step {outcome.step}: {outcome.reason}", flush=True)  # noqa: T201
            lock.release()
            lock.wait_to_resume("style tuning")
        exported = export_gguf(out / "adapter", out / "adapter.gguf", gguf_arch(base_gguf))
        train_s = time.perf_counter() - started
        result: dict[str, Any] = {
            "model": model_id,
            "samples": str(samples.relative_to(ROOT)) if samples.is_relative_to(ROOT) else str(samples),
            "base_weights": BASES[model_id],
            "files": len(found),
            "train_passages": len(train_passages),
            "held_out_passages": len(held_out),
            "held_out_files": len(held_files),
            "config": dataclasses.asdict(cfg),
            "train_seconds": round(train_s, 1),
            "gpu_reserved_peak_mib": round(peak, 1),
            "adapter": exported,
            "time": time.time(),
        }
        if not skip_eval:
            from evals import style_eval

            comparison = style_eval.compare(model_id, out / "adapter.gguf", held_out, out, limit)
            result["comparison"] = comparison
            result.update(style.decide(comparison["style_diffs"], comparison["other"]))
            (out / "table.md").write_text(style_eval.table(result), encoding="utf-8")
        _ledger(time.perf_counter() - started, "done")
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--samples", type=Path, default=ROOT / "personal" / "writing")
    parser.add_argument("--out", type=Path, default=ROOT / "personal" / "style")
    parser.add_argument("--model", default="qwen3.5-0.8b", choices=sorted(BASES))
    parser.add_argument("--epochs", type=int, default=TuneConfig.epochs)
    parser.add_argument("--limit", type=int, default=None, help="only the first N items of each other test")
    parser.add_argument("--skip-eval", action="store_true", help="train and export only")
    args = parser.parse_args()
    cfg = TuneConfig(epochs=args.epochs)
    result = run(args.samples.resolve(), args.out.resolve(), args.model, cfg, args.limit, args.skip_eval)
    print(json.dumps({k: v for k, v in result.items() if k != "comparison"}, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
