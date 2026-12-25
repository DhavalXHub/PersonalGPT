"""F4 scaling: five model sizes, each trained on 20 tokens per non-embedding parameter.

    python -m forge.scaling configs   # write forge/configs/f4/*.json (layout from forge/configs/layout.json)
    python -m forge.scaling run       # train every size that has no summary yet (GPU)
    python -m forge.scaling fit       # runs/f4-fit.json and docs/figures/f4-scaling.svg

The fit is L(N) = E + A · N^(-alpha) on final validation bits per byte, with N the non-embedding
parameter count (Kaplan et al.). E is found by a grid search; for each E, log(L - E) is linear in
log N, so A and alpha come from least squares. Residuals are reported for every point.
"""

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from forge.model import GPT, ModelConfig
from forge.paths import ROOT, RUNS
from forge.runs import chosen_layout, final_metrics, train_config, write_config
from forge.svgplot import Plot, Series, render

CONFIG_DIR = ROOT / "forge" / "configs" / "f4"
FIGURE = ROOT / "docs" / "figures" / "f4-scaling.svg"
RESIDUALS = ROOT / "docs" / "figures" / "f4-residuals.svg"
MEASURED, FITTED = "#257de0", "#f47230"  # categorical slots 1 and 2 of the docs palette
TOKENS_PER_PARAM = 20
BATCH, BLOCK = 32, 512
SEED = 1337

# (name, layers, width, heads); head size 32 for the two smallest widths, 64 above.
SHAPES = (
    ("s1", 2, 128, 4),
    ("s2", 4, 192, 6),
    ("s3", 5, 256, 4),
    ("s4", 6, 320, 5),
    ("s5", 8, 384, 6),
)


def model_for(layers: int, width: int, heads: int, layout: dict[str, Any]) -> ModelConfig:
    grouped = layout.get("n_kv_head_ratio", 1) > 1
    kv = max(1, heads // int(layout.get("n_kv_head_ratio", 1))) if grouped else heads
    while heads % kv:
        kv -= 1
    swiglu = layout.get("mlp", "swiglu") == "swiglu"
    ffn = round(8 * width / 3 / 32) * 32 if swiglu else 4 * width
    return ModelConfig(
        vocab_size=4096,
        block_size=BLOCK,
        n_layer=layers,
        n_head=heads,
        n_kv_head=kv,
        d_model=width,
        ffn_hidden=ffn,
        norm=layout.get("norm", "rms"),
        mlp=layout.get("mlp", "swiglu"),
        pos=layout.get("pos", "rope"),
        qk_norm=bool(layout.get("qk_norm", False)),
    )


def non_embedding(cfg: ModelConfig) -> int:
    return GPT(dataclasses.replace(cfg, vocab_size=8, block_size=8)).num_params(non_embedding=True)


def plan() -> list[tuple[str, ModelConfig, int]]:
    layout = chosen_layout()
    out = []
    for name, layers, width, heads in SHAPES:
        cfg = model_for(layers, width, heads, layout)
        steps = math.ceil(TOKENS_PER_PARAM * non_embedding(cfg) / (BATCH * BLOCK))
        out.append((name, cfg, steps))
    return out


def write_configs() -> list[Path]:
    paths = []
    for name, cfg, steps in plan():
        n = non_embedding(cfg)
        config = train_config(
            f"f4-{name}",
            "F4",
            f"Scaling size {name}: {n:,} non-embedding parameters, {TOKENS_PER_PARAM} tokens per parameter.",
            cfg,
            steps,
            SEED,
            warmup_steps=min(200, max(10, steps // 10)),
            eval_interval=max(50, steps // 6),
        )
        paths.append(write_config(CONFIG_DIR / f"f4-{name}.json", config))
    return paths


def fit_power_law(n: np.ndarray, loss: np.ndarray) -> dict[str, Any]:
    """Least-squares fit of loss = E + A * n^-alpha, with E on a fine grid below min(loss)."""
    log_n = np.log(n)
    best: tuple[float, float, float, float] | None = None
    for e in np.linspace(0.0, float(loss.min()) * 0.999, 4000):
        slope, intercept = np.polyfit(log_n, np.log(loss - e), 1)
        pred = e + np.exp(intercept + slope * log_n)
        sse = float(np.sum((pred - loss) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(e), float(np.exp(intercept)), float(-slope))
    assert best is not None
    _, e, a, alpha = best
    pred = e + a * n**-alpha
    residuals = loss - pred
    return {
        "E": e,
        "A": a,
        "alpha": alpha,
        "residuals": residuals.tolist(),
        "max_abs_residual": float(np.abs(residuals).max()),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
    }


def fit() -> dict[str, Any]:
    points = []
    for name, cfg, steps in plan():
        metrics = final_metrics(RUNS / f"f4-{name}")
        if metrics is not None:
            shape = {"name": name, "steps": steps, "layers": cfg.n_layer, "width": cfg.d_model}
            points.append({**shape, **metrics})
    if len(points) < 3:
        raise SystemExit(f"only {len(points)} finished F4 runs; need at least 3 to fit")
    n = np.array([p["params_non_embedding"] for p in points], dtype=np.float64)
    bpb = np.array([p["val_bpb"] for p in points], dtype=np.float64)
    f = fit_power_law(n, bpb)
    result: dict[str, Any] = {"points": points, "fit": f, "tokens_per_param": TOKENS_PER_PARAM}
    (RUNS / "f4-fit.json").write_text(json.dumps(result, indent=1))
    curve = np.geomspace(n.min() / 1.2, n.max() * 1.2, 60)
    plot = Plot(
        title=f"F4: validation bits per byte vs model size ({TOKENS_PER_PARAM} tokens per parameter)",
        x_label="non-embedding parameters (log scale)",
        y_label="validation bits per byte (log scale)",
        x_log=True,
        y_log=True,
        series=[
            Series("measured runs", n.tolist(), bpb.tolist(), color=MEASURED),
            Series(
                "fit",
                curve.tolist(),
                (f["E"] + f["A"] * curve ** -f["alpha"]).tolist(),
                points=False,
                line=True,
                dashed=True,
                color=FITTED,
            ),
        ],
        notes=[
            f"fit: L = {f['E']:.3f} + {f['A']:.2f} * N^-{f['alpha']:.3f}   "
            f"max |residual| {f['max_abs_residual']:.4f}, RMSE {f['rmse']:.4f} bits per byte",
            "data: TinyStories validation set, own 4,096-token BPE; source: runs/f4-*/summary.json",
        ],
    )
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.write_text(render(plot), encoding="utf-8")
    RESIDUALS.write_text(render(residual_plot(n.tolist(), f["residuals"])), encoding="utf-8")
    return result


def residual_plot(n: list[float], residuals: list[float]) -> Plot:
    edge = [min(n) / 1.2, max(n) * 1.2]
    return Plot(
        title="F4: residuals of the power-law fit (measured minus fitted)",
        x_label="non-embedding parameters (log scale)",
        y_label="residual, bits per byte",
        x_log=True,
        series=[
            Series("residual", n, residuals, color=MEASURED),
            Series(
                "zero: a perfect fit", edge, [0.0, 0.0], points=False, line=True, dashed=True, color=FITTED
            ),
        ],
        notes=["source: runs/f4-fit.json (python -m forge.scaling fit)"],
    )


def run_all() -> None:
    from forge.train import TrainConfig, run_config

    for path in write_configs():
        cfg = TrainConfig.load(path)
        if not (RUNS / cfg.run_id / "summary.json").exists():
            run_config(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["configs", "run", "fit"])
    args = parser.parse_args()
    if args.action == "configs":
        for path in write_configs():
            print(path.relative_to(ROOT))  # noqa: T201
    elif args.action == "run":
        run_all()
    else:
        print(json.dumps(fit()["fit"], indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
