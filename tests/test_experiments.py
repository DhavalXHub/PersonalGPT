"""Experiment scripts: the scaling fit recovers a known law, plots are valid SVG, ablations are matched."""

import json
import xml.etree.ElementTree as ET
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pytest

from forge.ablations import LADDER, variants
from forge.ablations import non_embedding as ablation_params
from forge.f5 import BUDGET_HOURS, choose
from forge.report import gpu_hours, run_table
from forge.scaling import fit_power_law
from forge.svgplot import Plot, Series, render


def test_fit_recovers_a_known_power_law() -> None:
    n = np.array([3e5, 1.5e6, 3.4e6, 6.5e6, 1.26e7])
    loss = 0.6 + 12.0 * n**-0.25
    f = fit_power_law(n, loss)
    assert f["E"] == pytest.approx(0.6, abs=2e-3)
    assert f["alpha"] == pytest.approx(0.25, rel=0.02)
    assert f["A"] == pytest.approx(12.0, rel=0.1)
    assert f["max_abs_residual"] < 1e-4


def test_fit_reports_residuals_of_noisy_points() -> None:
    n = np.array([3e5, 1.5e6, 3.4e6, 6.5e6, 1.26e7])
    noise = np.array([0.01, -0.01, 0.005, -0.004, 0.002])
    loss = 0.6 + 12.0 * n**-0.25 + noise
    f = fit_power_law(n, loss)
    assert len(f["residuals"]) == 5
    assert f["max_abs_residual"] == pytest.approx(max(abs(r) for r in f["residuals"]))
    assert 0 < f["rmse"] < 0.02


def test_plot_is_valid_svg_with_every_series() -> None:
    plot = Plot(
        "Title & more",
        "x",
        "y",
        x_log=True,
        y_log=True,
        series=[
            Series("points", [1e5, 1e6, 1e7], [1.2, 0.9, 0.7]),
            Series("line", [1e5, 1e7], [1.25, 0.68], points=False, line=True, dashed=True),
        ],
        notes=["a note"],
    )
    svg = render(plot)
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert len(root.findall(f"{ns}circle")) == 3 + 1  # three points and one legend marker
    assert len(root.findall(f"{ns}polyline")) == 1
    texts = [t.text for t in root.iter(f"{ns}text")]
    assert "Title & more" in texts and "a note" in texts


def test_a_single_series_has_no_legend() -> None:
    svg = render(Plot("One run", "tokens", "bpb", series=[Series("validation", [1, 2, 3], [0.7, 0.6, 0.5])]))
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert len(root.findall(f"{ns}circle")) == 3
    assert "validation" not in [t.text for t in root.iter(f"{ns}text")]


def test_ablation_rows_change_one_part_and_keep_parameters_matched() -> None:
    rows = variants()
    assert [name for name, _, _ in rows] == [name for name, _, _ in LADDER]
    base = ablation_params(rows[0][2])
    for (_, _, before), (_, _, after), (_, _, change) in zip(rows[:-1], rows[1:], LADDER[1:], strict=True):
        for key, value in change.items():
            assert getattr(after, key) == value and getattr(before, key) != value
        assert abs(ablation_params(after) - base) / base < 0.01


def test_f5_takes_the_largest_size_that_fits_the_hours_the_memory_and_the_data() -> None:
    measured = {
        "small": {"params_non_embedding": 20e6, "tokens_per_s": 40_000.0, "vram_gb": 2.0},
        "medium": {"params_non_embedding": 40e6, "tokens_per_s": 20_000.0, "vram_gb": 3.0},
        "slow": {"params_non_embedding": 80e6, "tokens_per_s": 10_000.0, "vram_gb": 4.0},  # 44 h
        "huge_vram": {"params_non_embedding": 60e6, "tokens_per_s": 1e6, "vram_gb": 6.0},
        "out_of_memory": {"params_non_embedding": 70e6, "failed": "exit code 1"},
    }
    name, chosen = choose(measured, train_tokens=2_000_000_000)
    assert name == "medium" and chosen["tokens"] == 800e6 and chosen["hours"] <= BUDGET_HOURS
    assert choose(measured, train_tokens=500_000_000)[0] == "small"  # medium needs more tokens than exist


def test_gpu_hours_count_a_paused_job_once_at_its_largest_total(tmp_path: Path) -> None:
    lines = [
        {"run_id": "f3-a", "stage": "F3", "outcome": "stopped", "gpu_seconds_total": 1800.0},
        {"run_id": "f3-a", "stage": "F3", "outcome": "done", "gpu_seconds_total": 3600.0},
        {"run_id": "f4-b", "stage": "F4", "outcome": "done", "gpu_seconds_total": 1800.0},
        {"run_id": "judge", "stage": "eval", "outcome": "done", "gpu_seconds_total": 7200.0},
    ]
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    totals = gpu_hours(ledger)
    assert totals["jobs"]["f3-a"] == {"stage": "F3", "outcome": "done", "gpu_hours": 1.0}
    assert totals["stages"] == {"F3": 1.0, "F4": 0.5, "eval": 2.0}
    assert (totals["pretraining"], totals["other"]) == (1.5, 2.0)


def test_the_run_table_lists_only_finished_training_runs(tmp_path: Path) -> None:
    """`forge.report runs` failed on the Lighthouse scores' summary.json, which has no config."""
    model = {"n_layer": 2, "d_model": 64}
    final = {"val_loss": 1.0, "val_bpb": 0.5}
    summary = {
        "run_id": "",
        "stage": "F2",
        "params_non_embedding": 1,
        "tokens": 2,
        "gpu_hours": 0.1,
        "train_flops": 3.0,
        "final": final,
        "best_val_loss": 1.0,
    }
    for name, has_config, last in [
        ("f2-done", True, final),
        ("lighthouse", False, final),
        ("f5-m1-throughput-test", True, final),
        ("f5-stopped", True, None),
    ]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps(summary | {"run_id": name, "final": last}))
        if has_config:
            (tmp_path / name / "config.json").write_text(json.dumps({"model": model}))
    assert [row["run_id"] for row in run_table(tmp_path)] == ["f2-done"]


def test_measuring_bits_per_byte_on_the_gpu_asks_the_assistant_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`forge.report bpb --device cuda` took the lock without asking, so while the app held the GPU it
    waited an hour and failed (round 4 review, finding 16)."""
    import contextlib
    import sys

    from forge import report
    from forge.gpulock import GpuLock

    asked: list[str] = []

    @contextlib.contextmanager
    def held(_self: GpuLock, job: str, timeout: float = 0.0) -> Generator[None]:
        asked.append(job)
        yield

    monkeypatch.setattr(GpuLock, "held", held)
    monkeypatch.setattr(GpuLock, "acquire", lambda *_a, **_k: pytest.fail("took the lock without asking"))
    monkeypatch.setattr(report, "full_bpb", lambda *_a: {"bpb": 1.0})
    monkeypatch.setattr(sys, "argv", ["report", "bpb", "--run", str(tmp_path / "f5-x"), "--device", "cuda"])
    report.main()
    assert asked == ["bpb f5-x"]


def test_hellaswag_on_the_gpu_asks_the_assistant_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The HellaSwag evaluation took the lock without asking too, so with a model loaded in the app it
    waited an hour and failed (round 5, row 5.4: the 4.16 fix missed this entry point)."""
    import contextlib
    import sys

    from forge import hellaswag
    from forge.gpulock import GpuLock

    asked: list[str] = []

    @contextlib.contextmanager
    def held(_self: GpuLock, job: str, timeout: float = 0.0) -> Generator[None]:
        asked.append(job)
        yield

    monkeypatch.setattr(GpuLock, "held", held)
    monkeypatch.setattr(GpuLock, "acquire", lambda *_a, **_k: pytest.fail("took the lock without asking"))
    monkeypatch.setattr(hellaswag, "run_eval", lambda *_a: {"acc": 0.25})
    monkeypatch.setattr(hellaswag.netguard, "install", lambda: None)
    monkeypatch.setattr(sys, "argv", ["hellaswag", "--run", str(tmp_path / "f5-x"), "--device", "cuda"])
    hellaswag.main()
    assert asked == ["hellaswag f5-x"]
