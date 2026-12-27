"""Keep CPU, CUDA and per-waveform scoring independent."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_cuda_precision")


def test_reject_fallback(runner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runner.hardware("cpu", None) == ({}, None)
    with pytest.raises(ValueError):
        runner.hardware("cpu", "4090")
    with pytest.raises(RuntimeError, match="real CUDA"):
        runner.hardware("cuda", "blackwell")


def test_waveform_deltas_and_guards(runner):
    ref = np.zeros((2, 479832), np.float32)
    base = ref.copy()
    start, stop = runner.CORE
    base[0, start] = 3e-5
    pred = ref.copy()
    pred[1, stop] = -4e-5
    pred[0, 291384] = 5e-6
    score = runner.measure(base, pred, ref)
    assert score["fixed"] == score["new"] == score["failed"] == 1
    assert score["failed_l"] == 0
    assert score["windows"]["core"]["fixed"] == 1
    assert score["windows"]["core"]["failed"] == 0
    assert score["windows"]["support"]["new"] == 1
    assert "piano" not in score["windows"]
    assert score["left_ratios"]["291384"] == pytest.approx(0.5)
    assert score["worst"] == [1, stop]
    pred[0, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        runner.measure(base, pred, ref)


def test_score_all_paths_and_track_changes(runner, monkeypatch):
    frozen = {s: np.zeros((2, 8), dtype=np.float32) for s in runner.STEMS}
    local = {s: a.copy() for s, a in frozen.items()}
    local["vocals"][1, 0] = 1e-4
    calls = []

    def fake(probe, wave, mode):
        calls.append((probe, mode))
        out = {s: torch.zeros_like(wave) for s in frozen}
        if probe == "fft64":
            out["bass"][1, 2] = 2e-5
        if mode == "bounded" and probe == "all_tail":
            out["other"][1, 3] = 9e-5
        return out

    monkeypatch.setattr(runner, "predict", fake)
    scores = runner.score_case({p: p for p in runner.POLICIES}, torch.zeros(2, 8), frozen, local)
    assert calls == [(p, m) for m in runner.MODES for p in runner.POLICIES]
    for p in runner.POLICIES:
        for m in runner.MODES:
            path = scores[p][m]
            assert set(path) == set(frozen)
            assert path["vocals"]["local"]["failed"] == 1
            assert path["vocals"]["frozen"]["failed"] == 0
            assert path["bass"]["frozen"]["fixed"] == int(p != "fft64")
            assert path["other"]["local"]["new"] == int(m == "bounded" and p == "all_tail")
