import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spleeterpt.audio import separate
from spleeterpt.model import Spleeter

pytest.importorskip("tensorflow")


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_bass_window")


def test_frozen_targets_and_score_transitions(study):
    _, _, anchors = study.frozen_case()
    assert len(anchors) == 199
    assert (anchors.min(), anchors.max()) == (1012857, 1013686)
    assert (anchors.min() // 1024 + 1, (anchors.max() + 4096) // 1024) == (990, 993)
    ref = {"bass": np.zeros((2, 4)), "drums": np.zeros((2, 4))}
    output = {name: arr.copy() for name, arr in ref.items()}
    output["bass"][0, :2] = [-2 * study.ATOL, study.ATOL]
    rows, prev = study.score(ref, output, [0, 1], None)
    assert rows["bass"]["target_signed_error_over_tolerance"] == [-2, 1]
    assert rows["bass"]["target_failed"] == rows["bass"]["failed"] == 1
    output["bass"][0, 0] = 0
    output["bass"][1, 3] = output["drums"][1, 1] = study.ATOL * 2
    rows, _ = study.score(ref, output, [0, 1], prev)
    assert rows["bass"]["target_failed"] == 0
    assert rows["bass"]["fixed_vs_previous"] == rows["bass"]["introduced_vs_previous"] == 1
    assert rows["drums"]["introduced_vs_previous"] == 1
    output["drums"][1, 3] = np.nan
    with pytest.raises(ValueError, match="Invalid intervention waveform"):
        study.score(ref, output, [0, 1], prev)


def test_window_substitution_preserves_neighbors_and_removes_hooks(study, tiny_config):
    torch.manual_seed(2331)
    preset = tiny_config.preset(5)
    config = replace(
        tiny_config, instruments=preset.instruments, mask_activation=preset.mask_activation
    )
    model = Spleeter(config).eval()
    waveform = torch.randn(2, 3 * config.segment_frames * config.hop_length + 17)
    native = separate(model, waveform, wide_fft=True)
    captures = {}
    observed = study.window_pass(model, waveform, capture=captures)
    for stem in config.instruments:
        assert np.array_equal(native[stem].numpy(), observed[stem])
        assert len(captures[stem]) == 6
    shape = captures["magnitude"].shape
    values = {s: np.full(shape, 8 if s == "bass" else -8, np.float32) for s in config.instruments}
    altered = study.window_pass(model, waveform, stage="logits", values=values)
    start = config.segment_frames * config.hop_length - config.n_fft
    end = (2 * config.segment_frames - 1) * config.hop_length
    assert not np.array_equal(altered["bass"][:, start:end], observed["bass"][:, start:end])
    replay = study.window_pass(model, waveform)
    for stem in config.instruments:
        assert np.array_equal(altered[stem][:, :start], observed[stem][:, :start])
        assert np.array_equal(altered[stem][:, end:], observed[stem][:, end:])
        assert np.array_equal(replay[stem], observed[stem])
