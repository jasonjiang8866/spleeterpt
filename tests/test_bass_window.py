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


def test_partial_logits_and_observer_use_actual_window(study, tiny_config):
    preset = tiny_config.preset(5)
    config = replace(tiny_config, instruments=preset.instruments, mask_activation="softmax")
    model = Spleeter(config).eval()
    wave = torch.randn(2, 3 * config.segment_frames * config.hop_length)
    seen = {}

    def observe(stage, stem, value):
        assert (stage, stem) not in seen
        seen[stage, stem] = value.detach().clone()

    study.window_pass(model, wave, observe=observe)
    native, seen = seen, {}
    shape = (1, config.segment_frames, config.frequency_bins, 2)
    study.window_pass(
        model,
        wave,
        stage="logits",
        values={"drums": np.full(shape, 2, np.float32)},
        observe=observe,
    )
    assert (seen["logits", "drums"] == 2).all()
    for stem in set(config.instruments) - {"drums"}:
        assert torch.equal(seen["logits", stem], native["logits", stem])
    logits = torch.stack([seen["logits", s] for s in config.instruments])
    for i, stem in enumerate(config.instruments):
        torch.testing.assert_close(seen["softmax", stem], logits.softmax(0)[i])


def test_four_frame_partition_matches_hann_support(study):
    # Import the study entry point that adds the stdlib recovery tools.
    importlib.import_module("study_drum_logits")
    frames = importlib.import_module("study_drum_frames")
    native = np.zeros((1, 512, 2, 2), dtype=np.float32)
    official = np.ones_like(native)
    four, rest = frames.split_logits(native, official, 512)
    assert np.array_equal(four + rest, official)
    np.testing.assert_array_equal(np.flatnonzero(four[0, :, 0, 0]), [50, 51, 52, 53])
    union, interior = frames.support()
    for i in sorted({n + d for n in (*union, *interior) for d in (-1, 0, 1)}):
        active = set(range(i // 1024 + 1, (i + 4095) // 1024 + 1))
        assert bool(active.intersection(frames.FRAMES)) == (union[0] <= i < union[1])
        assert active.issubset(frames.FRAMES) == (interior[0] <= i < interior[1])
