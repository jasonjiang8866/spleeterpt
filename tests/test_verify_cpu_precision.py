"""Independent replay of all v3 inference paths without private inputs or a GPU."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spleeterpt.model import Spleeter


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("verify_cpu_precision")


@torch.inference_mode()
def test_independent_cpu_replay(replay, tiny_config):
    study = importlib.import_module("study_cuda_precision")
    config = replace(
        tiny_config,
        instruments=replay.STEMS,
        sample_rate=44100,
        mask_activation="softmax",
        encoder_activation="elu",
        decoder_activation="elu",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(79)
        model = Spleeter(config).eval()
        wave = torch.rand(2, config.segment_samples + 31) * 0.1
    probes = {p: study.FiveStemPrecision(model, p) for p in replay.POLICIES}
    ref = {s: wave.numpy() for s in replay.STEMS}
    policies, _ = study.score_case(probes, wave, ref, ref, "cpu")
    case = {"samples": wave.shape[-1], "policies": policies}
    counts = replay.verify_case(model, wave, ref, case)
    assert set(counts) == {"fft64", "all_tail", "d6_piano_drums"}
    for row in counts.values():
        assert set(row) == {"full", "bounded", "bounded_frames", "padded", "padded_frames"}
        for mode, tally in row.items():
            fields = {"verified", "passed_frozen", "failed"}
            if mode != "full":
                fields.update({"exact", "at_joins", "elsewhere"})
            assert set(tally) == fields and all(type(n) is int for n in tally.values())
            assert tally["verified"] == 5

    row = policies["fft64"]
    row["bounded"]["drums"]["vs_full"]["at_joins"] += 1
    with pytest.raises(ValueError, match="Overlap"):
        replay.verify_case(model, wave, ref, case)
    row["full"]["drums"]["frozen"]["fixed"] = False  # JSON false differs from 0
    with pytest.raises(ValueError, match="Frozen score"):
        replay.verify_case(model, wave, ref, case)
    row["full"]["drums"]["hash"] = "0" * 64
    with pytest.raises(ValueError, match="PCM"):
        replay.verify_case(model, wave, ref, case)
    del row["padded_frames"]
    with pytest.raises(ValueError, match="coverage"):
        replay.verify_case(model, wave, ref, case)


def test_frozen_windows_and_signed_zeros(replay):
    study = importlib.import_module("study_cuda_precision")
    ref = np.zeros((2, 479832), dtype=np.float32)
    base, output = ref.copy(), ref.copy()
    base[0, replay.CORE[0]] = 0.01
    output[1, replay.CORE[0] + 1] = 0.02
    output[0, 291384] = 0.01
    score = replay.frozen_score(base, output, ref)
    assert score == study.measure(base, output, ref)
    assert (score["fixed"], score["new"], score["worst"]) == (1, 2, [1, replay.CORE[0] + 1])

    first = np.zeros((2, 1044482), dtype=np.float32)
    other = first.copy()
    other[0, [520191, 520192, 523263, 523264, -1]] = -0.0
    assert replay.bit_changes(first, other) == {"at_joins": 3, "elsewhere": 2}
