import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spleeterpt.model import SameConvTranspose2d, Spleeter

pytest.importorskip("tensorflow")


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_early_decoder")


@torch.inference_mode()
@pytest.mark.parametrize(
    "arm, scope",
    [
        ("native", None),
        ("block_1", None),
        ("block_2", None),
        ("both", None),
        ("both", {"drums"}),
        ("both", {"bass", "vocals", "other", "piano"}),
    ],
)
def test_widen_visits_only_selected_layers_and_restores(
    study, arm, scope, tiny_config, monkeypatch
):
    preset = tiny_config.preset(5)
    config = replace(
        tiny_config, instruments=preset.instruments, mask_activation=preset.mask_activation
    )
    model = Spleeter(config).eval()
    seen = {}
    original = SameConvTranspose2d.forward

    def observe(layer, x, *, wide=False):
        seen[layer] = wide
        return original(layer, x, wide=wide)

    monkeypatch.setattr(SameConvTranspose2d, "forward", observe)
    x = torch.randn(1, 2, config.segment_frames, config.frequency_bins)
    selected = study.ARMS[arm]
    with pytest.raises(RuntimeError, match="interrupt"), study.widen(model, selected, stems=scope):
        model(x)
        assert seen == {
            layer: i in selected and (scope is None or stem in scope)
            for stem, net in model.unets.items()
            for i, layer in enumerate(net.decoder)
        }
        raise RuntimeError("interrupt")
    seen.clear()
    model(x)
    assert len(seen) == 30 and not any(seen.values())


def test_threshold_crossings_are_paired_by_stem_channel_and_sample(study):
    before = {s: np.zeros((2, 5), dtype=bool) for s in ("bass", "drums")}
    after = {s: a.copy() for s, a in before.items()}
    before["bass"][0, 1] = before["drums"][0, 2] = True
    after["bass"][0, 2] = after["bass"][1, 1] = True
    assert study.transitions(before, after, [1, 2]) == {
        "target_fixed": 1,
        "target_introduced": 1,
        "outside_fixed": 1,
        "outside_introduced": 1,
    }


def test_drum_trace_includes_repaired_and_new_points_at_window_overlap(study, tiny_config):
    size = tiny_config.segment_frames * tiny_config.hop_length
    start = size - tiny_config.n_fft
    ref = np.zeros((2, size), dtype=np.float32)
    outputs = {key: ref.copy() for key in study.DRUM_ARMS}
    outputs["native"][1, start] = -2e-5
    outputs["drums_only"][0, start + 1] = 3e-5
    outputs["non_drums"][1, start] = -5e-6
    masks = {k: {"drums": np.abs(v) > study.ATOL} for k, v in outputs.items()}
    trace = study.drum_trace(ref, outputs, masks, tiny_config)
    assert list(zip(trace["channel"], trace["sample"])) == [(0, start + 1), (1, start)]
    assert trace["first_window"] == [0, 0] and trace["last_window"] == [1, 0]
    assert trace["signed_ratio"]["native"] == pytest.approx([0, -2])
    assert trace["signed_ratio"]["non_drums"] == pytest.approx([0, -0.5])


@pytest.mark.parametrize(
    "block6,head", [(False, False), (True, False), (False, True), (True, True)]
)
def test_native_drum_precision_scope(study, tiny_config, monkeypatch, block6, head):
    native = importlib.import_module("study_native_drum_tail")
    arm = {
        (False, False): "early_only",
        (True, False): "drum_block6",
        (False, True): "drum_head",
        (True, True): "drum_block6_head",
    }[block6, head]
    model = Spleeter(replace(tiny_config, instruments=tiny_config.preset(5).instruments)).eval()
    seen = {}

    def observe(layer, x, *, wide=False):
        seen[layer] = wide
        return x

    for net in model.unets.values():
        monkeypatch.setattr(type(net.output), "forward", observe)
        monkeypatch.setattr(type(net.decoder[-1]), "forward", observe)
    with native.precision(model, arm):
        for stem, net in model.unets.items():
            net.output(None)
            assert seen[net.output] == (stem == "drums" and head)
            for index, layer in enumerate(net.decoder):
                layer(None)
                assert seen[layer] == (index < 2 or (stem == "drums" and index == 5 and block6))
    for net in model.unets.values():
        for layer in (*net.decoder, net.output):
            layer(None)
            assert not seen[layer]


def test_block6_stage_comparison_uses_inclusive_global_frames_and_learned_bins(study):
    from study_drum_block6 import band_values

    frames = np.arange(24).reshape(4, 3, 2)
    assert np.array_equal(band_values(frames, 513, 514, 512, 2), frames[1:3, :2, :])
    for first, last, bins in ((511, 512, 2), (514, 516, 2), (514, 513, 2), (512, 513, 4)):
        with pytest.raises(ValueError, match="outside"):
            band_values(frames, first, last, 512, bins)
