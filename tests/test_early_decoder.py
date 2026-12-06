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
@pytest.mark.parametrize("arm", ["native", "block_1", "block_2", "both"])
def test_widen_visits_only_selected_layers_and_restores(study, arm, tiny_config, monkeypatch):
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
    with pytest.raises(RuntimeError, match="interrupt"), study.widen(model, selected):
        model(x)
        assert seen == {
            layer: i in selected
            for net in model.unets.values()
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
