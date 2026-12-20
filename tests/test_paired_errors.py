"""Small synthetic controls, with no private waveform or vendor weights."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spleeterpt.audio import istft, stft
from spleeterpt.model import UNet

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("localize_paired_errors")


def test_require_both_modes_and_all_three_references_for_each_stem(study):
    ref = np.zeros((2, 5))

    def tracks():
        return {mode: {"drums": ref.copy()} for mode in ("local", "full", "bounded")}

    ada, blackwell = tracks(), tracks()
    for mode in ("full", "bounded"):
        ada[mode]["drums"][0] = [2e-5, 2e-5, 1.1e-5, 2e-5, 1e-5]
    ada["bounded"]["drums"][0, 1] = 0  # One mode passes.
    blackwell["local"]["drums"][0, 2] = 2e-6  # One reference rescues Ada.
    blackwell["full"]["drums"][0, 3] = -2e-5  # Also fails on Blackwell.
    got = study.stable_only("drums", {"drums": ref}, ada, blackwell)
    assert np.argwhere(got).tolist() == [[0, 0]]  # Equality at atol passes.
    with pytest.raises(ValueError):
        study.failures(ref, ref[:, :1])
    ref[1, 1] = np.nan
    with pytest.raises(ValueError):
        study.failures(ref, ref)


def test_signs_count_each_coordinate_once_and_exclude_zero_from_opposites(study):
    pred = {
        "drums": np.array([[2, 2, 2], [0, 0.1, 0.1]]) * 1e-5,
        "bass": np.array([[-2, 0.5, 0], [0, -0.2, 0.2]]) * 1e-5,
        "piano": np.array([[0, -1, 0], [0, 0, 0]]) * 1e-5,
    }
    ref = {s: np.zeros_like(x) for s, x in pred.items()}
    row = study.frozen_stats(ref, pred, *(study.failures(ref[s], pred[s]) for s in study.STEMS))
    assert row["both"] == 1 and row["either_lr"] == [3, 0]
    assert row["opposite"] == row["same"] == row["same_with_piano_opposite"] == 1
    assert row["same_span"] == [1, 2]
    assert row["both_pass"] == 3
    assert row["both_pass_opposite"] == row["both_pass_zero_product"] == 1


def test_peak_slides_one_hop_counts_both_channels_and_ignores_partial_tail(study):
    mask = np.zeros((2, 9), dtype=bool)
    assert study.peak_start(mask, hop=2) is None
    mask[0, 2:6] = True
    mask[1, 6:] = True
    assert study.peak_start(mask, hop=2) == 2  # Tied with the interval starting at 4.
    mask[0, 2] = False
    assert study.peak_start(mask, hop=2) == 4


@torch.inference_mode()
def test_prefix_bound_with_real_stft_unet_crops_and_hann_synthesis(study):
    # Preserve the six time strides and skip paths. Positive filters prevent
    # cancellation. One channel per block suffices to trace possible support.
    cfg = replace(study.CONFIG, filters=(1,) * 6, frequency_bins=64)
    n = 479832
    expected = study.suffix_support(n)
    assert expected == {"analysis_frame": 469, "synthesis_frame": 254, "sample": 256001}
    wave = torch.zeros(2, cfg.hop_length * cfg.segment_frames, dtype=torch.float64)
    wave[:, n:] = 1
    mag = stft(wave, cfg, inference=True).abs()[:, : cfg.segment_frames, : cfg.frequency_bins]
    assert int(mag.nonzero()[:, 1].min()) == expected["analysis_frame"]
    model = UNet(cfg).double().eval()
    for layer in model.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            layer.weight.fill_(0.1)
            layer.bias.zero_()
    logits = model(mag[None])[0, 0]
    assert int(logits.nonzero()[:, 0].min()) == expected["synthesis_frame"]
    # A DC component on every reachable frame isolates synthesis support.
    spec = torch.zeros(1, cfg.segment_frames, cfg.n_fft // 2 + 1, dtype=torch.complex128)
    spec[0, :, 0] = logits.any(dim=1).double()
    out = istft(spec, cfg, n)
    assert int(out.nonzero()[:, 1].min()) == expected["sample"]


def test_public_report_matches_the_offline_counts(study):
    import json

    root = ROOT / "docs/results/paired-20261219"
    analysis = json.loads((root / "error-localization.json").read_bytes())
    html = (root / "spleeterpt-50434612841.html").read_text(encoding="utf-8")
    data = json.loads(
        html.split('<script id="payload" type="application/json">')[1].split("</script>")[0]
    )
    assert data["commit"] == analysis["source_commit"]
    assert data["frozen_sha256"] == analysis["frozen_sha256"]
    assert data["regions"] == analysis["regions"]
    assert analysis["first_possible_suffix_effect"] == study.suffix_support(
        analysis["repeat_offset"]
    )
    assert not analysis["holdout_opened"] and not analysis["release_eligible"]
    rows = {(r["case"], r["stem"], r["mode"], r["device"], r["reference"]): r for r in data["grid"]}
    assert len(rows) == len(data["grid"]) == 300
    for case, result in analysis["cases"].items():
        for mode, metrics in result["frozen_4090"].items():
            failed = sum(metrics["either_lr"])
            assert metrics["opposite"] + metrics["same"] == failed
            total = 0
            for stem in study.STEMS:
                row = rows[case, stem, mode, "4090", "frozen"]
                assert row["failed"] == sum(metrics[stem + "_lr"])
                assert row["channels_times_frames"] == metrics["both_pass"] + failed
                total += row["failed"]
            assert total - metrics["both"] == failed
    target = next(r for r in data["regions"] if r["identical_stem_masks"])
    assert target["range"] == [201728, 203776]
    assert target["original"]["either_lr"] == target["repeated"]["either_lr"] == [1144, 0]
    assert target["second_copy"]["either_lr"] == [0, 0]
