"""Synthetic controls for the five-stem synthesis batch probe."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    mod = importlib.import_module("probe_synthesis_batches")
    small = SimpleNamespace(n_fft=16, hop_length=4, segment_frames=8, instruments=range(5))
    monkeypatch.setattr(mod, "CONFIG", small)
    monkeypatch.setattr(mod.ModelConfig, "preset", staticmethod(lambda stems: small))
    return mod


@pytest.mark.parametrize("pad,expected", [(False, [8, 8, 5]), (True, [8, 8, 8])])
def test_last_inverse_shape_and_crop(probe, monkeypatch, pad, expected):
    spec = torch.arange(21).view(1, 1, 21, 1).expand(5, 2, 21, 9).to(torch.complex64)
    calls = []

    def inverse(x, *, n):
        calls.append(x.size(-2))
        assert n == 16
        if pad and len(calls) == 3:
            assert torch.count_nonzero(x[..., 5:, :]) == 0
        return x.real[..., :1].expand(*x.shape[:-1], n)

    monkeypatch.setattr(torch.fft, "irfft", inverse)
    frames = probe.block_inverse(spec, 8, pad=pad)
    assert calls == expected
    assert frames.shape == (5, 2, 21, 16)
    assert torch.equal(frames[..., 0], spec.real[..., 0])


@pytest.mark.parametrize("samples", [1, 16, 17, 64, 65])
def test_fixed_three_frame_control(probe, samples):
    result = probe.run(samples, "cpu")
    assert result["output_scalars"] == 10 * samples
    fixed = result["results"]["fixed"]
    assert fixed["inverse_changes"] == 0
    assert fixed["frames"] == {"at_joins": 0, "elsewhere": 0}
    assert fixed["tail"]["elsewhere"] == 0
    if samples == 65:
        assert result["blocks"] == [8, 8, 5]
        assert result["joins"] == [(16, 28), (48, 60)]
        assert fixed["tail"]["at_joins"] > 0


def test_identify_changes_outside_overlap(probe, monkeypatch):
    def perturb(spec, size, *, pad):
        # Start with exactly the full transform on every backend.
        frames = torch.fft.irfft(spec, n=probe.CONFIG.n_fft)
        if not pad:
            # One frame sample lies outside both joins after the leading crop.
            frames[0, 0, 4, 3] += 1
        return frames

    monkeypatch.setattr(probe, "block_inverse", perturb)
    result = probe.run(65, "cpu")["results"]
    assert result["native"]["inverse_changes"] == 1
    assert result["native"]["inverse_by_block"] == [1, 0, 0]
    assert result["native"]["windowed_by_block"] == [1, 0, 0]
    assert result["native"]["refold"]["elsewhere"] == 1
    for mode in ("frames", "tail"):
        assert result["native"][mode]["elsewhere"] == 1
        assert result["native"][mode + "_vs_refold"]["elsewhere"] == 0
    assert result["fixed"]["frames"]["elsewhere"] == 0


def test_counter_rejects_invalid_comparisons(probe):
    a = torch.zeros(4)
    b = torch.tensor([-0.0, 1.0, 1.0, 0.0])
    assert probe.changes(a, b, [(1, 3)]) == {"at_joins": 2, "elsewhere": 1}
    for bad in (a.double(), a[:2], a + float("nan")):
        with pytest.raises(ValueError):
            probe.changes(a, bad)


def test_fixed_portable_bytes_and_reference(probe):
    import hashlib
    import struct

    spec = probe.spectrum(21, portable=True)
    again = probe.spectrum(21, portable=True)
    assert torch.equal(spec, again)
    assert spec.imag[..., 0].count_nonzero() == spec.imag[..., -1].count_nonzero() == 0
    pairs = torch.view_as_real(spec)
    assert (pairs * 2**23).trunc().equal(pairs * 2**23)
    raw = struct.pack(f"<{pairs.numel()}f", *pairs.flatten().tolist())
    result = probe.run(65, "cpu", portable=True)
    assert result["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["fixture"] == "uniform-q23"
    for row in result["results"].values():
        assert row["frames_vs_refold"] == {"at_joins": 0, "elsewhere": 0}
        assert row["tail_vs_refold"]["elsewhere"] == 0
