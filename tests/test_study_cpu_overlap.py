"""Check the fold intervention independently of the private experiment inputs."""

import importlib
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F


@pytest.fixture
def overlap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_cpu_overlap")


@pytest.mark.parametrize("count", [1, 8, 9, 16, 17, 21])
def test_same_frames_two_reductions(overlap, count):
    hop, width, step = 4, 16, 8
    frames = torch.randn(10, count, width, generator=torch.Generator().manual_seed(19)).transpose(
        1, 2
    )

    def fold(x):
        length = width + hop * (x.shape[-1] - 1)
        return F.fold(x, (1, length), (1, width), stride=(1, hop)).flatten(1)

    original = fold(frames)
    before = frames.clone()
    tails, history = overlap.replay(frames, hop=hop, block_size=step)
    assert overlap.same_bits(history, original)
    assert overlap.same_bits(before, frames)

    # A reference that emits complete blocks and carries only their residual tail.
    emitted = []
    carry = None
    for part in frames.split(step, dim=2):
        block = fold(part)
        if carry is not None:
            block[:, : width - hop] += carry
        emitted.append(block[:, : part.shape[-1] * hop])
        carry = block[:, part.shape[-1] * hop :]
    assert overlap.same_bits(tails, torch.cat([*emitted, carry], dim=1))
    outside = tails != original
    for start in range(step, count, step):
        outside[:, start * hop : start * hop + width - hop] = False
    assert not outside.any()


def test_window_coordinates_and_bits(overlap):
    assert overlap.boundaries(10000) == []
    assert overlap.boundaries(520193) == [(520192, 520193)]
    assert overlap.boundaries(1100000) == [(520192, 523264), (1044480, 1047552)]
    assert not overlap.same_bits(torch.tensor([-0.0]), torch.tensor([0.0]))
    with pytest.raises(ValueError, match="FP32"):
        overlap.same_bits(torch.zeros(1, dtype=torch.float64), torch.zeros(1))
    with pytest.raises(ValueError, match="geometry"):
        overlap.replay(torch.zeros(2, 16, 1), hop=3, block_size=8)
    with pytest.raises(ValueError, match="two blocks"):
        overlap.replay(torch.zeros(2, 16, 1), hop=4, block_size=2)


def test_reject_difference_before_fold(overlap, monkeypatch):
    def predict(probe, wave, mode):
        x = torch.zeros(1, 16, 1)
        if mode == "bounded":
            x[0, 5, 0] = 1
        return F.fold(x, (1, 16), (1, 16))

    monkeypatch.setattr(overlap, "predict", predict)
    native = F.fold
    with pytest.raises(ValueError, match="before overlap-add"):
        overlap.capture(None, None)
    assert F.fold is native
