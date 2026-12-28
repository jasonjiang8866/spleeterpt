"""Overlap-add regression tests with no external audio or weights."""

from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

from spleeterpt import streaming
from spleeterpt.audio import separate
from spleeterpt.checkpoint import FORMAT_VERSION, atomic_save
from spleeterpt.cli import main
from spleeterpt.config import ModelConfig
from spleeterpt.model import Spleeter


def reference(frames, hop):
    width, count = frames.shape[-2:]
    return F.fold(
        frames,
        output_size=(1, count * hop + width - hop),
        kernel_size=(1, width),
        stride=(1, hop),
    ).flatten(1)


@pytest.mark.parametrize("count", [1, 64, 65, 66, 67, 68, 92, 128, 129, 130, 133, 769])
def test_fold_order_and_compact_storage(count, monkeypatch):
    width, hop, step = 128, 32, 64
    frames = torch.randn(10, count, width, generator=torch.Generator().manual_seed(417)).transpose(
        1, 2
    )
    expected = reference(frames, hop)
    calls = []
    fold = streaming._fold

    def record(x, stride):
        calls.append(x.shape[-1])
        return fold(x, stride)

    monkeypatch.setattr(streaming, "_fold", record)
    history = tail = previous = None
    for start in range(0, count, step):
        chunk = frames[..., start : start + step]
        actual = chunk.shape[-1]
        last = start + actual == count
        calls.clear()
        block, history = streaming._synthesize(chunk, hop, history, "frames", last=last)
        assert calls == [actual] + ([3 + min(3, actual)] if start else [])
        # Check every sample, including the untrimmed tail on the final block.
        size = block.shape[1] if last else actual * hop
        target = expected[:, start * hop : start * hop + size]
        assert torch.equal(block[:, :size].view(torch.int32), target.view(torch.int32))
        if last:
            assert history is None
        else:
            assert history.is_contiguous()
            assert history.untyped_storage().nbytes() == 10 * width * 3 * 4
            assert history.untyped_storage().data_ptr() != frames.untyped_storage().data_ptr()
            assert torch.equal(history, chunk[..., -3:])

        # Rebuild the pre-option implementation independently.
        old = reference(chunk, hop)
        if previous is not None:
            old[:, : width - hop] += previous
        previous = old[:, actual * hop :].clone()
        legacy, tail = streaming._synthesize(chunk, hop, tail, "tail", last=last)
        assert torch.equal(legacy.view(torch.int32), old.view(torch.int32))
        assert (tail is None) == last


def test_summed_tail_can_lose_low_bits():
    # Four overlapping contributions at one boundary, in FP32.
    frames = torch.zeros(1, 128, 65)
    for i, value in enumerate((1.0, 1.0, -(2.0**25), 2.0**25)):
        frames[0, (3 - i) * 32, 61 + i] = value
    expected = reference(frames, 32)[0, 64 * 32]
    values = {}
    for mode in ("tail", "frames"):
        _, state = streaming._synthesize(frames[..., :64], 32, None, mode, last=False)
        joined, _ = streaming._synthesize(frames[..., 64:], 32, state, mode, last=True)
        values[mode] = joined[0, 0]
    assert values["frames"] == expected
    assert values["tail"] != expected


@pytest.mark.parametrize("stems", [2, 4, 5])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires a real CUDA device"
            ),
        ),
    ],
)
@pytest.mark.parametrize("channels, final_count", [(1, 1), (2, 2), (2, 3), (2, 28)])
def test_frame_iterator(tiny_config, stems, device, channels, final_count):
    preset = ModelConfig.preset(stems)
    config = replace(
        tiny_config,
        instruments=preset.instruments,
        encoder_activation=preset.encoder_activation,
        decoder_activation=preset.decoder_activation,
        mask_activation=preset.mask_activation,
    )
    torch.manual_seed(2)
    model = Spleeter(config).to(device)
    step = config.segment_frames * config.hop_length
    length = 2 * step - config.n_fft + (final_count - 1) * config.hop_length + 1
    audio = torch.randn(channels, length) * 0.1
    for seam in (step - config.n_fft, 2 * step - config.n_fft):
        audio[:, seam - 1 : seam + 2] = 0.8
    expected = separate(model, audio.expand(2, -1))
    blocks = list(streaming.separate_iter(model, audio, overlap_add="frames"))
    assert len(blocks) == 3
    for name, target in expected.items():
        actual = torch.cat([block[name] for block in blocks], dim=-1)
        assert actual.shape == (2, length)
        torch.testing.assert_close(actual, target, atol=2e-6, rtol=1e-5)


def test_frame_file_and_cli(tiny_config, tmp_path, monkeypatch):
    model = Spleeter(tiny_config)
    source = tmp_path / "input.wav"
    sf.write(source, np.random.default_rng(9).normal(0, 0.1, (8193, 2)), 8000, subtype="FLOAT")
    checkpoint = tmp_path / "model.pt"
    atomic_save(
        {
            "format_version": FORMAT_VERSION,
            "config": tiny_config.to_dict(),
            "model": model.state_dict(),
        },
        checkpoint,
    )
    modes = []
    synthesize = streaming._synthesize

    def observe(frames, hop, carry, overlap_add, *, last):
        modes.append(overlap_add)
        return synthesize(frames, hop, carry, overlap_add, last=last)

    monkeypatch.setattr(streaming, "_synthesize", observe)
    args = [
        "separate",
        str(source),
        "--checkpoint",
        str(checkpoint),
        "--device",
        "cpu",
        "--output",
        str(tmp_path / "cli"),
    ]
    with pytest.raises(ValueError, match="requires --bounded-memory"):
        main([*args, "--overlap-add", "frames"])
    main([*args, "--bounded-memory", "--overlap-add", "frames"])
    assert modes == ["frames"] * 5
    direct = streaming.separate_file(model, source, tmp_path / "direct", overlap_add="frames")
    for name, path in direct.items():
        assert sf.info(path).frames == 8193
        np.testing.assert_array_equal(
            sf.read(tmp_path / "cli" / f"{name}.wav")[0], sf.read(path)[0]
        )
    modes.clear()
    streaming.separate_file(model, source, tmp_path / "default")
    assert modes == ["tail"] * 5


def test_invalid_policy_cleanup(tiny_config, tmp_path):
    model = Spleeter(tiny_config)
    source = tmp_path / "mono.wav"
    sf.write(source, np.zeros(4096), 8000)
    with pytest.raises(ValueError, match="unknown overlap-add"):
        next(streaming.separate_iter(model, torch.ones(4000), overlap_add="bad"))
    with pytest.raises(ValueError, match="unknown overlap-add"):
        streaming.separate_file(model, source, tmp_path / "out", overlap_add="bad")
    assert list(tmp_path.iterdir()) == [source]
