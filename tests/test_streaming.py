from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
import torch

from spleeterpt.audio import read_audio, separate
from spleeterpt.checkpoint import FORMAT_VERSION, atomic_save
from spleeterpt.cli import main
from spleeterpt.config import ModelConfig
from spleeterpt.model import Spleeter
from spleeterpt.streaming import separate_file, separate_iter


def collect(model, audio):
    blocks = list(separate_iter(model, audio))
    assert all(
        0
        < next(iter(b.values())).shape[-1]
        <= model.config.segment_frames * model.config.hop_length
        for b in blocks
    )
    return {name: torch.cat([b[name] for b in blocks], dim=-1) for name in model.config.instruments}


@pytest.mark.parametrize("stems", [2, 4, 5])
@pytest.mark.parametrize("extension", ["zeros", "average"])
@pytest.mark.parametrize(
    "length",
    [1, 31, 32, 33, 127, 128, 129, 1919, 1920, 1921, 2047, 2048, 2049, 3967, 3968, 3969, 20609],
)
def test_matches_full_path(tiny_config, stems, extension, length):
    preset = ModelConfig.preset(stems)
    config = replace(
        preset,
        filters=tiny_config.filters,
        sample_rate=8000,
        n_fft=128,
        hop_length=32,
        segment_frames=64,
        frequency_bins=64,
        mask_extension=extension,
    )
    torch.manual_seed(41)
    model = Spleeter(config)
    audio = torch.randn(2, length) * 0.1
    # Explicit impulses beside model-window joins expose a shifted/missing carry.
    if length > 1921:
        audio[:, 1919:1922] = 0.8
    expected = separate(model, audio)
    actual = collect(model, audio)
    for name in expected:
        assert actual[name].shape == (2, length)
        torch.testing.assert_close(actual[name], expected[name], atol=2e-6, rtol=1e-5)
    if extension == "average":
        torch.testing.assert_close(sum(actual.values()), audio, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("stems", [2, 4, 5])
@pytest.mark.parametrize("length", [1, 1920, 1921, 4099])
def test_silence(tiny_config, stems, length):
    config = replace(tiny_config, instruments=ModelConfig.preset(stems).instruments)
    result = collect(Spleeter(config), torch.zeros(2, length))
    assert all(x.shape == (2, length) and x.count_nonzero() == 0 for x in result.values())


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("format", ["WAV", "FLAC"])
def test_file_and_cli(tiny_config, tmp_path, channels, format):
    model = Spleeter(tiny_config)
    source = tmp_path / f"input.{format.lower()}"
    sf.write(
        source,
        np.random.default_rng(1).normal(0, 0.1, (8193, channels)),
        8000,
        format=format,
        subtype="PCM_16",
    )
    expected = separate(model, read_audio(source, 8000))
    paths = separate_file(model, source, tmp_path / "out")
    for name, path in paths.items():
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        assert rate == 8000 and sf.info(path).subtype == "FLOAT"
        torch.testing.assert_close(torch.from_numpy(audio.T), expected[name], atol=2e-6, rtol=1e-5)
    with pytest.raises(FileExistsError):
        separate_file(model, source, tmp_path / "out")
    checkpoint = tmp_path / "model.pt"
    atomic_save(
        {
            "format_version": FORMAT_VERSION,
            "config": tiny_config.to_dict(),
            "model": model.state_dict(),
        },
        checkpoint,
    )
    main(
        [
            "separate",
            str(source),
            "--checkpoint",
            str(checkpoint),
            "--device",
            "cpu",
            "--output",
            str(tmp_path / "cli"),
            "--bounded-memory",
        ]
    )
    # Float WAV PEAK chunks may contain wall-clock timestamps; compare audio.
    np.testing.assert_array_equal(
        sf.read(tmp_path / "cli" / "vocals.wav")[0], sf.read(paths["vocals"])[0]
    )


def test_mono_iterator_and_inference_context(tiny_config):
    model = Spleeter(tiny_config)
    audio = torch.randn(4099)
    expected = separate(model, audio.expand(2, -1))
    for mono in (audio, audio[None]):
        actual = collect(model, mono)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], atol=2e-6, rtol=1e-5)
    iterator = separate_iter(model, audio)
    next(iterator)
    assert not torch.is_inference_mode_enabled()
    (torch.ones(1, requires_grad=True) * 2).sum().backward()
    iterator.close()


@pytest.mark.parametrize(
    "audio",
    [
        torch.zeros(2, 0),
        torch.zeros(3, 3),
        torch.zeros(1, 2, 3),
        torch.ones(2, 3, dtype=torch.int16),
        torch.full((2, 3), float("nan")),
        torch.full((2, 3), float("inf")),
    ],
)
def test_invalid_tensor(tiny_config, audio):
    with pytest.raises(ValueError):
        list(separate_iter(Spleeter(tiny_config), audio))


def test_file_validation_and_cleanup(tiny_config, tmp_path):
    model = Spleeter(tiny_config)
    source = tmp_path / "input.wav"
    output = tmp_path / "output"
    sf.write(source, np.zeros((100, 2)), 44100)
    with pytest.raises(ValueError, match="8000 Hz"):
        separate_file(model, source, output)
    sf.write(source, np.empty((0, 2)), 8000)
    with pytest.raises(ValueError, match="empty"):
        separate_file(model, source, output)
    sf.write(source, np.zeros((100, 3)), 8000)
    with pytest.raises(ValueError, match="mono/stereo"):
        separate_file(model, source, output)
    # Fail after at least one block was written, not just on preflight.
    audio = np.zeros((8193, 2), dtype="float32")
    audio[-1] = np.nan
    sf.write(source, audio, 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="NaN/Inf"):
        separate_file(model, source, output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == [source]


def test_file_read_and_fft_sizes_are_bounded(tiny_config, tmp_path, monkeypatch):
    from spleeterpt import streaming

    source = tmp_path / "long.wav"
    sf.write(source, np.zeros((tiny_config.segment_samples * 30 + 1, 2)), 8000)
    reads, fft_samples = [], []
    original_read, original_stft = sf.SoundFile.read, streaming.stft

    def read(self, frames=-1, *args, **kwargs):
        reads.append(frames)
        return original_read(self, frames, *args, **kwargs)

    def stft(audio, config):
        fft_samples.append(audio.shape[-1])
        return original_stft(audio, config)

    monkeypatch.setattr(sf.SoundFile, "read", read)
    monkeypatch.setattr(streaming, "stft", stft)
    separate_file(Spleeter(tiny_config), source, tmp_path / "out")
    assert len(reads) > 20 and len(fft_samples) == len(reads)
    assert 0 < min(reads) <= max(reads) <= tiny_config.segment_samples
    assert max(fft_samples) == tiny_config.segment_samples


@pytest.fixture
def five_stem_model(tiny_config):
    preset = ModelConfig.preset(5)
    cfg = replace(
        tiny_config,
        instruments=preset.instruments,
        encoder_activation=preset.encoder_activation,
        decoder_activation=preset.decoder_activation,
        mask_activation=preset.mask_activation,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return Spleeter(cfg)


@pytest.mark.parametrize("overlap_add", ["tail", "frames"])
@pytest.mark.parametrize("counts", [(28,), (64, 1), (64, 64), (64, 64, 5), (64, 63)])
def test_inverse_padding_only_changes_fft_batch(five_stem_model, counts, overlap_add, monkeypatch):
    from spleeterpt import streaming

    model = five_stem_model
    cfg = model.config
    length = (sum(counts) - 1) * cfg.hop_length - cfg.n_fft + 1
    audio = torch.randn(2, length, generator=torch.Generator().manual_seed(41)) * 0.1
    expected = separate(model, audio)
    irfft, synthesize = torch.fft.irfft, streaming._synthesize
    batches, folds = [], []

    def inverse(spec, **kwargs):
        actual = counts[len(batches)]
        batches.append(spec.clone())
        result = irfft(spec, **kwargs)
        # A nonfinite sentinel exposes any accidental use of the extra frames.
        result[..., actual:, :] = float("nan")
        return result

    def fold(frames, *args, **kwargs):
        folds.append(frames.shape[-1])
        assert torch.isfinite(frames).all()
        return synthesize(frames, *args, **kwargs)

    monkeypatch.setattr(torch.fft, "irfft", inverse)
    monkeypatch.setattr(streaming, "_synthesize", fold)
    # The default inverse remains native even with explicit analysis padding.
    options = {"fft_batch_policy": "pad-long-tail", "overlap_add": overlap_add}
    list(separate_iter(model, audio, **options))
    native = batches.copy()
    assert [spec.shape[-2] for spec in native] == list(counts)
    batches.clear()
    folds.clear()
    blocks = list(
        separate_iter(model, audio, synthesis_fft_batch_policy="pad-long-tail", **options)
    )
    assert folds == list(counts)
    for i, (original, padded, actual) in enumerate(zip(native, batches, counts, strict=True)):
        size = cfg.segment_frames if i else actual
        assert padded.shape == (5, 2, size, cfg.n_fft // 2 + 1)
        assert torch.equal(padded[..., :actual, :], original)
        assert padded[..., actual:, :].count_nonzero() == 0
    for name, target in expected.items():
        result = torch.cat([b[name] for b in blocks], -1)
        torch.testing.assert_close(result, target, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_padded_inverse_file_with_native_analysis(five_stem_model, tmp_path, monkeypatch, device):
    from spleeterpt import streaming

    model = five_stem_model.to(device)
    cfg = model.config
    length = 2 * cfg.segment_frames * cfg.hop_length + 17
    audio = torch.randn(2, length, generator=torch.Generator().manual_seed(17)) * 0.1
    source = tmp_path / "source.wav"
    sf.write(source, audio.T.numpy(), cfg.sample_rate, subtype="FLOAT")
    expected = separate(model, audio, wide_fft=True)
    stft, irfft = streaming.stft, torch.fft.irfft
    analysis, synthesis = [], []

    def observe_analysis(*args, **kwargs):
        spec = stft(*args, **kwargs)
        analysis.append(spec.shape[-2])
        return spec

    def observe_inverse(spec, **kwargs):
        synthesis.append(spec.shape[-2])
        return irfft(spec, **kwargs)

    monkeypatch.setattr(streaming, "stft", observe_analysis)
    monkeypatch.setattr(torch.fft, "irfft", observe_inverse)
    paths = separate_file(
        model,
        source,
        tmp_path / "out",
        wide_fft=True,
        fft_batch_policy="native",
        synthesis_fft_batch_policy="pad-long-tail",
        overlap_add="frames",
    )
    assert analysis == [64, 64, 5]
    assert synthesis == [64, 64, 64]
    for name, path in paths.items():
        result, rate = sf.read(path, dtype="float32")
        assert rate == cfg.sample_rate
        torch.testing.assert_close(torch.from_numpy(result.T), expected[name], atol=2e-6, rtol=1e-5)


def test_invalid_synthesis_policy(tiny_config, tmp_path):
    model = Spleeter(tiny_config)
    source = tmp_path / "input.wav"
    sf.write(source, np.zeros(4096), tiny_config.sample_rate)
    with pytest.raises(ValueError, match="unknown synthesis FFT"):
        next(separate_iter(model, torch.ones(4096), synthesis_fft_batch_policy="auto"))
    with pytest.raises(ValueError, match="unknown synthesis FFT"):
        separate_file(model, source, tmp_path / "out", synthesis_fft_batch_policy="invalid")
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real CUDA device")
@pytest.mark.parametrize("stems", [2, 4, 5])
def test_cuda_parity_and_input_guard(tiny_config, stems, monkeypatch):
    from spleeterpt import streaming

    preset = ModelConfig.preset(stems)
    config = replace(
        tiny_config,
        instruments=preset.instruments,
        encoder_activation=preset.encoder_activation,
        decoder_activation=preset.decoder_activation,
        mask_activation=preset.mask_activation,
    )
    model = Spleeter(config).cuda()
    window = config.segment_frames
    length = (10 * window + 28) * config.hop_length - config.n_fft
    audio = torch.randn(2, length)
    fft_frames = []
    original = streaming.stft

    def record(samples, config):
        fft_frames.append(1 + (samples.shape[-1] - config.n_fft) // config.hop_length)
        return original(samples, config)

    monkeypatch.setattr(streaming, "stft", record)
    expected, actual = separate(model, audio), collect(model, audio)
    assert fft_frames == [window] * 10 + [window if stems == 5 else 28]
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="CPU"):
        next(separate_iter(model, audio.cuda()))


def test_diagnostic_windows_match_emitted_blocks(tiny_config, monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    locate = importlib.import_module("parity_metrics").multiwindow_failure_locations
    length = 2 * tiny_config.segment_frames * tiny_config.hop_length + 1
    mask = {"silent": np.zeros((2, length), dtype=bool)}
    report = locate(mask, mask, tiny_config, length, length)
    blocks = separate_iter(Spleeter(tiny_config).eval(), torch.zeros(2, length))
    stops = np.cumsum([next(iter(block.values())).shape[-1] for block in blocks])
    assert stops.tolist() == [window["stop"] for window in report["output_windows"]]
