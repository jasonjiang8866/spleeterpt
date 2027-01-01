"""Keep CPU, CUDA and per-waveform scoring independent."""

import importlib
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_cuda_precision")


def test_reject_fallback(runner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runner.hardware("cpu", None) == ({}, None)
    with pytest.raises(ValueError):
        runner.hardware("cpu", "4090")
    with pytest.raises(RuntimeError, match="real CUDA"):
        runner.hardware("cuda", "blackwell")


@pytest.fixture
def gpu(runner, monkeypatch):
    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 1
    cuda.get_device_name.return_value = runner.ADA
    cuda.get_device_capability.return_value = (8, 9)
    cuda.get_device_properties.return_value.total_memory = 24 << 30
    probes = Mock(cuda=cuda)
    probes.__version__ = "2.8.0+cu128"
    probes.version.cuda = "12.8"
    probes.smi.return_value = "  580.00\n"
    monkeypatch.setattr(runner, "torch", probes)
    monkeypatch.setattr(runner.subprocess, "check_output", probes.smi)
    return probes


@pytest.mark.parametrize("target", ["4090", "blackwell"])
def test_cuda_preflight_both_devices(runner, gpu, target):
    from precision_status import CUDA_CHECKS

    cuda, driver = gpu.cuda, gpu.smi
    if target == "blackwell":
        cuda.get_device_name.return_value = runner.MIG24
        cuda.get_device_capability.return_value = (12, 0)
    stages = []
    runtime, version = runner.hardware("cuda", target, progress=stages.append)
    assert runtime == {
        "requested_gpu": cuda.get_device_name.return_value,
        "name": cuda.get_device_name.return_value,
        "device_count": 1,
        "capability": list(cuda.get_device_capability.return_value),
        "total_memory_bytes": 24 << 30,
    }
    assert version == "580.00"
    assert set(stages) <= set(CUDA_CHECKS)
    assert stages[-1] == "cuda-driver"
    driver.assert_called_once_with(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
        timeout=15,
    )
    assert runner.hardware("cuda", target) == (runtime, version)


@pytest.mark.parametrize(
    "override, value, expected",
    [
        ("__version__", "2.8.0+cpu", "cuda-torch"),
        ("version.cuda", "12.7", "cuda-runtime"),
        ("cuda.is_available.return_value", False, "cuda-available"),
        ("cuda.device_count.return_value", 0, "cuda-count-mismatch"),
        ("cuda.device_count.return_value", 2, "cuda-count-mismatch"),
        ("cuda.get_device_name.return_value", "other", "cuda-name-mismatch"),
        ("cuda.get_device_capability.return_value", (12, 0), "cuda-capability-mismatch"),
        ("cuda.get_device_properties.return_value.total_memory", 26 << 30, "cuda-memory-mismatch"),
        ("cuda.get_device_properties.side_effect", RuntimeError("private"), "cuda-memory"),
        ("cuda.get_device_capability.side_effect", RuntimeError("private"), "cuda-capability"),
        ("cuda.get_device_name.side_effect", RuntimeError("private"), "cuda-name"),
        ("cuda.device_count.side_effect", RuntimeError("private"), "cuda-count"),
        ("smi.side_effect", FileNotFoundError("private"), "cuda-driver-missing"),
        ("smi.side_effect", subprocess.CalledProcessError(1, "private"), "cuda-driver-exit"),
        ("smi.side_effect", subprocess.TimeoutExpired("private", 15), "cuda-driver-timeout"),
        ("smi.side_effect", PermissionError("private"), "cuda-driver"),
        ("smi.return_value", "  \n", "cuda-driver-empty"),
    ],
)
def test_cuda_failure_keeps_only_the_failed_check(runner, gpu, override, value, expected):
    from precision_status import CUDA_CHECKS

    gpu.configure_mock(**{override: value})
    stages = []
    with pytest.raises((RuntimeError, ValueError, OSError, subprocess.SubprocessError)):
        runner.hardware("cuda", "4090", progress=stages.append)
    assert stages[-1] == expected
    assert set(stages) <= set(CUDA_CHECKS)
    if not expected.startswith("cuda-driver"):
        gpu.smi.assert_not_called()


def test_waveform_deltas_and_guards(runner):
    ref = np.zeros((2, 479832), np.float32)
    base = ref.copy()
    start, stop = runner.CORE
    base[0, start] = 3e-5
    pred = ref.copy()
    pred[1, stop] = -4e-5
    pred[0, 291384] = 5e-6
    score = runner.measure(base, pred, ref)
    assert score["fixed"] == score["new"] == score["failed"] == 1
    assert score["failed_l"] == 0
    assert score["windows"]["core"]["fixed"] == 1
    assert score["windows"]["core"]["failed"] == 0
    assert score["windows"]["support"]["new"] == 1
    assert "piano" not in score["windows"]
    assert score["left_ratios"]["291384"] == pytest.approx(0.5)
    assert score["worst"] == [1, stop]
    pred[0, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        runner.measure(base, pred, ref)


def test_score_all_paths_and_track_changes(runner, monkeypatch):
    frozen = {s: np.zeros((2, 8), dtype=np.float32) for s in runner.STEMS}
    local = {s: a.copy() for s, a in frozen.items()}
    local["vocals"][1, 0] = 1e-4
    calls = []

    def fake(probe, wave, mode):
        calls.append((probe, mode))
        out = {s: torch.zeros_like(wave) for s in frozen}
        if probe == "fft64":
            out["bass"][1, 2] = 2e-5
        if mode == "bounded" and probe == "all_tail":
            out["other"][1, 3] = 9e-5
        return out

    monkeypatch.setattr(runner, "predict", fake)
    scores, costs = runner.score_case(
        {p: p for p in runner.POLICIES}, torch.zeros(2, 8), frozen, local, "cpu"
    )
    assert calls == [(p, m) for m in runner.MODES for p in runner.POLICIES]
    for p in runner.POLICIES:
        for m in runner.MODES:
            path = scores[p][m]
            assert costs[p][m]["seconds"] > 0
            assert costs[p][m]["peak_allocated_bytes"] is None
            assert set(path) == set(frozen)
            assert path["vocals"]["local"]["failed"] == 1
            assert path["vocals"]["frozen"]["failed"] == 0
            assert path["bass"]["frozen"]["fixed"] == int(p != "fft64")
            assert path["other"]["local"]["new"] == int(m == "bounded" and p == "all_tail")


def test_replay_routes_each_file_mode_and_keeps_cli_defaults(runner, monkeypatch):
    # Use a real WAV round trip for the mixture and each output, including signed zero.
    import soundfile as sf
    import verify_cuda_cli

    wave = torch.tensor([[0.0, 0.25], [-0.0, -0.5]])
    calls = []

    def write(probe, source, destination, *, wide_fft, overlap_add, synthesis_fft_batch_policy):
        assert probe == "probe" and wide_fft
        calls.append((destination.name, overlap_add, synthesis_fft_batch_policy))
        destination.mkdir()
        for stem in runner.STEMS:
            (destination / f"{stem}.wav").write_bytes(source.read_bytes())
        assert sf.info(source).subtype == "FLOAT"

    monkeypatch.setattr(runner, "separate_file", write)
    for mode in ("bounded", "bounded_frames", "padded", "padded_frames"):
        stems = runner.predict("probe", wave, mode)
        assert set(stems) == set(runner.STEMS)
        for tensor in stems.values():
            assert torch.equal(tensor.view(torch.int32), wave.view(torch.int32))
    with pytest.raises(ValueError, match="inference mode"):
        runner.predict("probe", wave, "frames")
    assert calls == [
        ("bounded", "tail", "native"),
        ("bounded_frames", "frames", "native"),
        ("padded", "tail", "pad-long-tail"),
        ("padded_frames", "frames", "pad-long-tail"),
    ]
    assert runner.MODES == ("full", "bounded", "bounded_frames", "padded", "padded_frames")
    assert verify_cuda_cli.MODES == ("full", "bounded")


def test_sync_and_reset_peak_for_each_cuda_measurement(runner, monkeypatch):
    events = []
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):

        def record(name=name):
            events.append(name)
            return 123

        monkeypatch.setattr(torch.cuda, name, record)
    monkeypatch.setattr(runner, "predict", lambda *args: events.append("predict"))
    for mode in runner.MODES:
        events.clear()
        _, timing = runner.timed_predict(None, None, mode, "cuda")
        assert timing["seconds"] > 0 and timing["peak_allocated_bytes"] == 123
        assert events == [
            "synchronize",
            "reset_peak_memory_stats",
            "predict",
            "synchronize",
            "max_memory_allocated",
        ]


def test_join_counts_are_bitwise_half_open_and_trimmed(runner):
    full = torch.zeros(2, 1_044_481)
    other = full.clone()
    # A signed zero in the first join and one sample at the final, cropped join.
    other[0, 520192] = -0.0
    other[1, 523263] = 0.1
    other[0, -1] = 0.1
    other[1, 520191] = 0.1
    other[0, 523264] = 0.1
    assert runner.differences(full, other) == {"at_joins": 3, "elsewhere": 2}
    assert runner.differences(full, full) == {"at_joins": 0, "elsewhere": 0}
    other[0, 1] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        runner.differences(full, other)


def test_5090_is_scoped_to_synthetic_spectra(runner, gpu):
    gpu.cuda.get_device_name.return_value = runner.RTX5090
    gpu.cuda.get_device_capability.return_value = (12, 0)
    gpu.cuda.get_device_properties.return_value.total_memory = 32 << 30
    with pytest.raises(ValueError):
        runner.hardware("cuda", "5090")
    actual, _ = runner.hardware("cuda", "5090", synthesis=True)
    assert actual["name"] == runner.RTX5090
    for prop, value in [
        ("get_device_capability.return_value", (8, 9)),
        ("get_device_name.return_value", runner.MIG24),
        ("get_device_properties.return_value.total_memory", 24 << 30),
    ]:
        original = gpu.cuda.get_device_properties.return_value.total_memory
        gpu.cuda.configure_mock(**{prop: value})
        with pytest.raises(ValueError):
            runner.hardware("cuda", "5090", synthesis=True)
        gpu.cuda.get_device_name.return_value = runner.RTX5090
        gpu.cuda.get_device_capability.return_value = (12, 0)
        gpu.cuda.get_device_properties.return_value.total_memory = original
