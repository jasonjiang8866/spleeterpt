import hashlib
import importlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("compare_five_stem_reference")


def test_manifest_is_bound_to_existing_inputs_and_stem_order(study, monkeypatch, tmp_path):
    spec, hashes = study.checked_manifest()
    assert len(spec["case_order"]) * len(spec["instruments"]) == 25
    assert len(hashes) == 3
    assert spec["bytes"] == 61_713_720
    assert spec["sha256"] == "d4c50ed8848fac3846e29e80b35ac31ac276a2c6a0acfab85c4bce5ab98a4c9f"
    monkeypatch.setattr(study, "MANIFEST", tmp_path / "spec.json")
    spec["cases"]["silence"]["input_pcm_sha256"] = "0" * 64
    study.MANIFEST.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="inventory"):
        study.checked_manifest()


def test_frozen_pcm_requires_full_and_individual_hashes(study, tmp_path):
    a = np.arange(12, dtype="<f4").reshape(2, 6)
    stems = {"a": a, "b": -a}
    data = a.tobytes() + (-a).tobytes()
    spec = {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "case_order": ["x"],
        "instruments": ["a", "b"],
        "cases": {
            "x": {
                "samples": 6,
                "reference_sha256": {s: study.pcm_hash(t) for s, t in stems.items()},
            }
        },
    }
    path = tmp_path / "fixed.pcm"
    oracle = SimpleNamespace(separate=lambda _: stems)
    study.freeze(path, spec, {"x": None}, oracle)
    assert path.read_bytes() == data
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        study.freeze(path, spec, {"x": None}, oracle)
    assert study.fingerprint(spec, data)["matched"]
    assert not study.fingerprint(spec, bytes(len(data)))["matched"]
    with pytest.raises(ValueError, match="byte count"):
        study.fingerprint(spec, data[:-1])
    unpacked = study.unpack(data, spec)["x"]
    for stem, array in unpacked.items():
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, stems[stem])
    for bad in (data[1:], data + b"0", bytes([data[0] ^ 1]) + data[1:]):
        with pytest.raises(ValueError, match="digest or length"):
            study.unpack(bad, spec)
    spec["instruments"].reverse()
    with pytest.raises(ValueError, match="x/b"):
        study.unpack(data, spec)
    rejected = tmp_path / "new.pcm"
    with pytest.raises(ValueError, match="digest"):
        study.freeze(rejected, spec, {"x": None}, oracle)
    assert not rejected.exists()


def test_paired_masks_distinguish_moving_failures_and_use_each_reference_scale(study):
    frozen = np.zeros((2, 6), dtype=np.float32)
    local, output = frozen.copy(), frozen.copy()
    local[0, :2] = 3e-5
    output[0, 0] = 3e-5
    output[1, 1] = 2e-5
    row = study.paired(frozen, local, output)
    assert row["frozen"]["strict_failed_samples"] == row["local"]["strict_failed_samples"] == 2
    assert row["failed_both"] == row["failed_local_only"] == row["failed_frozen_only"] == 1
    assert row["output_pcm_sha256"] == study.pcm_hash(output)
    # A large reference value permits a larger absolute error at the same coordinate.
    local.fill(1)
    output.fill(1.00008)
    row = study.paired(frozen, local, output)
    assert row["failed_frozen_only"] == 12
    assert row["local"]["strict_failed_samples"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 3), "f"),
        np.zeros((1, 4), "f"),
        np.full((2, 4), np.inf, "f"),
        np.zeros((2, 4), "d"),
    ],
)
def test_no_truncation_broadcast_or_nonfinite_pcm(study, bad):
    a = np.zeros((2, 4), "f")
    with pytest.raises(ValueError, match="PCM"):
        study.paired(a, a, bad)
    with pytest.raises(ValueError, match="PCM"):
        study.paired(a, bad, a)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_score_each_cli_invocation_twice_without_rerunning(study, monkeypatch, device):
    calls = []
    audio = torch.zeros(2, 64)
    key = study.pcm_hash(audio.numpy())
    frozen = {s: audio.numpy() for s in study.STEMS}
    local = {s: v.copy() for s, v in frozen.items()}
    local["bass"][1, 4] = 3e-5

    def emit(directory):
        directory.mkdir()
        calls.append(directory.name)
        source = frozen if len(calls) == 1 else local
        for stem, data in source.items():
            sf.write(directory / f"{stem}.wav", data.T, 44100, subtype="FLOAT")

    def cuda(checkpoint, wav, root, mode, *, profile):
        assert profile == "fft64"
        emit(root / mode)

    def cpu(args):
        assert args[args.index("--device") + 1] == "cpu"
        assert ("--five-stem-cpu-precision" in args) == bool(calls)
        emit(Path(args[args.index("--output") + 1]))

    monkeypatch.setattr(study, "cli", cuda)
    monkeypatch.setattr(study, "cpu_cli", cpu)
    stream = io.BytesIO()
    result = study.compare_case(device, Path("model.pt"), audio, key, frozen, local, stream=stream)
    assert stream.getvalue() == b"".join(
        case[stem].tobytes() for case in (local, frozen, local) for stem in study.STEMS
    )
    assert calls == (["full", "bounded"] if device == "cuda" else ["default", "precision"])
    hashes = {s: key for s in study.STEMS}
    summary = study.summarize({"x": result}, {"cases": {"x": {"reference_sha256": hashes}}}, device)
    assert summary["reference_hash_matches"] == summary["reference_waveforms_in_tolerance"] == 4
    first, second = summary["modes"].values()
    assert first["passed_frozen"] == second["passed_local"] == 5
    assert first["passed_local"] == second["passed_frozen"] == 4
    assert first["failed_local_only"] == second["failed_frozen_only"] == 1
    assert first["changed_verdicts"] == second["changed_verdicts"] == 1
    with pytest.raises(ValueError, match="round trip"):
        study.compare_case(device, Path("model.pt"), audio, "0" * 64, frozen, local)
    assert len(calls) == 2


def test_capture_isa_does_not_leak_into_local_replay(study, tmp_path, monkeypatch):
    args = SimpleNamespace(action="cpu", reference=tmp_path / "absent.pcm")
    monkeypatch.setenv("TF_ENABLE_ONEDNN_OPTS", "0")
    monkeypatch.setenv("ONEDNN_MAX_CPU_ISA", "AVX2")
    with pytest.raises(ValueError, match="only for freeze"):
        study.run(args)
    args.action = "freeze"
    monkeypatch.delenv("ONEDNN_MAX_CPU_ISA")
    with pytest.raises(ValueError, match="only for freeze"):
        study.run(args)
    monkeypatch.setenv("TF_ENABLE_ONEDNN_OPTS", "1")
    with pytest.raises(ValueError, match="TF_ENABLE_ONEDNN_OPTS"):
        study.run(args)


def test_independent_intel_replays_use_one_reference_and_consistent_mask_counts(study):
    spec, hashes = study.checked_manifest()
    root = study.ROOT / "docs/results/frozen-reference-20261215"
    reports = [
        json.loads((root / name).read_text()) for name in ("intel-cpu.json", "intel-6973p-c.json")
    ]
    assert len({r["environment"]["cpu_model"] for r in reports}) == 2
    for report in reports:
        assert report["device"] == "cpu" and report["gpu"] is None
        assert not report["release_eligible"] and not report["working_tree_modified"]
        assert report["source"] == spec["source"]
        assert report["tf_checkpoint_files"] == hashes
        assert report["manifest_sha256"] == study.digest(study.MANIFEST)
        assert report["frozen_sha256"] == spec["sha256"]
        assert report["thresholds"] == {"atol": study.ATOL, "rtol": study.RTOL}
        cal = report["calibration"]
        assert set(cal) == set(spec["case_order"])
        for name, case in cal.items():
            assert case["input_pcm_sha256"] == spec["cases"][name]["input_pcm_sha256"]
            assert case["local_sha256"] == reports[0]["calibration"][name]["local_sha256"]
            assert set(case["modes"]) == set(study.CPU_MODES)
            for rows in case["modes"].values():
                assert set(rows) == set(study.STEMS)
                for row in rows.values():
                    for side in ("frozen", "local"):
                        n = row[side]["strict_failed_samples"]
                        assert n == row["failed_both"] + row[f"failed_{side}_only"]
                        assert (n == 0) == (row[side]["max_tolerance_ratio"] <= 1)
        assert report["summary"] == study.summarize(cal, spec, "cpu")


def test_cross_gpu_scores_verified_and_mixed_devices_rejected(study, tmp_path):
    replay = importlib.import_module("paired_replay")
    x = np.zeros((2, 6), dtype="<f4")
    y = x.copy()
    y[1, 3] = 3e-5
    data = {"x": {s: x for s in study.STEMS}}
    spec = {
        "case_order": ["x"],
        "cases": {
            "x": {"samples": 6, "reference_sha256": {s: study.pcm_hash(x) for s in study.STEMS}}
        },
        "instruments": study.STEMS,
    }

    def result(gpu, local, got):
        stream = tmp_path / ("ada" if gpu == replay.ADA else "blackwell")
        # A file with the exact transport layout, unrelated to any historical verdict.
        stream.write_bytes(b"".join(a.tobytes() for a in (local, got, got) for _ in study.STEMS))
        pcm = replay.read_pcm(stream, spec)
        rows = {
            "x": {
                "local_sha256": {s: study.pcm_hash(local) for s in study.STEMS},
                "reference_drift": {s: study.score(x, local)[0] for s in study.STEMS},
                "modes": {
                    mode: {s: study.paired(x, local, got) for s in study.STEMS}
                    for mode in study.MODES
                },
            }
        }
        report = {
            "calibration": rows,
            "summary": study.summarize(rows, spec, "cuda"),
            "source": {},
            "thresholds": {},
            "manifest_sha256": "same",
            "snapshot_sha256": "same",
            "environment": dict.fromkeys(
                ["torch", "cuda", "tensorflow", "numpy", "thread_settings"]
            ),
        }
        replay.replay(spec, data, report, pcm)
        return (
            {
                "gpu_id": gpu,
                "pod_id": gpu,
                "image": "same",
                "commit": "same",
                "frozen_sha256": "same",
                "global_volume_id": "same",
            },
            report,
            pcm,
        )

    a = result(replay.ADA, y, y)
    b = result(replay.MIG24, x, x)
    comp = replay.compare(data, a, b)
    assert comp["local_tf_hash_matches"] == 0
    assert comp["rows"][0]["full"]["failed_4090_only"] == 1
    assert comp["rows"][0]["full"]["prediction_delta"]["different_samples"] == 1
    assert comp["4090"]["modes"]["full"]["passed_local"] == 5
    assert comp["4090"]["modes"]["full"]["passed_frozen"] == 0
    with pytest.raises(ValueError, match="distinct"):
        replay.compare(data, a, a)
    a[0]["frozen_sha256"] = "other"
    with pytest.raises(ValueError, match="distinct"):
        replay.compare(data, a, b)
    a[1]["calibration"]["x"]["modes"]["bounded"]["bass"]["failed_frozen_only"] = 0
    with pytest.raises(ValueError, match="score mismatch"):
        replay.replay(spec, data, a[1], a[2])
