"""Synthetic two-device reports exercise fail-closed calibration comparison."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("compare_cuda_precision")


def report(audit, gpu):
    spec, _ = audit.checked_manifest()
    data = {
        "study": "five-stem-cuda-precision-v1",
        "device": "cuda",
        "runtime": {
            "requested_gpu": gpu,
            "name": gpu,
            "device_count": 1,
            "capability": [8, 9] if gpu == audit.ADA else [12, 0],
            "total_memory_bytes": 24 * 1024**3,
        },
        "source_commit": "f" * 40,
        "source_modified": False,
        "script_sha256": hashlib.sha256(
            (audit.ROOT / "scripts/study_cuda_precision.py").read_bytes()
        ).hexdigest(),
        "driver": "test",
        "torch": "2.8.0+cu128",
        "cuda": "12.8",
        "tensorflow": "2.18.1",
        "numpy": "2.0.2",
        "tf_enable_onednn_opts": "0",
        "torch_threads": 2,
        "frozen_sha256": spec["sha256"],
        "verified_mp3_sha256": spec["source"]["audio_sha256"],
        "converted_sha256": spec["source"]["converted_sha256"],
        "upstream_commit": spec["source"]["upstream_commit"],
        "atol": 1e-5,
        "rtol": 1e-4,
        "holdout_opened": False,
        "release_eligible": False,
        "cases": {},
    }
    for name, c in spec["cases"].items():

        def digest(key, name=name):
            return hashlib.sha256(f"{gpu}.{name}.{key}".encode()).hexdigest()

        policies = {}
        data["cases"][name] = {
            "input": c["input_pcm_sha256"],
            "samples": c["samples"],
            "local": {s: digest(s) for s in audit.STEMS},
            "policies": policies,
        }
        for p in audit.POLICIES:
            policies[p] = {}
            for m in audit.MODES:
                stems = policies[p][m] = {}
                for s in audit.STEMS:
                    old = 2 if (name, s) == ("music_original", "drums") else 0
                    failed = old if p == "fft64" else 0
                    stems[s] = {
                        "hash": digest((p, m, s)),
                        **{
                            ref: {
                                "failed": failed,
                                "peak": 1.4 if failed else 0.7,
                                "fixed": old - failed,
                                "new": 0,
                            }
                            for ref in audit.REFS
                        },
                    }
    return data


def test_recompute_and_compare(audit):
    a, b = report(audit, audit.ADA), report(audit, audit.MIG24)
    result = audit.compare(a, b)
    assert result["candidate_passed"] and not result["release_eligible"]
    assert result["matching_local_tf_hashes"] == 0
    assert result["matching_device_hashes"][audit.CANDIDATE]["full"] == 0
    assert result["devices"]["4090"]["matching_full_bounded_hashes"]["fft64"] == 0
    original = result["devices"]["4090"]["policies"]["fft64"]["full"]["frozen"]
    assert original["passed"] == 24 and original["failed"] == 2
    assert (original["worst_case"], original["worst_stem"]) == ("music_original", "drums")
    b["candidate_passed"] = True
    b["cases"]["music_short"]["policies"][audit.CANDIDATE]["bounded"]["bass"]["local"].update(
        failed=1, new=1, peak=1.001
    )
    result = audit.compare(a, b)
    assert not result["candidate_passed"]
    assert result["devices"]["4090"]["candidate_passed"]
    row = result["devices"]["blackwell"]["policies"][audit.CANDIDATE]["bounded"]["local"]
    assert row["passed"] == 24 and row["fixed"] == 2 and row["new"] == 1
    with pytest.raises(ValueError):
        audit.compare(b, a)
    b["source_commit"] = "c" * 40
    with pytest.raises(ValueError, match="commits"):
        audit.compare(a, b)


@pytest.mark.parametrize(
    "field,value",
    [
        ("holdout_opened", True),
        ("release_eligible", 0),
        ("source_commit", "x" * 40),
        ("source_modified", True),
        ("script_sha256", "0" * 64),
        ("atol", 1e-4),
        ("frozen_sha256", "e" * 64),
        ("converted_sha256", "c" * 64),
        ("upstream_commit", "a" * 40),
        ("verified_mp3_sha256", "4" * 64),
        ("torch", "2.7"),
        ("tf_enable_onednn_opts", "1"),
        ("torch_threads", 4),
        ("driver", ""),
    ],
)
def test_reject_identity_drift(audit, field, value):
    r = report(audit, audit.ADA)
    r[field] = value
    with pytest.raises(ValueError):
        audit.validate(r, audit.ADA)


@pytest.mark.parametrize(
    "path,value",
    [
        ("samples", 1),
        ("input", "0" * 64),
        ("local.piano", "x" * 64),
        ("policies.all_tail", None),
        ("policies.fft64.bounded", None),
        ("policies.fft64.full.bass", None),
        ("policies.fft64.full.drums.hash", "a" * 63),
        ("policies.fft64.full.drums.frozen.peak", None),
        ("policies.fft64.full.drums.frozen.failed", -1),
        ("policies.fft64.full.drums.frozen.fixed", False),
        ("policies.fft64.full.drums.frozen.new", 1),
        ("policies.fft64.full.drums.frozen.peak", 1.0),
        ("policies.fft64.full.drums.frozen.peak", float("nan")),
    ],
)
def test_reject_incomplete_or_contradictory_reports(audit, path, value):
    r = report(audit, audit.ADA)
    target = r["cases"]["music_original"]
    *fields, last = path.split(".")
    for key in fields:
        target = target[key]
    if value is None:
        del target[last]
    else:
        target[last] = value
    with pytest.raises(ValueError):
        audit.validate(r, audit.ADA)


@pytest.mark.parametrize("error", ["same_hash", "invalid_fixed", "overflow"])
def test_reject_impossible_corrected_counts(audit, error):
    r = report(audit, audit.ADA)
    case = r["cases"]["music_original"]
    arms = case["policies"]
    prediction = arms[audit.CANDIDATE]["full"]["drums"]
    if error == "same_hash":
        prediction["hash"] = arms["fft64"]["full"]["drums"]["hash"]
    elif error == "invalid_fixed":
        prediction["frozen"].update(fixed=3, new=1)
    else:
        size = 2 * case["samples"]
        prediction["frozen"].update(new=size, failed=size, peak=2)
    with pytest.raises(ValueError):
        audit.validate(r, audit.ADA)


def test_pair_cli_exclusive_write(audit, tmp_path, monkeypatch):
    a, b, out = [tmp_path / f"{x}.json" for x in ("4090", "blackwell", "pair")]
    a.write_text(json.dumps(report(audit, audit.ADA)))
    b.write_text(json.dumps(report(audit, audit.MIG24)))
    monkeypatch.setattr(sys, "argv", ["compare", str(a), str(b), "--output", str(out)])
    audit.main()
    assert json.loads(out.read_bytes())["candidate_passed"]
    with pytest.raises(FileExistsError):
        audit.main()
    a.write_text('{"study": "first", "study": "second"}')
    with pytest.raises(ValueError, match="Duplicate"):
        audit.main()
