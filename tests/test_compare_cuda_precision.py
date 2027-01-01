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
        "study": "five-stem-cuda-precision-v3",
        "overlap_add": {
            "bounded": "tail",
            "bounded_frames": "frames",
            "padded": "tail",
            "padded_frames": "frames",
        },
        "synthesis_fft_batch_policy": {
            "bounded": "native",
            "bounded_frames": "native",
            "padded": "pad-long-tail",
            "padded_frames": "pad-long-tail",
        },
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
            "performance": {
                p: {m: {"seconds": 0.25, "peak_allocated_bytes": 2**30} for m in audit.MODES}
                for p in audit.POLICIES
            },
        }
        for p in audit.POLICIES:
            policies[p] = {}
            for m in audit.MODES:
                stems = policies[p][m] = {}
                for s in audit.STEMS:
                    old = 2 if (name, s) == ("music_original", "drums") else 0
                    failed = old if p == "fft64" else 0
                    score = {
                        "failed": failed,
                        "peak": 1.4 if failed else 0.7,
                        "fixed": old - failed,
                        "new": 0,
                    }
                    guard = {"failed": 0, "peak": 0.2, "fixed": 0, "new": 0}
                    stems[s] = {
                        "hash": digest((p, m, s)),
                        **{
                            ref: {
                                **score,
                                "windows": {
                                    k: dict(score if k in ("core", "support") else guard)
                                    for k, (_, stop) in audit.WINDOWS.items()
                                    if stop <= c["samples"]
                                },
                            }
                            for ref in audit.REFS
                        },
                    }
                    if m != "full":
                        stems[s]["vs_full"] = {"at_joins": 0, "elsewhere": 1}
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


def test_padding_controls_exclude_only_multiwindow_and_disclose_counts_only(audit):
    raw = report(audit, audit.ADA)
    for case in raw["cases"].values():
        modes = case["policies"][audit.CANDIDATE]
        for a, b in (("padded", "bounded"), ("padded_frames", "bounded_frames")):
            for stem in audit.STEMS:
                modes[a][stem]["hash"] = modes[b][stem]["hash"]
    raw["cases"]["music_short"]["policies"][audit.CANDIDATE]["padded"]["drums"]["hash"] = "e" * 64
    row = raw["cases"]["music_multiwindow"]["policies"][audit.CANDIDATE]["padded"]["bass"]
    row.update(hash="a" * 64, vs_full={"at_joins": 3, "elsewhere": 7}, note="private")
    result = audit.validate(raw, audit.ADA)["synthesis_breakdown"][audit.CANDIDATE]
    assert result["single_window_waveforms"] == 20
    assert result["unchanged_by_padding"] == {"padded": 19, "padded_frames": 20}
    assert result["music_multiwindow"]["padded"]["bass"] == {
        "at_joins": 3,
        "elsewhere": 7,
        "failed": {"frozen": 0, "local": 0},
    }


def test_original_mix_windows_only_retain_numeric_aggregates(audit):
    a, b = report(audit, audit.ADA), report(audit, audit.MIG24)
    path = b["cases"]["music_original"]["policies"]["all_tail"]["bounded"]["bass"]
    score = path["local"]
    score.update(failed=1, new=1, peak=1.2, worst=[1, 202000], left_ratios={"202000": 1.2})
    score["windows"]["support"].update(
        failed=1, new=1, peak=1.2, failed_l=0, rms=0.3, hash=path["hash"], pcm="private"
    )
    result = audit.compare(a, b)
    for device, raw in (("4090", a), ("blackwell", b)):
        windows = result["devices"][device]["original_windows"]
        assert set(windows) == set(audit.POLICIES)
        for policy, modes in windows.items():
            assert set(modes) == {"full", "bounded", "bounded_frames", "padded", "padded_frames"}
            for mode, refs in modes.items():
                assert set(refs) == {"local", "frozen"}
                for ref, tracks in refs.items():
                    assert set(tracks) == set(audit.STEMS)
                    for stem, regions in tracks.items():
                        assert set(regions) == {"core", "support", "comparison"}
                        src = raw["cases"]["music_original"]["policies"][policy][mode][stem][ref]
                        for name, metrics in regions.items():
                            assert metrics == {
                                k: src["windows"][name][k]
                                for k in ("failed", "fixed", "new", "peak")
                            }
                            assert all(type(x) in (float, int) for x in metrics.values())
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize(
    "field,value",
    [
        ("failed", True),
        ("failed", -1),
        ("fixed", 2.0),
        ("fixed", 1),
        ("new", "0"),
        ("new", 1),
        ("new", 2**40),
        ("peak", False),
        ("peak", float("inf")),
        ("peak", float("nan")),
        ("peak", 1.1),
        ("peak", -0.1),
        ("peak", [0.7]),
    ],
)
def test_reject_invalid_window_metrics(audit, field, value):
    r = report(audit, audit.ADA)
    arms = r["cases"]["music_original"]["policies"]
    row = arms[audit.CANDIDATE]["bounded"]["drums"]["local"]
    row["windows"]["core"][field] = value
    with pytest.raises(ValueError):
        audit.validate(r, audit.ADA)


@pytest.mark.parametrize(
    "error",
    [
        "missing",
        "unknown",
        "piano",
        "oversized",
        "overlap",
        "sum",
        "peak",
        "low_peak",
        "changes",
        "same_hash",
    ],
)
def test_reject_inconsistent_window_coverage_or_counts(audit, error):
    r = report(audit, audit.ADA)
    arms = r["cases"]["music_original"]["policies"]
    score = arms["fft64"]["full"]["drums"]["frozen"]
    regions = score["windows"]
    if error == "missing":
        del regions["comparison"]
    elif error in ("unknown", "piano"):
        regions[error] = regions["core"].copy()
    elif error == "oversized":
        for row in (score, regions["support"], regions["core"]):
            row.update(failed=2 * (audit.CORE[1] - audit.CORE[0]) + 1)
    elif error == "overlap":
        regions["support"].update(failed=1)
    elif error == "sum":
        regions["comparison"].update(failed=1, peak=1.1)
    elif error == "peak":
        regions["core"]["peak"] = 1.5
    elif error == "low_peak":
        regions["core"]["peak"] = 1.3
    elif error == "changes":
        candidate = arms[audit.CANDIDATE]["full"]["drums"]["frozen"]
        candidate.update(failed=1, peak=1.1, fixed=1)
        for window in ("core", "support"):
            candidate["windows"][window].update(failed=1, peak=1.1, fixed=2, new=1)
    else:
        bass = arms[audit.CANDIDATE]["full"]["bass"]
        bass["hash"] = arms["fft64"]["full"]["bass"]["hash"]
        bass["frozen"]["windows"]["core"]["peak"] = 0.6
    with pytest.raises(ValueError):
        audit.validate(r, audit.ADA)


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


def make_exact(modes, mode, stem):
    import copy

    modes[mode][stem] = copy.deepcopy(modes["full"][stem])
    modes[mode][stem]["vs_full"] = {"at_joins": 0, "elsewhere": 0}


def test_exact_replay_is_independent_of_tf_and_cross_gpu_agreement(audit):
    a, b = report(audit, audit.ADA), report(audit, audit.MIG24)
    for raw in (a, b):
        for case in raw["cases"].values():
            modes = case["policies"][audit.CANDIDATE]
            for stem in audit.STEMS:
                make_exact(modes, "bounded_frames", stem)
        modes = raw["cases"]["music_multiwindow"]["policies"][audit.CANDIDATE]
        modes["bounded"]["bass"]["vs_full"] = {"at_joins": 2, "elsewhere": 0}
        make_exact(modes, "bounded", "piano")
    result = audit.compare(a, b)
    assert result["study"] == "five-stem-cuda-precision-pair-v3"
    assert result["synthesis_fft_batch_policy"] == a["synthesis_fft_batch_policy"]
    assert result["candidate_passed"] and result["candidate_frames_exact"]
    assert result["matching_device_hashes"][audit.CANDIDATE]["bounded_frames"] == 0
    counts = result["devices"]["4090"]["full_agreement"][audit.CANDIDATE]
    assert counts == {
        "bounded": {"exact": 1, "at_joins": 2, "elsewhere": 23},
        "bounded_frames": {"exact": 25, "at_joins": 0, "elsewhere": 0},
        "padded": {"exact": 0, "at_joins": 0, "elsewhere": 25},
        "padded_frames": {"exact": 0, "at_joins": 0, "elsewhere": 25},
        "restored": 24,
        "lost": 0,
        "padding_restored": 0,
        "padding_lost": 25,
    }
    # A tolerated difference on the second GPU must still count as lost agreement.
    modes = b["cases"]["music_multiwindow"]["policies"][audit.CANDIDATE]
    piano = modes["bounded_frames"]["piano"]
    piano.update(hash="1" * 64, vs_full={"at_joins": 0, "elsewhere": 1})
    b["candidate_frames_exact"] = True
    result = audit.compare(a, b)
    assert not result["candidate_frames_exact"] and result["candidate_passed"]
    assert result["devices"]["blackwell"]["full_agreement"][audit.CANDIDATE]["lost"] == 1
    piano["frozen"].update(failed=1, new=1, peak=1.01)
    assert not audit.compare(a, b)["candidate_passed"]


def test_padding_agreement_and_tf_tolerance_are_independent(audit):
    a, b = report(audit, audit.ADA), report(audit, audit.MIG24)
    for raw in (a, b):
        for case in raw["cases"].values():
            modes = case["policies"][audit.CANDIDATE]
            for stem in audit.STEMS:
                make_exact(modes, "padded_frames", stem)
    result = audit.compare(a, b)
    assert result["candidate_padded_frames_exact"] and not result["candidate_frames_exact"]
    assert result["candidate_padded_frames_passed"] and not result["release_eligible"]
    counts = result["devices"]["4090"]["full_agreement"][audit.CANDIDATE]
    assert counts["padding_restored"] == 25 and counts["padding_lost"] == 0
    assert result["matching_device_hashes"][audit.CANDIDATE]["padded_frames"] == 0

    # Exact streaming agreement with a full prediction that fails one of the TF references.
    modes = b["cases"]["music_short"]["policies"][audit.CANDIDATE]
    for mode in ("full", "padded_frames"):
        modes[mode]["piano"]["local"].update(failed=1, new=1, peak=1.2)
    b["candidate_padded_frames_passed"] = True
    result = audit.compare(a, b)
    assert result["candidate_padded_frames_exact"] and not result["candidate_padded_frames_passed"]
    assert not result["candidate_passed"] and not result["holdout_opened"]
    assert result["devices"]["4090"]["candidate_padded_frames_passed"]
    assert not result["devices"]["blackwell"]["candidate_padded_frames_passed"]

    # A tolerated difference must still fail bitwise agreement on the affected device.
    modes["padded_frames"]["piano"].update(hash="1" * 64, vs_full={"at_joins": 0, "elsewhere": 1})
    modes["padded_frames"]["piano"]["local"].update(failed=0, new=0, peak=0.8)
    b["candidate_padded_frames_exact"] = True
    result = audit.compare(a, b)
    assert not result["candidate_padded_frames_exact"] and result["candidate_padded_frames_passed"]
    assert not result["candidate_passed"]


def test_summarize_cuda_performance(audit):
    raw = report(audit, audit.ADA)
    raw["cases"]["music_multiwindow"]["performance"][audit.CANDIDATE]["padded_frames"] = {
        "seconds": 1.75,
        "peak_allocated_bytes": 2**31,
    }
    result = audit.validate(raw, audit.ADA)["performance"]
    for policy in audit.POLICIES:
        for mode in audit.MODES:
            changed = (policy, mode) == (audit.CANDIDATE, "padded_frames")
            assert result[policy][mode] == {
                "seconds": 2.75 if changed else 1.25,
                "peak_allocated_bytes": 2**31 if changed else 2**30,
            }


@pytest.mark.parametrize(
    "field,value",
    [
        ("seconds", True),
        ("seconds", 0),
        ("seconds", -0.1),
        ("seconds", "0.25"),
        ("seconds", float("inf")),
        ("seconds", float("nan")),
        ("seconds", 1e308),  # individually finite, not finite when summed
        ("peak_allocated_bytes", None),
        ("peak_allocated_bytes", True),
        ("peak_allocated_bytes", 0),
        ("peak_allocated_bytes", 0.5),
        ("peak_allocated_bytes", 24 * 1024**3 + 1),
        ("extra", "private"),
    ],
)
def test_reject_invalid_cuda_performance(audit, field, value):
    raw = report(audit, audit.ADA)
    for case in raw["cases"].values():
        case["performance"][audit.CANDIDATE]["padded_frames"][field] = value
    with pytest.raises(ValueError):
        audit.validate(raw, audit.ADA)


@pytest.mark.parametrize(
    "fault",
    ["v2", "padding", "missing_padding", "mode", "case", "policy", "time", "counts", "score"],
)
def test_reject_incomplete_or_contradictory_padded_evidence(audit, fault):
    raw = report(audit, audit.ADA)
    case = raw["cases"]["music_original"]
    modes = case["policies"][audit.CANDIDATE]
    if fault == "v2":
        raw["study"] = "five-stem-cuda-precision-v2"
    elif fault == "padding":
        raw["synthesis_fft_batch_policy"]["padded_frames"] = "native"
    elif fault == "missing_padding":
        del raw["synthesis_fft_batch_policy"]
    elif fault == "mode":
        del modes["padded_frames"]
    elif fault == "case":
        del case["performance"]
    elif fault == "policy":
        del case["performance"]["all_tail"]
    elif fault == "time":
        del case["performance"]["fft64"]["padded"]
    else:
        row = modes["padded_frames"]["bass"]
        row["hash"] = modes["bounded"]["bass"]["hash"]
        if fault == "counts":
            row["vs_full"]["elsewhere"] = 2
        else:
            row["local"]["windows"]["core"]["peak"] = 0.1
    with pytest.raises(ValueError):
        audit.validate(raw, audit.ADA)


@pytest.mark.parametrize(
    "fault",
    [
        "v1",
        "routing",
        "missing_mode",
        "counts",
        "extra",
        "negative",
        "bool",
        "float",
        "no_join",
        "oversize",
        "equal_hash",
        "equal_count",
        "full",
        "peak",
        "failures",
        "conflict",
    ],
)
def test_reject_inconsistent_frame_evidence(audit, fault):
    raw = report(audit, audit.ADA)
    modes = raw["cases"]["music_short"]["policies"][audit.CANDIDATE]
    row = modes["bounded_frames"]["piano"]
    counts = row["vs_full"]
    if fault == "v1":
        raw["study"] = "five-stem-cuda-precision-v1"
    elif fault == "routing":
        raw["overlap_add"]["bounded_frames"] = "tail"
    elif fault == "missing_mode":
        del modes["bounded_frames"]
    elif fault == "counts":
        del row["vs_full"]
    elif fault == "extra":
        counts["pcm"] = "private"
    elif fault == "no_join":
        counts["at_joins"] = 1
    elif fault == "equal_hash":
        row["hash"] = modes["full"]["piano"]["hash"]
    elif fault == "full":
        modes["full"]["piano"]["vs_full"] = counts
    elif fault == "peak":
        make_exact(modes, "bounded_frames", "piano")
        modes["bounded_frames"]["piano"]["local"]["peak"] = 0.86
    elif fault == "failures":
        row["local"].update(failed=2, new=2, peak=1.05)
    elif fault == "conflict":
        row["hash"] = modes["bounded"]["piano"]["hash"]
        counts["elsewhere"] = 2
    else:
        counts["elsewhere"] = {
            "negative": -1,
            "bool": True,
            "float": 1.0,
            "oversize": 2**30,
            "equal_count": 0,
        }[fault]
    with pytest.raises(ValueError):
        audit.validate(raw, audit.ADA)


def test_same_output_must_reproduce_original_window_scores(audit):
    data = report(audit, audit.MIG24)
    modes = data["cases"]["music_original"]["policies"][audit.CANDIDATE]
    make_exact(modes, "bounded_frames", "bass")
    modes["bounded_frames"]["bass"]["local"]["windows"]["core"]["peak"] = 0.1
    with pytest.raises(ValueError, match="Identical PCM"):
        audit.validate(data, audit.MIG24)
