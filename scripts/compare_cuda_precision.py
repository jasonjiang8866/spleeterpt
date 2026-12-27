"""Audit both CUDA calibration reports. Hash formats and score consistency only, no PCM."""

import argparse
import hashlib
import json
import math
import re
import sys
from itertools import product
from pathlib import Path

from compare_five_stem_reference import MODES, ROOT, STEMS, checked_manifest
from five_stem_precision import POLICIES
from parity_metrics import ATOL, RTOL
from study_frame_logits import CORE, GUARDS, SUPPORT

sys.path.insert(0, str(ROOT / "runpod"))
from gpu_profile import ADA, MIG24, validate_runtime

REFS = ("frozen", "local")
CANDIDATE = "d6_piano_drums"
METRICS = ("failed", "fixed", "new", "peak")
WINDOWS = {
    "core": CORE,
    "support": SUPPORT,
    "comparison": GUARDS["comparison"],
    "piano": GUARDS["piano"],
}
# The difference of two finite float32 samples is bounded by 2**129.
MAX_PEAK = 2**129 / ATOL


def _digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value)


def _coverage(obj, keys):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError("Missing or unexpected calibration entries")


def _consistent(score, baseline, size, identical):
    before = baseline["failed"]
    failed, fixed, new, peak = (score[k] for k in METRICS)
    return (
        all(type(v) is int and 0 <= v <= size for v in (before, failed, fixed, new))
        and type(peak) in (int, float)
        and 0 <= peak <= MAX_PEAK
        and math.isfinite(peak)
        and (peak > 1) == bool(failed)
        and fixed <= before
        and new <= size - before
        and failed == before - fixed + new
        and (not identical or (not fixed and not new and peak == baseline["peak"]))
    )


def _partition(score, size):
    """Counts for fail/fail, fail/pass, pass/fail, pass/pass versus FFT64."""
    failed, fixed, new = score["failed"], score["fixed"], score["new"]
    return failed - new, fixed, new, size - failed - fixed


def _check_subsets(whole, size, parts):
    """Each disjoint subregion must fit within its parent's peak and transition counts."""
    totals = _partition(whole, size)
    counts = [_partition(row, n) for row, n in parts]
    peak = max(row["peak"] for row, _ in parts)
    failures = sum(row["failed"] for row, _ in parts)
    if (
        peak > whole["peak"]
        or (failures > 0 and failures == whole["failed"] and peak != whole["peak"])
        or any(sum(values) > total for total, *values in zip(totals, *counts))
    ):
        raise ValueError("Contradictory CUDA window scores")


def _original_windows(case, policy, mode, ref):
    """Only retain fixed aggregate counters for the original mix, never locations or PCM."""
    sizes = {name: 2 * (b - a) for name, (a, b) in WINDOWS.items() if b <= case["samples"]}
    results = {}
    for stem in STEMS:
        row = case["policies"][policy][mode][stem]
        base = case["policies"]["fft64"][mode][stem]
        windows = row[ref]["windows"]
        _coverage(windows, sizes)
        scores = results[stem] = {}
        for name, size in sizes.items():
            score = windows[name]
            baseline = base[ref]["windows"][name]
            if not _consistent(score, baseline, size, row["hash"] == base["hash"]):
                raise ValueError(
                    f"Inconsistent CUDA window for {stem}/{policy}/{mode}/{ref}/{name}"
                )
            scores[name] = {key: score[key] for key in METRICS}
        # Core is contained in support. The two guards are disjoint from support.
        _check_subsets(scores["support"], sizes["support"], [(scores["core"], sizes["core"])])
        _check_subsets(
            row[ref],
            2 * case["samples"],
            [(scores[name], n) for name, n in sizes.items() if name != "core"],
        )
    return results


def _summarize(cases, policy, mode, ref):
    scores = {}
    for name, case in cases.items():
        size = 2 * case["samples"]
        for stem in STEMS:
            row = case["policies"][policy][mode][stem]
            base = case["policies"]["fft64"][mode][stem]
            score = scores[name, stem] = row[ref]
            if not _digest(row["hash"]) or not _consistent(
                score, base[ref], size, row["hash"] == base["hash"]
            ):
                raise ValueError(f"Inconsistent CUDA score for {name}/{stem}/{policy}/{mode}/{ref}")
    worst = max(scores, key=lambda key: scores[key]["peak"])
    return {
        "waveforms": len(scores),
        "passed": sum(r["failed"] == 0 for r in scores.values()),
        **{k: sum(r[k] for r in scores.values()) for k in ("failed", "fixed", "new")},
        "peak": scores[worst]["peak"],
        "worst_case": worst[0],
        "worst_stem": worst[1],
    }


def validate(report, expected_gpu):
    """Recompute the device screen without trusting any precomputed verdict."""
    spec, _ = checked_manifest()
    pins = {
        "study": "five-stem-cuda-precision-v1",
        "device": "cuda",
        "torch": "2.8.0+cu128",
        "cuda": "12.8",
        "tensorflow": "2.18.1",
        "numpy": "2.0.2",
        "tf_enable_onednn_opts": "0",
        "torch_threads": 2,
        "script_sha256": hashlib.sha256(
            (ROOT / "scripts/study_cuda_precision.py").read_bytes()
        ).hexdigest(),
        "frozen_sha256": spec["sha256"],
        "verified_mp3_sha256": spec["source"]["audio_sha256"],
        "converted_sha256": spec["source"]["converted_sha256"],
        "upstream_commit": spec["source"]["upstream_commit"],
        "atol": ATOL,
        "rtol": RTOL,
    }
    try:
        validate_runtime(report["runtime"], expected_gpu)
        if (
            any(report[k] != v for k, v in pins.items())
            or type(report["runtime"]["device_count"]) is not int
            or any(type(v) is not int for v in report["runtime"]["capability"])
            or report["source_modified"] is not False
            or not _digest(report["source_commit"], 40)
            or not isinstance(report["driver"], str)
            or not report["driver"].strip()
            or report["holdout_opened"] is not False
            or report["release_eligible"] is not False
        ):
            raise ValueError("Unexpected CUDA precision report provenance")
        cases = report["cases"]
        _coverage(cases, spec["case_order"])
        for name, expected in spec["cases"].items():
            case = cases[name]
            _coverage(case["local"], STEMS)
            if (
                type(case["samples"]) is not int
                or case["samples"] != expected["samples"]
                or case["input"] != expected["input_pcm_sha256"]
                or not all(_digest(h) for h in case["local"].values())
            ):
                raise ValueError(f"Unexpected input or local reference for {name}")
            _coverage(case["policies"], POLICIES)
            for modes in case["policies"].values():
                _coverage(modes, MODES)
                for stems in modes.values():
                    _coverage(stems, STEMS)
        results = {p: {m: {} for m in MODES} for p in POLICIES}
        windows = {p: {m: {} for m in MODES} for p in POLICIES}
        for p, m, ref in product(POLICIES, MODES, REFS):
            results[p][m][ref] = _summarize(cases, p, m, ref)
            windows[p][m][ref] = _original_windows(cases["music_original"], p, m, ref)
    except (KeyError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed CUDA calibration report") from exc
    return {
        "expected_gpu": expected_gpu,
        "matching_full_bounded_hashes": {
            p: sum(
                c["policies"][p]["full"][s]["hash"] == c["policies"][p]["bounded"][s]["hash"]
                for c in cases.values()
                for s in STEMS
            )
            for p in POLICIES
        },
        "policies": results,
        "original_windows": windows,
        "candidate_passed": all(
            results[CANDIDATE][m][r]["passed"] == 25 for m, r in product(MODES, REFS)
        ),
        "holdout_opened": False,
        "release_eligible": False,
    }


def compare(ada, blackwell):
    devices = {"4090": validate(ada, ADA), "blackwell": validate(blackwell, MIG24)}
    if ada["source_commit"] != blackwell["source_commit"]:
        raise ValueError("CUDA reports came from different commits")
    return {
        "study": "five-stem-cuda-precision-pair-v1",
        "source_commit": ada["source_commit"],
        "script_sha256": ada["script_sha256"],
        "frozen_sha256": ada["frozen_sha256"],
        "devices": devices,
        "matching_local_tf_hashes": sum(
            case["local"][s] == blackwell["cases"][name]["local"][s]
            for name, case in ada["cases"].items()
            for s in STEMS
        ),
        "matching_device_hashes": {
            p: {
                m: sum(
                    case["policies"][p][m][s]["hash"]
                    == blackwell["cases"][name]["policies"][p][m][s]["hash"]
                    for name, case in ada["cases"].items()
                    for s in STEMS
                )
                for m in MODES
            }
            for p in POLICIES
        },
        "candidate_passed": all(d["candidate_passed"] for d in devices.values()),
        "holdout_opened": False,
        "release_eligible": False,
    }


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate field in calibration report")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ada", type=Path)
    p.add_argument("blackwell", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = compare(
        *(json.loads(p.read_bytes(), object_pairs_hook=_unique) for p in (args.ada, args.blackwell))
    )
    with args.output.open("x") as dst:
        json.dump(result, dst, indent=2, allow_nan=False)
        dst.write("\n")


if __name__ == "__main__":
    main()
