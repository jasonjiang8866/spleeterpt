"""Audit both CUDA calibration reports from hashes, counts and scores, without PCM."""

import argparse
import hashlib
import json
import math
import re
import sys
from itertools import combinations, product
from pathlib import Path

from compare_five_stem_reference import ROOT, STEMS, checked_manifest
from five_stem_precision import (
    MODES,
    OVERLAP_ADD,
    POLICIES,
    STUDY,
    SYNTHESIS_FFT_BATCH_POLICY,
    boundaries,
)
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


def _same_prediction(a, b, original):
    """Fixed/new are relative to a mode-specific baseline. Failed/peak are absolute."""
    for ref in REFS:
        pairs = [(a[ref], b[ref])]
        if original:
            pairs.extend(
                (left, b[ref]["windows"][name]) for name, left in a[ref]["windows"].items()
            )
        if any(x[k] != y[k] for x, y in pairs for k in ("failed", "peak")):
            raise ValueError("Identical PCM has contradictory reference scores")


def _full_agreement(cases, policy):
    """Reconcile per-waveform bit changes with PCM hashes and finite join lengths."""
    summary = {mode: {"exact": 0, "at_joins": 0, "elsewhere": 0} for mode in OVERLAP_ADD}
    restored = lost = 0
    padding_restored = padding_lost = 0
    for name, case in cases.items():
        original = name == "music_original"
        length = case["samples"]
        inside = 2 * sum(b - a for a, b in boundaries(length))
        limits = {"at_joins": inside, "elsewhere": 2 * length - inside}
        modes = case["policies"][policy]
        for stem in STEMS:
            full = modes["full"][stem]
            if "vs_full" in full:
                raise ValueError("Full predictions cannot include bounded counters")
            exact = {}
            for mode, totals in summary.items():
                row = modes[mode][stem]
                counts = row["vs_full"]
                _coverage(counts, limits)
                if any(
                    type(counts[k]) is not int or not 0 <= counts[k] <= n for k, n in limits.items()
                ):
                    raise ValueError("Invalid overlap change count")
                changed = sum(counts.values())
                same = full["hash"] == row["hash"]
                exact[mode] = same
                if same != (changed == 0):
                    raise ValueError("Overlap counts disagree with PCM hashes")
                if same:
                    _same_prediction(full, row, original)
                elif any(abs(full[r]["failed"] - row[r]["failed"]) > changed for r in REFS):
                    raise ValueError("Overlap counts disagree with reference scores")
                totals["exact"] += int(same)
                for key, count in counts.items():
                    totals[key] += count
            for left, right in combinations(OVERLAP_ADD, 2):
                a, b = modes[left][stem], modes[right][stem]
                if a["hash"] == b["hash"]:
                    if a["vs_full"] != b["vs_full"]:
                        raise ValueError("Identical bounded outputs disagree on change counts")
                    _same_prediction(a, b, original)
            restored += int(not exact["bounded"] and exact["bounded_frames"])
            lost += int(exact["bounded"] and not exact["bounded_frames"])
            padding_restored += int(not exact["bounded_frames"] and exact["padded_frames"])
            padding_lost += int(exact["bounded_frames"] and not exact["padded_frames"])
    return {
        **summary,
        "restored": restored,
        "lost": lost,
        "padding_restored": padding_restored,
        "padding_lost": padding_lost,
    }


def synthesis_breakdown(cases, policy):
    """Separate the five exposed waveforms from the 20 single-window controls."""
    eligible = "music_multiwindow"
    controls = [c["policies"][policy] for name, c in cases.items() if name != eligible]
    modes = cases[eligible]["policies"][policy]
    guards = {}
    for padded, native in (("padded", "bounded"), ("padded_frames", "bounded_frames")):
        guards[padded] = sum(
            paths[native][s]["hash"] == paths[padded][s]["hash"]
            for paths in controls
            for s in STEMS
        )
    return {
        "single_window_waveforms": len(controls) * len(STEMS),
        "unchanged_by_padding": guards,
        "music_multiwindow": {
            mode: {
                stem: {
                    "at_joins": rows[stem]["vs_full"]["at_joins"],
                    "elsewhere": rows[stem]["vs_full"]["elsewhere"],
                    "failed": {ref: rows[stem][ref]["failed"] for ref in REFS},
                }
                for stem in STEMS
            }
            for mode, rows in modes.items()
            if mode in OVERLAP_ADD
        },
    }


def _performance(cases, capacity):
    """Sum wall times and take the largest absolute CUDA allocation peak across cases."""
    totals = {p: {m: {"seconds": 0.0, "peak_allocated_bytes": 0} for m in MODES} for p in POLICIES}
    for case in cases.values():
        timings = case["performance"]
        _coverage(timings, POLICIES)
        for policy, modes in timings.items():
            _coverage(modes, MODES)
            for mode, sample in modes.items():
                total = totals[policy][mode]
                _coverage(sample, total)
                seconds, peak = sample["seconds"], sample["peak_allocated_bytes"]
                if (
                    type(seconds) not in (float, int)
                    or seconds <= 0
                    or not math.isfinite(total["seconds"] + seconds)
                    or type(peak) is not int
                    or not 0 < peak <= capacity
                ):
                    raise ValueError("Invalid CUDA timing or allocation peak")
                total["seconds"] += seconds
                total["peak_allocated_bytes"] = max(total["peak_allocated_bytes"], peak)
    return totals


def validate(report, expected_gpu):
    """Recompute the device screen without trusting any precomputed verdict."""
    spec, _ = checked_manifest()
    pins = {
        "study": STUDY,
        "overlap_add": OVERLAP_ADD,
        "synthesis_fft_batch_policy": SYNTHESIS_FFT_BATCH_POLICY,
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
        agreement = {p: _full_agreement(cases, p) for p in POLICIES}
        performance = _performance(cases, report["runtime"]["total_memory_bytes"])
    except (KeyError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed CUDA calibration report") from exc
    return {
        "expected_gpu": expected_gpu,
        "matching_full_bounded_hashes": {p: agreement[p]["bounded"]["exact"] for p in POLICIES},
        "full_agreement": agreement,
        "synthesis_breakdown": {p: synthesis_breakdown(cases, p) for p in POLICIES},
        "candidate_frames_exact": agreement[CANDIDATE]["bounded_frames"]["exact"] == 25,
        "candidate_padded_frames_exact": agreement[CANDIDATE]["padded_frames"]["exact"] == 25,
        "candidate_padded_frames_passed": all(
            results[CANDIDATE]["padded_frames"][r]["passed"] == 25 for r in REFS
        ),
        "performance": performance,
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
        "study": "five-stem-cuda-precision-pair-v3",
        "overlap_add": dict(OVERLAP_ADD),
        "synthesis_fft_batch_policy": dict(SYNTHESIS_FFT_BATCH_POLICY),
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
        "candidate_frames_exact": all(d["candidate_frames_exact"] for d in devices.values()),
        "candidate_padded_frames_exact": all(
            d["candidate_padded_frames_exact"] for d in devices.values()
        ),
        "candidate_padded_frames_passed": all(
            d["candidate_padded_frames_passed"] for d in devices.values()
        ),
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
