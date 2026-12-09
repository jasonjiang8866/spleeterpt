"""Independently score full-file and bounded native drum decoder candidates."""

import gzip
import hashlib
import json
import math
import re
from pathlib import Path

from drum_logits_result import historical_archive

ARMS = ("early_only", "drum_block6", "drum_head", "drum_block6_head")
MODES = ("full", "bounded")
STEMS = ("vocals", "piano", "drums", "bass", "other")
TRACK = "music_multiwindow"
ATOL, RTOL = 1e-5, 1e-4


def frozen_points():
    path = (
        Path(__file__).resolve().parents[1] / "docs/results/drum-frames-20261209/blackwell.json.gz"
    )
    raw = gzip.decompress(path.read_bytes())
    if (
        hashlib.sha256(raw).hexdigest()
        != "a3d8ae6993a53995b9fc64182cad275c96c6e46007f5df78a44d1d571c43ed83"
    ):
        raise ValueError("Frozen frame study changed")
    archive = json.loads(raw)
    selected = {}
    for stem, arm in (("drums", "candidate"), ("bass", "whole")):
        t = archive["trace"][stem]
        selected[stem] = [
            [c, s]
            for c, s, v, r in zip(
                t["channel"], t["sample"], t["output"][arm], t["reference"], strict=True
            )
            if abs(v - r) > ATOL + RTOL * abs(r)
        ]
    target = [[0, s] for s in archive["target_samples"]]
    rest = [p for p in selected["drums"] if p not in target]
    if (len(target), len(rest), len(selected["bass"])) != (52, 20, 221):
        raise ValueError("Wrong number of frozen drum or bass coordinates")
    return {
        "drum_target": ("drums", target),
        "drum_remaining": ("drums", rest),
        "bass_guard": ("bass", selected["bass"]),
    }


def coordinates(channels, length):
    if len(channels) != 2 or any(
        v != sorted(set(v)) or any(type(s) is not int or not 0 <= s < length for s in v)
        for v in channels
    ):
        raise ValueError("Invalid failed stereo coordinates")
    return {(i, s) for i, row in enumerate(channels) for s in row}


def score_local(study, cli, commit, device):
    hist = historical_archive(device)
    calibration = cli["calibration"]
    if (
        study["study_kind"] != "native-drum-tail"
        or study["source_commit"] != commit
        or study["device"] != device
        or study["release_eligible"] is not False
        or (study["atol"], study["rtol"]) != (ATOL, RTOL)
        or study["reference_run"] != 48283695669
        or study["upstream_commit"] != hist["upstream_commit"]
        or study["checkpoint_sha256"] != hist["checkpoint_sha256"]
        or study["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or set(study["cases"]) != set(calibration)
        or len(calibration) != 5
        or (device == "cuda" and study["gpu_name"] != hist["gpu_name"])
    ):
        raise ValueError("Native drum screen identity mismatch")
    points = frozen_points()
    summary = {
        m: {
            n: {
                "passed": 0,
                "failed_samples": 0,
                "fixed": 0,
                "introduced": 0,
                "probes": {},
                "cases": {},
            }
            for n in ARMS
        }
        for m in MODES
    }
    replay = True
    for name, case in study["cases"].items():
        official = calibration[name]
        old = hist["cases"][name]
        if (
            case["input_pcm_sha256"] != official["input_pcm_sha256"]
            or case["input_pcm_sha256"] != old["input_pcm_sha256"]
            or set(case["reference_sha256"]) != set(STEMS)
            or set(case["modes"]) != set(MODES)
            or (device == "cuda" and case["reference_sha256"] != official["reference_sha256"])
        ):
            raise ValueError("Input, modes or official reference differ")
        replay &= case["reference_sha256"] == old["reference_sha256"]
        for mode, arms in case["modes"].items():
            if tuple(arms) != ARMS:
                raise ValueError("Missing native intervention")
            baseline = {}
            base_hashes = old["modes"][mode]["arms"]["all_stems"]["pcm_sha256"]
            replay &= arms[ARMS[0]]["pcm_sha256"] == base_hashes
            for n, arm in arms.items():
                row = summary[mode][n]
                if set(arm["failed"]) != set(STEMS) or set(arm["pcm_sha256"]) != set(STEMS):
                    raise ValueError("Incomplete waveform set")
                if any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in arm["pcm_sha256"].values()):
                    raise ValueError("Invalid waveform hash")
                masks = {}
                row["cases"][name] = {}
                for stem, channels in arm["failed"].items():
                    masks[stem] = coordinates(channels, official[mode][stem]["reference_samples"])
                    if n == ARMS[0]:
                        baseline[stem] = masks[stem]
                    row["cases"][name][stem] = len(masks[stem])
                    row["passed"] += int(not masks[stem])
                    row["failed_samples"] += len(masks[stem])
                    row["fixed"] += len(baseline[stem] - masks[stem])
                    row["introduced"] += len(masks[stem] - baseline[stem])
                if name == TRACK:
                    for probe, (stem, coords) in points.items():
                        reference = case["probe_reference"][probe]
                        out = arm["probe_output"][probe]
                        ratios = []
                        for coord, r, v in zip(coords, reference, out, strict=True):
                            ratio = abs(v - r) / (ATOL + RTOL * abs(r))
                            if not math.isfinite(ratio) or (ratio > 1) != (
                                tuple(coord) in masks[stem]
                            ):
                                raise ValueError(
                                    "Frozen probe disagrees with whole-waveform failures"
                                )
                            ratios.append(ratio)
                        if probe == "bass_guard":
                            for band, lower, upper in (
                                ("882_886", 882, 886),
                                ("990_994", 990, 994),
                            ):
                                band_ratios = [
                                    ratio
                                    for (_, sample), ratio in zip(coords, ratios, strict=True)
                                    if lower <= sample // 1024 + 1
                                    and (sample + 4095) // 1024 <= upper
                                ]
                                row["probes"]["bass_" + band] = {
                                    "failed": sum(v > 1 for v in band_ratios),
                                    "max_ratio": max(band_ratios),
                                }
                        row["probes"][probe] = {
                            "failed": sum(v > 1 for v in ratios),
                            "max_ratio": max(ratios),
                        }
    if replay != study["historical_control_match"] or (device == "cuda" and not replay):
        raise ValueError("Historical full or bounded control mismatch")
    return summary


PROBE_SIZES = {
    "drum_target": 52,
    "drum_remaining": 20,
    "bass_guard": 221,
    "bass_882_886": 76,
    "bass_990_994": 145,
}


def reference_digest(cases):
    hashes = {
        name: [case["input_pcm_sha256"], case["reference_sha256"]] for name, case in cases.items()
    }
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def compact(study, cli):
    summary = score_local(study, cli, study["source_commit"], study["device"])
    record = {k: v for k, v in study.items() if k != "cases"}
    record["reference_digest"] = reference_digest(study["cases"])
    record["summary"] = summary
    return record


def audit(record, cli, commit, device="cuda"):
    hist = historical_archive(device)
    if (
        record["source_commit"] != commit
        or record["study_kind"] != "native-drum-tail"
        or record["device"] != device
        or record["release_eligible"] is not False
        or record["reference_run"] != 48283695669
        or (record["atol"], record["rtol"]) != (ATOL, RTOL)
        or record["upstream_commit"] != hist["upstream_commit"]
        or record["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or record["checkpoint_sha256"] != hist["checkpoint_sha256"]
        or (
            device == "cuda"
            and (
                record["gpu_name"] != hist["gpu_name"]
                or record["reference_digest"] != reference_digest(cli["calibration"])
                or record["historical_control_match"] is not True
            )
        )
        or (
            record["historical_control_match"]
            and record["reference_digest"] != reference_digest(hist["cases"])
        )
        or set(record["summary"]) != set(MODES)
    ):
        raise ValueError("Native drum summary identity mismatch")
    for arms in record["summary"].values():
        if set(arms) != set(ARMS):
            raise ValueError("Missing native drum arm")
        base = arms[ARMS[0]]["failed_samples"]
        for n, row in arms.items():
            if set(row["cases"]) != set(cli["calibration"]) or any(
                set(stems) != set(STEMS) for stems in row["cases"].values()
            ):
                raise ValueError("Incomplete calibration summary")
            counts = [v for stems in row["cases"].values() for v in stems.values()]
            fixed, new = row["fixed"], row["introduced"]
            if (
                any(type(c) is not int or c < 0 for c in (*counts, fixed, new))
                or fixed > base
                or new > sum(counts)
                or base - fixed + new != sum(counts)
                or row["failed_samples"] != sum(counts)
                or row["passed"] != counts.count(0)
                or (n == ARMS[0] and (fixed or new))
                or set(row["probes"]) != set(PROBE_SIZES)
            ):
                raise ValueError("Inconsistent paired calibration counts")
            for key, size in PROBE_SIZES.items():
                p = row["probes"][key]
                if (
                    type(p["failed"]) is not int
                    or not 0 <= p["failed"] <= size
                    or not math.isfinite(p["max_ratio"])
                    or p["max_ratio"] < 0
                    or (p["max_ratio"] > 1) != bool(p["failed"])
                ):
                    raise ValueError("Inconsistent probe counts")
            probes = row["probes"]
            if (
                probes["bass_guard"]["failed"]
                != sum(probes[k]["failed"] for k in ("bass_882_886", "bass_990_994"))
                or probes["bass_guard"]["max_ratio"]
                != max(probes[k]["max_ratio"] for k in ("bass_882_886", "bass_990_994"))
                or probes["bass_guard"]["failed"] > row["cases"][TRACK]["bass"]
                or probes["drum_target"]["failed"] + probes["drum_remaining"]["failed"]
                > row["cases"][TRACK]["drums"]
            ):
                raise ValueError("Inconsistent probe partitions")
    return record["summary"]
