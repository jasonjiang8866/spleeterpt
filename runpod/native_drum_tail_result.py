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


def audit(study, cli, commit, device="cuda"):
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
            n: {"passed": 0, "failed_samples": 0, "fixed": 0, "introduced": 0, "probes": {}}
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
                for stem, channels in arm["failed"].items():
                    masks[stem] = coordinates(channels, official[mode][stem]["reference_samples"])
                    if n == ARMS[0]:
                        baseline[stem] = masks[stem]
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
                        row["probes"][probe] = {
                            "failed": sum(v > 1 for v in ratios),
                            "max_ratio": max(ratios),
                        }
    if replay != study["historical_control_match"] or (device == "cuda" and not replay):
        raise ValueError("Historical full or bounded control mismatch")
    return summary
