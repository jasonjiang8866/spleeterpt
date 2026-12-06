"""Verify the four-arm native decoder screen against its five frozen calibration inputs."""

import gzip
import hashlib
import json
import math
import re
from pathlib import Path

ARMS = ("native", "block_1", "block_2", "both")
DRUM_ARMS = ("native", "drums_only", "non_drums", "all_stems")


def check_drum_trace(trace, arms, samples):
    """Recompute signed errors and check every failed sample appears exactly once."""
    columns = (
        "channel",
        "sample",
        "first_frame",
        "last_frame",
        "first_window",
        "last_window",
        "reference",
    )
    n = len(trace["sample"])
    outputs, ratios = trace["output"], trace["signed_ratio"]
    if (
        set(outputs) != set(DRUM_ARMS)
        or set(ratios) != set(DRUM_ARMS)
        or any(
            len(series) != n
            for series in [*(trace[k] for k in columns), *outputs.values(), *ratios.values()]
        )
    ):
        raise ValueError("Incomplete drum trace")
    failures = {arm: set() for arm in DRUM_ARMS}
    peaks = dict.fromkeys(DRUM_ARMS, 0.0)
    previous = (-1, -1)
    for i in range(n):
        channel, sample, lo, hi, win_lo, win_hi, ref = (trace[k][i] for k in columns)
        if (
            any(type(x) is not int for x in (channel, sample, lo, hi, win_lo, win_hi))
            or channel not in (0, 1)
            or not 0 <= sample < samples
            or (channel, sample) <= previous
            or (lo, hi) != (sample // 1024 + 1, (sample + 4095) // 1024)
            or (win_lo, win_hi) != (lo // 512, hi // 512)
            or not math.isfinite(ref)
        ):
            raise ValueError("Invalid drum coordinate or synthesis support")
        previous = (channel, sample)
        failing = False
        for arm in DRUM_ARMS:
            ratio = (outputs[arm][i] - ref) / (1e-5 + 1e-4 * abs(ref))
            if not math.isfinite(ratio) or ratio != ratios[arm][i]:
                raise ValueError("Invalid signed drum ratio")
            if abs(ratio) > 1:
                failures[arm].add((channel, sample))
                peaks[arm] = max(peaks[arm], abs(ratio))
                failing = True
        if not failing:
            raise ValueError("Spurious drum coordinate")
    for arm, points in failures.items():
        count = len(points)
        row = arms[arm]["stems"]["drums"]
        if count != row["failed"] or (count and peaks[arm] != row["max_tolerance_ratio"]):
            raise ValueError("Incomplete drum failure coverage")
    return failures


def blackwell_controls():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/results/native-early-decoder-20261205/native-early-decoder.json.gz"
    )
    raw = gzip.decompress(path.read_bytes())
    if (
        hashlib.sha256(raw).hexdigest()
        != "5105b128fa2be6a4d7cf5705844bad094af64adf93dbf6fa98b725af12a159d1"
    ):
        raise ValueError("Archived Blackwell control changed")
    return json.loads(raw)


def audit(study, cli, *, device, commit, drum_scope=False):
    variants = DRUM_ARMS if drum_scope else ARMS
    native, first, second, both = variants
    pairs = ((native, first), (native, second), (native, both), (first, both), (second, both))
    history = blackwell_controls() if drum_scope and device == "cuda" else None
    calibration = cli["calibration"]
    if (
        study["device"] != device
        or study["source_commit"] != commit
        or study["bounded_fft_batch_policy"] != "auto"
        or study["reference_run"] != 46253940046
        or study["release_eligible"] is not False
        or study["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or tuple(study["scopes"]) != variants
        or study.get("study_kind") != ("drum-scope" if drum_scope else None)
        or (study["atol"], study["rtol"]) != (1e-5, 1e-4)
        or set(study["cases"]) != set(calibration)
        or len(calibration) != 5
    ):
        raise ValueError("Wrong native decoder study identity or coverage")
    if history and any(
        study[k] != history[k]
        for k in ("checkpoint_sha256", "upstream_commit", "evidence_sha256", "gpu_name")
    ):
        raise ValueError("Drum study source or Blackwell hardware mismatch")
    loc = calibration["music_multiwindow"]["failure_locations"]
    left = loc["stems"]["bass"]["full"][0]
    window = loc["output_windows"][1]
    targets = [i for i in left["sample_indices"] if window["start"] <= i < window["stop"]]
    if left["omitted"] or len(targets) != 199 or study["targets"] != targets:
        raise ValueError("Wrong frozen bass coordinates")
    summary = {
        m: {a: {"passed": 0, "failed_samples": 0} for a in variants} for m in ("full", "bounded")
    }
    for name, case in study["cases"].items():
        frozen = calibration[name]
        stems = set(frozen["reference_sha256"])
        if (
            stems != {"vocals", "piano", "bass", "drums", "other"}
            or case["input_pcm_sha256"] != frozen["input_pcm_sha256"]
            or set(case["modes"]) != set(summary)
            or set(case["reference_sha256"]) != stems
            or not all(re.fullmatch(r"[0-9a-f]{64}", h) for h in case["reference_sha256"].values())
            or (device == "cuda" and case["reference_sha256"] != frozen["reference_sha256"])
        ):
            raise ValueError("Unmatched calibration input or reference")
        for mode, data in case["modes"].items():
            arms = data["arms"]
            if set(arms) != set(variants) or set(data["contrasts"]) != {
                f"{x}_to_{y}" for x, y in pairs
            }:
                raise ValueError("Incomplete decoder arms or contrasts")
            if drum_scope:
                points = check_drum_trace(
                    data["drum_trace"], arms, frozen[mode]["drums"]["reference_samples"]
                )
                for arm in variants:
                    counts = summary[mode][arm]
                    for key, changed in (
                        ("drums_fixed_vs_native", points["native"] - points[arm]),
                        ("drums_new_vs_native", points[arm] - points["native"]),
                    ):
                        counts[key] = counts.get(key, 0) + len(changed)
                if history and name == "music_multiwindow":
                    channels = loc["stems"]["drums"][mode]
                    if any(c["omitted"] for c in channels) or points["native"] != {
                        (ch, i) for ch, c in enumerate(channels) for i in c["sample_indices"]
                    }:
                        raise ValueError("Blackwell native drum coordinates differ")
            if history:
                old = history["cases"][name]
                old_arms = old["modes"][mode]["arms"]
                if (
                    case["input_pcm_sha256"] != old["input_pcm_sha256"]
                    or case["reference_sha256"] != old["reference_sha256"]
                    or arms["native"] != old_arms["native"]
                    or arms["all_stems"] != old_arms["both"]
                ):
                    raise ValueError(
                        "Drum study did not reproduce both archived Blackwell controls"
                    )
            totals, failures = {}, {}
            for arm, detail in arms.items():
                hashes, rows = detail["pcm_sha256"], detail["stems"]
                if (
                    set(hashes) != stems
                    or set(rows) != stems
                    or not all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values())
                    or (
                        arm == "native"
                        and device == "cuda"
                        and hashes != frozen["output_pcm_sha256"][mode]
                    )
                ):
                    raise ValueError("Incomplete stems or baseline PCM mismatch")
                totals[arm] = 0
                for stem, row in rows.items():
                    n, peak = row["failed"], row["max_tolerance_ratio"]
                    if (
                        type(n) is not int
                        or not 0 <= n <= frozen[mode][stem]["compared_scalar_samples"]
                        or not math.isfinite(peak)
                        or peak < 0
                        or (peak > 1) != (n > 0)
                        or (
                            arm == "native"
                            and device == "cuda"
                            and n != frozen[mode][stem]["strict_failed_samples"]
                        )
                    ):
                        raise ValueError("Invalid waveform failure count")
                    totals[arm] += n
                    summary[mode][arm]["passed"] += int(n == 0)
                summary[mode][arm]["failed_samples"] += totals[arm]
                bass = rows["bass"]
                ratios = bass["target_signed_error_over_tolerance"]
                if len(ratios) != (199 if name == "music_multiwindow" else 0) or not all(
                    math.isfinite(x) for x in ratios
                ):
                    raise ValueError("Invalid signed bass observations")
                failures[arm] = {i for i, x in enumerate(ratios) if abs(x) > 1}
                if (
                    len(failures[arm]) != bass["target_failed"]
                    or bass["target_failed"] > bass["failed"]
                    or max(map(abs, ratios), default=0) > bass["max_tolerance_ratio"]
                    or (arm == "native" and device == "cuda" and len(failures[arm]) != len(ratios))
                ):
                    raise ValueError("Target failure count mismatch")
            for x, y in pairs:
                c = data["contrasts"][f"{x}_to_{y}"]
                removed, added = c["outside_fixed"], c["outside_introduced"]
                if (
                    c["target_fixed"] != len(failures[x] - failures[y])
                    or c["target_introduced"] != len(failures[y] - failures[x])
                    or type(removed) is not int
                    or not 0 <= removed <= totals[x] - len(failures[x])
                    or type(added) is not int
                    or not 0 <= added <= totals[y] - len(failures[y])
                    or totals[x] - c["target_fixed"] - removed + c["target_introduced"] + added
                    != totals[y]
                ):
                    raise ValueError("Invalid paired threshold transitions")
    return summary
