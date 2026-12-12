"""Audit aggregate fixed-input replay results after compute deletion."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from gpu_profile import ADA, MIG24
from native_drum_tail_result import ATOL, RTOL, STEMS, TRACK

BANDS = {"drum_target": (562, 565), "bass_control": (882, 886), "bass_regression": (990, 994)}
ARMS = ("fp32", "fp64", "tf_conv", "tf_norm", "tf_head")
PROBES = {
    "drum_target": 52,
    "drum_remaining": 20,
    "bass_guard": 221,
    "bass_control": 76,
    "bass_regression": 145,
}
ROOT = Path(__file__).resolve().parents[1]


# The original Intel report predates paired probe counts and remains reproducible.
INTEL_SOURCE = "385d645ca6cd40838f642edf7ecf5640633cf373"
INTEL_SCRIPT = "9277204bd5e0f9fab35fa52d4d0852c08859a05550930400e891fd257ac9a4c3"
PAIRED_GROUPS = ("drum_target", "drum_remaining", "bass_control", "bass_regression")


def failure_patterns(flags):
    """Count exact failure combinations in fixed stereo-coordinate order, one bit per arm."""
    patterns = {}
    for group in PAIRED_GROUPS:
        rows = zip(*(flags[arm][group] for arm in ARMS), strict=True)
        patterns[group] = dict(
            sorted(
                Counter("".join("1" if failed else "0" for failed in row) for row in rows).items()
            )
        )
    return patterns


def audit_patterns(patterns, arms, norm_head_match):
    if set(patterns) != set(PAIRED_GROUPS):
        raise ValueError("Paired probe groups missing")
    for group, histogram in patterns.items():
        stem = "bass" if group.startswith("bass") else "drums"
        if (
            not isinstance(histogram, dict)
            or any(
                len(bits) != len(ARMS)
                or set(bits) - {"0", "1"}
                or type(n) is not int
                or n <= 0
                or (
                    norm_head_match[stem]
                    and bits[ARMS.index("tf_norm")] != bits[ARMS.index("tf_head")]
                )
                for bits, n in histogram.items()
            )
            or sum(histogram.values()) != PROBES[group]
        ):
            raise ValueError("Invalid paired probe pattern or population")
        for i, arm in enumerate(ARMS):
            if (
                sum(n for bits, n in histogram.items() if bits[i] == "1")
                != arms[arm]["probes"][group]["failed"]
            ):
                raise ValueError("Paired probe marginal disagrees with waveform measurements")


def audit(record, cli, commit, device="cuda", *, expected_gpu=MIG24):
    calibration = cli["calibration"][TRACK]
    history_dir = ROOT / "docs/results/native-drum-tail-20261209"
    raw = (history_dir / "blackwell-summary.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "939fbab1abd8d3dcad115a0cc05c8b69d8dd6ecd0a64c95ccbff360fa8bb01b1"
    ):
        raise ValueError("Blackwell control summary changed")
    history = json.loads(raw)
    old_intel = (
        device == "cpu" and commit == INTEL_SOURCE and record["script_sha256"] == INTEL_SCRIPT
    )
    if (
        record["study_kind"] != "drum-block6-boundaries"
        or record["source_commit"] != commit
        or record["device"] != device
        or record["track"] != TRACK
        or record["window"] != 1
        or record["model_windows"] != 3
        or record["release_eligible"] is not False
        or record["native_controls_match_uninstrumented"] is not True
        or record["frames"] != {k: list(v) for k, v in BANDS.items()}
        or (record["atol"], record["rtol"]) != (ATOL, RTOL)
        or (
            not old_intel
            and record["script_sha256"]
            != hashlib.sha256((ROOT / "scripts/study_drum_block6.py").read_bytes()).hexdigest()
        )
        or record["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or record["upstream_commit"] != history["upstream_commit"]
        or record["input_pcm_sha256"] != calibration["input_pcm_sha256"]
        or set(record["norm_head_pcm_match"]) != set(STEMS)
        or any(type(v) is not bool for v in record["norm_head_pcm_match"].values())
        or (
            device == "cuda"
            and (
                expected_gpu not in (MIG24, ADA)
                or record["gpu_name"] != (ADA if expected_gpu == ADA else history["gpu_name"])
                or record["reference_sha256"] != calibration["reference_sha256"]
            )
        )
        or set(record["arms"]) != set(ARMS)
    ):
        raise ValueError("Fixed-input study identity mismatch")
    arms = record["arms"]
    stages = {"conv": 1, "activation": 1, "norm": 1, "head": 2, "drums_mask": 2, "bass_mask": 2}
    for name, arm in arms.items():
        if (
            set(arm["stems"]) != set(STEMS)
            or set(arm["probes"]) != set(PROBES)
            or set(arm["stages"]) != set(BANDS)
        ):
            raise ValueError("Incomplete fixed-input arm")
        for stem, v in arm["stems"].items():
            base = arms["fp32"]["stems"][stem]["failed"]
            if (
                any(type(v[k]) is not int or v[k] < 0 for k in ("fixed", "introduced", "failed"))
                or base - v["fixed"] + v["introduced"] != v["failed"]
                or v["fixed"] > base
                or (name == "fp32" and (v["fixed"] or v["introduced"]))
            ):
                raise ValueError("Invalid paired waveform counts")
        for key, size in PROBES.items():
            p = arm["probes"][key]
            if (
                p["count"] != size
                or type(p["failed"]) is not int
                or not 0 <= p["failed"] <= size
                or not math.isfinite(p["max_ratio"])
                or p["max_ratio"] < 0
                or bool(p["failed"]) != (p["max_ratio"] > 1)
            ):
                raise ValueError("Invalid frozen probe counts")
        probes = arm["probes"]
        if (
            probes["bass_guard"]["failed"]
            != probes["bass_control"]["failed"] + probes["bass_regression"]["failed"]
            or probes["bass_guard"]["failed"] > arm["stems"]["bass"]["failed"]
            or probes["drum_target"]["failed"] + probes["drum_remaining"]["failed"]
            > arm["stems"]["drums"]["failed"]
        ):
            raise ValueError("Probe sets disagree with whole waveforms")
        for band, (first, last) in BANDS.items():
            values = arm["stages"][band]
            if set(values) != set(stages):
                raise ValueError("Missing boundary")
            for stage, channels in stages.items():
                m = values[stage]
                size = (last - first + 1) * 1024 * channels
                if (
                    m["bins"] != size
                    or type(m["changed"]) is not int
                    or not 0 <= m["changed"] <= size
                    or not all(math.isfinite(m[k]) for k in ("rms", "max_abs"))
                    or not 0 <= m["rms"] <= m["max_abs"]
                    or bool(m["changed"]) != bool(m["max_abs"])
                    or (name == "tf_" + stage and m["changed"])
                ):
                    raise ValueError("Invalid boundary or exact TF restoration")
        # Only Blackwell has an archived, same-architecture native control.
        if device == "cuda" and expected_gpu == MIG24 and name in ("fp32", "fp64"):
            previous = history["summary"]["full"]["early_only" if name == "fp32" else "drum_block6"]
            if {s: v["failed"] for s, v in arm["stems"].items()} != previous["cases"][TRACK]:
                raise ValueError("Previous Blackwell waveform counts differ")
            for k, prev in (
                ("drum_target", "drum_target"),
                ("drum_remaining", "drum_remaining"),
                ("bass_control", "bass_882_886"),
                ("bass_regression", "bass_990_994"),
                ("bass_guard", "bass_guard"),
            ):
                if any(
                    arm["probes"][k][m] != previous["probes"][prev][m]
                    for m in ("failed", "max_ratio")
                ):
                    raise ValueError("Previous Blackwell probe values differ")
    if not old_intel or "probe_failure_patterns" in record:
        audit_patterns(
            record.get("probe_failure_patterns", {}), arms, record["norm_head_pcm_match"]
        )
    return {name: arm["stems"] for name, arm in arms.items()}
