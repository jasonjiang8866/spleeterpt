"""Audit aggregate fixed-input replay results after compute deletion."""

import hashlib
import json
import math
from pathlib import Path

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


def audit(record, cli, commit, device="cuda"):
    calibration = cli["calibration"][TRACK]
    history_dir = ROOT / "docs/results/native-drum-tail-20261209"
    raw = (history_dir / "blackwell-summary.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "939fbab1abd8d3dcad115a0cc05c8b69d8dd6ecd0a64c95ccbff360fa8bb01b1"
    ):
        raise ValueError("Blackwell control summary changed")
    history = json.loads(raw)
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
        or record["script_sha256"]
        != hashlib.sha256((ROOT / "scripts/study_drum_block6.py").read_bytes()).hexdigest()
        or record["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or record["upstream_commit"] != history["upstream_commit"]
        or record["input_pcm_sha256"] != calibration["input_pcm_sha256"]
        or set(record["norm_head_pcm_match"]) != set(STEMS)
        or any(type(v) is not bool for v in record["norm_head_pcm_match"].values())
        or (
            device == "cuda"
            and (
                record["gpu_name"] != history["gpu_name"]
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
        if device == "cuda" and name in ("fp32", "fp64"):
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
    return {name: arm["stems"] for name, arm in arms.items()}
