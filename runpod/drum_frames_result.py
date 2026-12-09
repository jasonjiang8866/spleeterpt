"""Verify the four-frame intervention using paired stereo samples and frozen controls."""

import gzip
import hashlib
import json
import math
from pathlib import Path

from drum_logits_result import FRAMES

NAMES = ("candidate", "whole", "four_frames", "complement")
STEMS = ("vocals", "piano", "drums", "bass", "other")
ROOT = Path(__file__).resolve().parents[1]


def control(device):
    name, expected = {
        "cuda": ("blackwell", "d4aa6f52193d2f9d6ea1833a40dfda6972bcf3015b8bffad929b0bf767ef6ff2"),
        "cpu": ("amd-cpu", "249858ba4c964310cf5a2db79b3f31b36ac2f32765c1c7dd48a84a679f48c355"),
    }[device]
    raw = gzip.decompress((ROOT / f"docs/results/drum-logits-20261207/{name}.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Frozen drum-logit evidence changed")
    return json.loads(raw)


def support(hop=1024, n_fft=4096):
    # Periodic Hann coefficient zero at offset 0. Endpoints below are exclusive.
    first, last = FRAMES[0], FRAMES[-1]
    return (first * hop - n_fft + 1, last * hop), ((first - 1) * hop, (last + 1) * hop - n_fft + 1)


def audit(study, cli, commit, device="cuda"):
    history = control(device)
    case = cli["calibration"]["music_multiwindow"]
    arms = study["arms"]
    targets = study["target_samples"]
    if (
        study["study_kind"] != "drum-frame-scope"
        or study["source_commit"] != commit
        or study["device"] != device
        or study["release_eligible"] is not False
        or study["reference_run"] != 47676446695
        or study["upstream_commit"] != history["upstream_commit"]
        or study["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or study["input_pcm_sha256"] != case["input_pcm_sha256"]
        or targets != history["target_samples"]
        or len(targets) != 52
        or (study["atol"], study["rtol"]) != (1e-5, 1e-4)
        or (study["window"], study["channel"]) != (1, 0)
        or list(FRAMES) != study["frames"]
        or list(arms) != list(NAMES)
        or study["verified_support"] != [list(pair) for pair in support()]
        or set(study["trace"]) != set(STEMS)
    ):
        raise ValueError("Invalid four-frame experiment identity")
    replay = study["reference_sha256"] == history["reference_sha256"] and all(
        arms[new]["pcm_sha256"] == history["arms"][old]["pcm_sha256"]
        for new, old in (("candidate", "candidate"), ("whole", "tf_drums"))
    )
    if study["historical_pcm_match"] != replay or (
        device == "cuda"
        and (
            not replay
            or study["reference_sha256"] != case["reference_sha256"]
            or study["gpu_name"] != history["gpu_name"]
        )
    ):
        raise ValueError("Historical waveform controls differ")
    refs = study["target_reference"]
    if len(refs) != len(targets) or (replay and refs != history["target_reference"]):
        raise ValueError("Frozen target references differ")
    for new, old in (("candidate", "candidate"), ("whole", "tf_drums")):
        if replay and arms[new]["target_output"] != history["arms"][old]["target_output"]:
            raise ValueError("Frozen target outputs differ")
    for a, b in (("four_frames", "whole"), ("complement", "candidate")):
        if arms[a]["target_output"] != arms[b]["target_output"]:
            raise ValueError("Frozen target partition failed")
    out = {}
    for name, arm in arms.items():
        errs = [
            abs(v - r) / (1e-5 + 1e-4 * abs(r))
            for v, r in zip(arm["target_output"], refs, strict=True)
        ]
        if len(errs) != 52 or not all(map(math.isfinite, errs)) or set(arm["failed"]) != set(STEMS):
            raise ValueError("Incomplete target or stem results")
        out[name] = {
            "target_failed": sum(x > 1 for x in errs),
            "max_target_ratio": max(errs),
            "failed": arm["failed"],
        }
    union, interior = support()
    attribution = {}
    for stem, trace in study["trace"].items():
        points = list(zip(trace["channel"], trace["sample"], strict=True))
        if (
            points != sorted(set(points))
            or len(points) != len(trace["reference"])
            or any(
                c not in (0, 1) or not 0 <= s < case["full"][stem]["reference_samples"]
                for c, s in points
            )
        ):
            raise ValueError("Invalid trace coordinates")
        if stem == "drums":
            lookup = {point: i for i, point in enumerate(points)}
            for j, sample in enumerate(targets):
                i = lookup.get((0, sample))
                if i is None:
                    if any(
                        abs(arms[n]["target_output"][j] - refs[j]) > 1e-5 + 1e-4 * abs(refs[j])
                        for n in NAMES
                    ):
                        raise ValueError("Frozen failure missing from trace")
                elif trace["reference"][i] != refs[j] or any(
                    trace["output"][n][i] != arms[n]["target_output"][j] for n in NAMES
                ):
                    raise ValueError("Frozen sample differs between trace and target output")
        failed = {}
        for name in NAMES:
            values = trace["output"][name]
            errors = [
                abs(v - r) / (1e-5 + 1e-4 * abs(r))
                for v, r in zip(values, trace["reference"], strict=True)
            ]
            if not all(map(math.isfinite, errors)):
                raise ValueError("Non-finite error")
            failed[name] = {pt for pt, e in zip(points, errors, strict=True) if e > 1}
            if len(failed[name]) != arms[name]["failed"][stem]:
                raise ValueError("Incorrect failure count")
        if set.union(*failed.values()) != set(points):
            raise ValueError("Trace contains a passing-only coordinate")
        if replay:
            for new, old in (("candidate", "candidate"), ("whole", "tf_drums")):
                if len(failed[new]) != history["arms"][old]["stems"][stem]["failed"]:
                    raise ValueError("Historical failure counts changed")
        for i, (_, sample) in enumerate(points):
            v = [trace["output"][k][i] for k in NAMES]
            if not union[0] <= sample < union[1] and (v[2] != v[0] or v[3] != v[1]):
                raise ValueError("Trace changed outside synthesis support")
            if interior[0] <= sample < interior[1] and (v[2] != v[1] or v[3] != v[0]):
                raise ValueError("Trace violated interior identity")
        base, whole, four, rest = (failed[k] for k in NAMES)
        introduced = whole - base
        attribution[stem] = {
            "whole_introduced": len(introduced),
            "four_only": len((introduced & four) - rest),
            "complement_only": len((introduced & rest) - four),
            "both": len(introduced & four & rest),
            "neither": len(introduced - four - rest),
            "outside_four_frame_support": sum(not union[0] <= s < union[1] for _, s in introduced),
        }
    return {"arms": out, "attribution": attribution}
