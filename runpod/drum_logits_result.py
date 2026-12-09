"""Independently verify the frozen drum intervention after deleting compute."""

import gzip
import hashlib
import json
import math
from pathlib import Path

ARM_NAMES = ("candidate", "tf_drums", "tf_non_drums", "tf_all", "tf_all_masks")
FRAMES = (562, 563, 564, 565)
EVIDENCE = Path(__file__).resolve().parents[1] / "docs/results/drum-scope-20261207"


def historical_archive(device):
    name, sha = {
        "cuda": ("blackwell", "e06f0389a260f6f1a06dcefbd6a482de9e0a5e914d4359d318b3fac10a5b01c6"),
        "cpu": ("amd-cpu", "6713a3fdb26a9f176d078e843e8d09e9b062a76990c92716c0980411c172bd1b"),
    }[device]
    raw = gzip.decompress((EVIDENCE / (name + ".json.gz")).read_bytes())
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Changed frozen evidence")
    return json.loads(raw)


def historical_case(device):
    return historical_archive(device)["cases"]["music_multiwindow"]


def target_indices(case):
    trace = case["modes"]["full"]["drum_trace"]
    selected = [
        sample
        for i, sample in enumerate(trace["sample"])
        if trace["channel"][i] == 0
        and trace["first_frame"][i] == FRAMES[0]
        and trace["last_frame"][i] == FRAMES[-1]
        and abs(trace["signed_ratio"]["all_stems"][i]) > 1
    ]
    if len(selected) != 52 or selected != sorted(set(selected)):
        raise ValueError("Incomplete frozen indices")
    return selected


def audit(result, cli, commit, device="cuda"):
    history = historical_case("cuda")
    case = cli["calibration"]["music_multiwindow"]
    stems = set(case["reference_sha256"])
    if (
        result["study_kind"] != "drum-logits"
        or result["source_commit"] != commit
        or result["device"] != device
        or result["release_eligible"] is not False
        or (result["atol"], result["rtol"]) != (1e-5, 1e-4)
        or result["reference_run"] != 47673290313
        or tuple(result["frames"]) != FRAMES
        or (result["window"], result["channel"]) != (1, 0)
        or result["target_samples"] != target_indices(history)
        or result["input_pcm_sha256"] != case["input_pcm_sha256"]
        or result["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or tuple(result["arms"]) != ARM_NAMES
    ):
        raise ValueError("Invalid drum logits experiment identity")
    arms = result["arms"]
    baseline = arms["candidate"]
    if device == "cuda" and (
        not result["historical_pcm_match"]
        or result["reference_sha256"] != case["reference_sha256"]
        or result["reference_sha256"] != history["reference_sha256"]
        or baseline["pcm_sha256"] != history["modes"]["full"]["arms"]["all_stems"]["pcm_sha256"]
    ):
        raise ValueError("Blackwell waveform controls differ")
    if device == "cuda":
        trace = history["modes"]["full"]["drum_trace"]
        index = {
            s: i
            for i, (c, s) in enumerate(zip(trace["channel"], trace["sample"], strict=True))
            if c == 0
        }
        positions = [index[s] for s in result["target_samples"]]
        if result["target_reference"] != [trace["reference"][i] for i in positions] or baseline[
            "target_output"
        ] != [trace["output"]["all_stems"][i] for i in positions]:
            raise ValueError("Blackwell frozen samples differ from the archived trace")
    summary = {}
    for name, arm in arms.items():
        counts = {s: row["failed"] for s, row in arm["stems"].items()}
        if set(counts) != stems or arm["outside_window_identical"] is not True:
            raise ValueError("Incomplete waveform coverage")
        for s, row in arm["stems"].items():
            if name != "candidate" and counts[s] != (
                baseline["stems"][s]["failed"]
                - row["fixed_vs_previous"]
                + row["introduced_vs_previous"]
            ):
                raise ValueError("Inconsistent whole-file transitions")
        ratios = [
            (x - r) / (1e-5 + 1e-4 * abs(r))
            for x, r in zip(arm["target_output"], result["target_reference"], strict=True)
        ]
        if (
            len(ratios) != 52
            or not all(map(math.isfinite, ratios))
            or ratios != arm["target_signed_ratio"]
        ):
            raise ValueError("Invalid signed target results")
        count = sum(abs(r) > 1 for r in ratios)
        if count > counts["drums"] or (name == "candidate" and device == "cuda" and count != 52):
            raise ValueError("Invalid frozen drum failures")
        for phase in ("logits", "softmax", "ratio_mask"):
            for s in stems:
                observed = arm["left_frame_bins_vs_candidate"][phase][s]
                if phase == "logits":
                    source = (
                        "tf_all"
                        if (
                            name in ("tf_all", "tf_all_masks")
                            or (name == "tf_drums" and s == "drums")
                            or (name == "tf_non_drums" and s != "drums")
                        )
                        else "candidate"
                    )
                    if observed != arms[source]["left_frame_bins_vs_candidate"][phase][s]:
                        raise ValueError("Effective logits disagree with intervention")
                if (
                    phase == "softmax"
                    and name == "tf_all_masks"
                    and observed != arms["tf_all"]["left_frame_bins_vs_candidate"][phase][s]
                ):
                    raise ValueError("Softmax changed before the mask control")
        summary[name] = {
            "target_failed": count,
            "stem_failures": counts,
            "max_target_ratio": max(map(abs, ratios)),
        }
    return summary
