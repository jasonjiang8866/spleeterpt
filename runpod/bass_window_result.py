"""Reconstruct paired bass-window outcomes from a saved CPU or CUDA study."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from precision_result import finite

BASELINE = (
    Path(__file__).resolve().parents[1] / "docs/results/cuda-multiwindow-20261129/cuda-cli.json.gz"
)
ORDER = [
    "native",
    *(f"tf_through_decoder_{i}" for i in range(1, 7)),
    "tf_through_logits",
    "tf_through_masks",
    "tf_inverse",
    "official_target_window",
]


def audit(study):
    raw = gzip.decompress(BASELINE.read_bytes())
    baseline = json.loads(raw)
    case = baseline["calibration"]["music_multiwindow"]
    locations = case["failure_locations"]
    window = locations["output_windows"][1]
    left = locations["stems"]["bass"]["full"][0]
    targets = [i for i in left["sample_indices"] if window["start"] <= i < window["stop"]]
    size = len(targets)
    device = study["device"]
    if (
        device not in ("cpu", "cuda")
        or study["arm_order"] != ORDER
        or set(study["arms"]) != set(ORDER)
        or study["target_left_bass_samples"] != targets
        or size != 199
        or left["omitted"]
        or study["evidence_sha256"] != hashlib.sha256(raw).hexdigest()
        or study["input_pcm_sha256"] != case["input_pcm_sha256"]
        or study["checkpoint_sha256"] != baseline["checkpoint_sha256"]
        or (study["atol"], study["rtol"]) != (1e-5, 1e-4)
        or study["release_eligible"] is not False
    ):
        raise ValueError("Bass study coverage or frozen calibration mismatch")
    if device == "cuda" and (
        study["reference_sha256"] != case["reference_sha256"]
        or study["native_full_sha256"] != case["output_pcm_sha256"]["full"]
    ):
        raise ValueError("CUDA baseline PCM mismatch")

    transitions = {}
    previous_targets = set()
    previous = None
    for name in ORDER:
        rows = study["arms"][name]
        if set(rows) != set(case["full"]):
            raise ValueError(f"Incomplete stem coverage in {name}")
        ratios = rows["bass"]["target_signed_error_over_tolerance"]
        if len(ratios) != size or not all(finite(x) for x in ratios):
            raise ValueError(f"Invalid target measurements in {name}")
        failing = {i for i, x in zip(targets, ratios) if abs(x) > 1}
        peak = max(map(abs, ratios))
        if (
            rows["bass"]["target_failed"] != len(failing)
            or len(failing) > rows["bass"]["failed"]
            or peak > rows["bass"]["max_tolerance_ratio"]
            or (name == "official_target_window" and peak != 0)
        ):
            raise ValueError(f"Inconsistent target measurements in {name}")
        fixed = len(previous_targets - failing)
        introduced = len(failing - previous_targets)
        fixed_total = introduced_total = 0
        for stem, row in rows.items():
            count = row["failed"]
            maximum = row["max_tolerance_ratio"]
            scalars = 2 * locations["samples_per_channel"]
            if (
                type(count) is not int
                or not 0 <= count <= scalars
                or not finite(maximum)
                or maximum < 0
                or (maximum > 1) != (count > 0)
            ):
                raise ValueError(f"Invalid waveform counts in {name}/{stem}")
            if previous is None:
                if device == "cuda" and count != case["full"][stem]["strict_failed_samples"]:
                    raise ValueError(f"CUDA baseline count mismatch for {stem}")
                continue
            before = previous[stem]["failed"]
            removed, added = row["fixed_vs_previous"], row["introduced_vs_previous"]
            if (
                type(removed) is not int
                or type(added) is not int
                or not 0 <= removed <= before
                or not 0 <= added <= scalars - before
                or before - removed + added != count
                or (
                    stem == "bass"
                    and (
                        not 0 <= removed - fixed <= before - len(previous_targets)
                        or not 0
                        <= added - introduced
                        <= scalars - size - (before - len(previous_targets))
                    )
                )
            ):
                raise ValueError(f"Inconsistent paired counts in {name}/{stem}")
            fixed_total += removed
            introduced_total += added
        if previous is None:
            if device == "cuda" and len(failing) != size:
                raise ValueError("CUDA baseline lost frozen left-bass failures")
        else:
            transitions[name] = {
                "targets_fixed": fixed,
                "targets_introduced": introduced,
                "targets_still_failing": len(failing),
                "targets_peak_over_tolerance": peak,
                "outside_targets_fixed": fixed_total - fixed,
                "outside_targets_introduced": introduced_total - introduced,
            }
        previous, previous_targets = rows, failing
    return {"device": device, "target_count": size, "transitions": transitions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    path = parser.parse_args().report
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        print(json.dumps(audit(json.load(stream)), indent=2, allow_nan=False))
