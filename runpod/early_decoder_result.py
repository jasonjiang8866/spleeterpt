"""Verify the four-arm native decoder screen against its five frozen calibration inputs."""

import math
import re

ARMS = ("native", "block_1", "block_2", "both")
PAIRS = (
    ("native", "block_1"),
    ("native", "block_2"),
    ("native", "both"),
    ("block_1", "both"),
    ("block_2", "both"),
)


def audit(study, cli, *, device, commit):
    calibration = cli["calibration"]
    if (
        study["device"] != device
        or study["source_commit"] != commit
        or study["bounded_fft_batch_policy"] != "auto"
        or study["reference_run"] != 46253940046
        or study["release_eligible"] is not False
        or study["checkpoint_sha256"] != cli["checkpoint_sha256"]
        or tuple(study["scopes"]) != ARMS
        or (study["atol"], study["rtol"]) != (1e-5, 1e-4)
        or set(study["cases"]) != set(calibration)
        or len(calibration) != 5
    ):
        raise ValueError("Wrong native decoder study identity or coverage")
    loc = calibration["music_multiwindow"]["failure_locations"]
    left = loc["stems"]["bass"]["full"][0]
    window = loc["output_windows"][1]
    targets = [i for i in left["sample_indices"] if window["start"] <= i < window["stop"]]
    if left["omitted"] or len(targets) != 199 or study["targets"] != targets:
        raise ValueError("Wrong frozen bass coordinates")
    summary = {
        m: {a: {"passed": 0, "failed_samples": 0} for a in ARMS} for m in ("full", "bounded")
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
            if set(arms) != set(ARMS) or set(data["contrasts"]) != {
                f"{x}_to_{y}" for x, y in PAIRS
            }:
                raise ValueError("Incomplete decoder arms or contrasts")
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
            for x, y in PAIRS:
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
