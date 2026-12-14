"""Offline check of the private PR 83 PCM, exact dual scores and cross-device errors."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from compare_five_stem_reference import (
    MODES,
    ROOT,
    checked_manifest,
    paired,
    score,
    summarize,
    unpack,
)

sys.path.insert(0, str(ROOT / "runpod"))
from gpu_profile import ADA, MIG24
from paired_control import validate
from paired_pcm import STREAMS, verify_predictions, verify_reference


def read_pcm(path, spec):
    data = np.memmap(path, mode="r", dtype="<f4")
    offset = 0
    cases = {}
    for name in spec["case_order"]:
        n = spec["cases"][name]["samples"]
        cases[name] = {}
        for stream in STREAMS:
            group = cases[name][stream] = {}
            for stem in spec["instruments"]:
                group[stem] = data[offset : offset + 2 * n].reshape(2, n)
                offset += 2 * n
    if offset != data.size:
        raise ValueError("Incomplete or trailing PCM")
    return cases


def replay(spec, frozen, report, pcm):
    for name, streams in pcm.items():
        row = report["calibration"][name]
        for stem, ref in frozen[name].items():
            local = streams["local"][stem]
            if score(ref, local)[0] != row["reference_drift"][stem]:
                raise ValueError(f"Reference drift mismatch: {name}/{stem}")
            for mode in MODES:
                if paired(ref, local, streams[mode][stem]) != row["modes"][mode][stem]:
                    raise ValueError(f"Dual score mismatch: {name}/{mode}/{stem}")
    summary = summarize(report["calibration"], spec, "cuda")
    if summary != report["summary"]:
        raise ValueError("Inconsistent summary")
    return summary


def load(folder, spec, frozen, checkpoint):
    report = json.loads((folder / "paired.json").read_text())
    meta = json.loads((folder / "provision.json").read_text())
    if (
        not meta["cleanup_confirmed"]
        or not meta["private_export_verified"]
        or not meta["reference_delivered"]
        or meta["frozen_sha256"] != spec["sha256"]
        or report["tf_checkpoint_files"] != checkpoint
        or set(report["calibration"]) != set(frozen)
    ):
        raise ValueError("Missing provenance or cleanup")
    validate(report, meta, "-".join(meta["pod_name"].split("-")[2:4]))
    path = folder.with_name(folder.name + ".pcm")
    verify_predictions(path, report)
    pcm = read_pcm(path, spec)
    replay(spec, frozen, report, pcm)
    print("Verified both scores for all predictions")
    return meta, report, pcm


def delta(a, b):
    diff = np.abs(np.asarray(a, dtype=np.float64) - b)
    return {
        "max_absolute": float(diff.max()),
        "rms": float(np.sqrt(np.mean(diff**2))),
        "different_samples": int(np.count_nonzero(diff)),
    }


def compare(frozen, first, second):
    a, ra, xa = first
    b, rb, xb = second
    if (
        a["gpu_id"] != ADA
        or b["gpu_id"] != MIG24
        or a["pod_id"] == b["pod_id"]
        or any(a[k] != b[k] for k in ("image", "frozen_sha256", "commit", "global_volume_id"))
        or any(
            ra[k] != rb[k] for k in ("source", "thresholds", "manifest_sha256", "snapshot_sha256")
        )
        or any(
            ra["environment"][k] != rb["environment"][k]
            for k in ("torch", "cuda", "tensorflow", "numpy", "thread_settings")
        )
    ):
        raise ValueError("Require distinct 4090 and Blackwell runs with matched controls")
    rows = []
    for name, stems in frozen.items():
        for stem, reference in stems.items():
            local_a, local_b = xa[name]["local"][stem], xb[name]["local"][stem]
            row = {
                "case": name,
                "stem": stem,
                "local_tf_delta": delta(local_a, local_b),
                "local_tf_same_hash": ra["calibration"][name]["local_sha256"][stem]
                == rb["calibration"][name]["local_sha256"][stem],
            }
            for mode in MODES:
                left, right = xa[name][mode][stem], xb[name][mode][stem]
                failures_a = score(reference, left)[1]
                failures_b = score(reference, right)[1]
                row[mode] = {
                    "prediction_delta": delta(left, right),
                    "failed_both": int((failures_a & failures_b).sum()),
                    "failed_4090_only": int((failures_a & ~failures_b).sum()),
                    "failed_blackwell_only": int((failures_b & ~failures_a).sum()),
                }
            rows.append(row)
    return {
        "release_eligible": False,
        "holdout_opened": False,
        "commit": a["commit"],
        "frozen_sha256": a["frozen_sha256"],
        "local_tf_hash_matches": sum(row["local_tf_same_hash"] for row in rows),
        "4090": ra["summary"],
        "blackwell": rb["summary"],
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(args.runs) > 2 or (len(args.runs) == 2) != bool(args.output):
        parser.error("Use --output only with both devices in 4090, Blackwell order")
    spec, checkpoint = checked_manifest()
    verify_reference(args.reference)
    frozen = unpack(args.reference.read_bytes(), spec)
    print("Verified reference", spec["sha256"])
    runs = [load(folder, spec, frozen, checkpoint) for folder in args.runs]
    if args.output:
        result = compare(frozen, *runs)
        with args.output.open("x") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
