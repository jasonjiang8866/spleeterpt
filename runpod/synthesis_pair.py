"""Fixed-spectrum CUDA control. Keep the runner-side verifier standard-library only."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from benchmark_budget import RATE_CAP
from global_storage import NoGpuCapacity
from gpu_profile import ADA, ADA_BLOCK6_RATE_CAP, MIG24, RTX5090, validate_runtime
from paired_pcm import ROOT
from precision_transfer import VALIDATION_SNAPSHOT_SHA256

STUDY = "five-stem-synthesis-pair-v1"
IMAGE = "runpod/pytorch@sha256:cb154fcca15d1d6ce858cfa672b76505e30861ef981d28ec94bd44168767d853"
GPUS = {"4090": ADA, "5090": RTX5090, "blackwell": MIG24}
CAPS = {"4090": ADA_BLOCK6_RATE_CAP, "5090": 1.39, "blackwell": RATE_CAP}
LEASES = {"4090": 1200, "5090": 720, "blackwell": 1200}
PROBE = ROOT / "scripts/probe_synthesis_batches.py"
FIXTURE = {
    "fixture": "uniform-q23",
    "input_sha256": "41973e0b2f8a0964f6bd96577a645a0318ffc8f96886991cdda4bf846f358574",
    "seed": 20261229,
    "threads": 2,
    "samples": 1048713,
    "blocks": [512, 512, 5],
    "joins": [[520192, 523264], [1044480, 1047552]],
    "output_scalars": 10487130,
    "inverse_scalars": 42147840,
}
HASHES = ("inverse_sha256", "window_sha256", "output_sha256")


def require(condition):
    if not condition:
        raise ValueError("Fixed-spectrum evidence or launch guard failed")


def fallback_enabled():
    flag = os.environ.get("SPT_SYNTHESIS_ALLOW_5090", "false")
    require(flag in {"true", "false"})
    return flag == "true"


def choose_first(api, quote):
    """Resolve before creation only. Price, transport and malformed quotes must fail closed."""
    allow = fallback_enabled()
    try:
        return "4090", quote(api, ADA, rate_cap=CAPS["4090"])
    except NoGpuCapacity:
        if not allow:
            raise
    print("No 4090 capacity. Checking the authorized RTX 5090.", flush=True)
    return "5090", quote(api, RTX5090, rate_cap=CAPS["5090"])


def first_target():
    candidates = [key for key in ("4090", "5090") if folder(key).exists()]
    if not candidates:
        raise FileNotFoundError("Missing first synthesis receipt")
    require(len(candidates) == 1 and (candidates[0] == "4090" or fallback_enabled()))
    return candidates[0]


def target_from_env():
    env = os.environ
    target = env.get("SPT_PAIRED_TARGET")
    # The dispatch can authorize a fallback but cannot force a direct 5090 lease.
    require(target in {"4090", "blackwell"} and env.get("SPT_TARGETS") == "pair")
    require(
        env.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and env.get("GITHUB_RUN_ATTEMPT") == "1"
    )
    require(env.get("SPT_EXPECTED_SHA") == env["GITHUB_SHA"])
    require(env.get("SPT_ALLOW_4090_FALLBACK", "false") == "false")
    require(env.get("SPT_FFT_BATCH_STUDY", "false") == "false")
    return target


def counter(value, bound):
    require(type(value) is int and 0 <= value <= bound)


def validate_measurement(m, *, cpu=False):
    require(set(m) == set(FIXTURE) | set(HASHES) | {"device", "torch", "results"})
    for key, value in FIXTURE.items():
        require(json.dumps(m[key]) == json.dumps(value))
    for key in HASHES:
        require(re.fullmatch("[0-9a-f]{64}", m[key]))
    require(m["device"] == ("cpu" if cpu else "cuda"))
    require(m["torch"] == ("2.8.0+cpu" if cpu else "2.8.0+cu128"))
    require(set(m["results"]) == {"fixed", "native", "pad_last"})
    counts = {"refold", "frames", "tail", "frames_vs_refold", "tail_vs_refold"}
    inside = 10 * sum(hi - lo for lo, hi in FIXTURE["joins"])
    for arm, row in m["results"].items():
        require(set(row) == counts | {"inverse_by_block", "windowed_by_block", "inverse_changes"})
        before, after = row["inverse_by_block"], row["windowed_by_block"]
        for n, a, b in zip(FIXTURE["blocks"], before, after, strict=True):
            counter(a, n * 10 * 4096)
            counter(b, n * 10 * 4096)
            if not a:
                require(not b)
        counter(row["inverse_changes"], m["inverse_scalars"])
        require(sum(before) == row["inverse_changes"])
        if arm == "fixed":
            require(not sum(before))
        for key in counts:
            item = row[key]
            require(set(item) == {"at_joins", "elsewhere"})
            counter(item["at_joins"], inside)
            counter(item["elsewhere"], m["output_scalars"] - inside)
        for area in ("at_joins", "elsewhere"):
            refold = row["refold"][area]
            if not sum(after):
                require(refold == 0)
            for mode in ("tail", "frames"):
                a, b = row[mode][area], row[mode + "_vs_refold"][area]
                require(abs(a - b) <= refold <= a + b)


def provenance(commit, experiment, pod, volume):
    return {
        "study": STUDY,
        "source_commit": commit,
        "experiment": experiment,
        "pod_id": pod,
        "global_volume_id": volume,
        "snapshot_sha256": VALIDATION_SNAPSHOT_SHA256,
        "script_sha256": hashlib.sha256(PROBE.read_bytes()).hexdigest(),
        "cuda": "12.8",
        "holdout_opened": False,
        "release_eligible": False,
    }


def validate(report, meta, experiment):
    fixed = provenance(meta["commit"], experiment, meta["pod_id"], meta["global_volume_id"])
    require(set(report) == set(fixed) | {"runtime", "driver", "measurement"})
    for key, value in fixed.items():
        require(report[key] == value and type(report[key]) is type(value))
    rt = report["runtime"]
    require(
        set(rt) == {"requested_gpu", "device_count", "name", "capability", "total_memory_bytes"}
    )
    require(type(rt["device_count"]) is int and type(rt["total_memory_bytes"]) is int)
    require(isinstance(rt["capability"], list) and all(type(v) is int for v in rt["capability"]))
    validate_runtime(rt, meta["gpu_id"], synthesis=True)
    require(re.fullmatch(r"[0-9]{2,4}(?:\.[0-9]{1,5}){1,3}", report["driver"]))
    validate_measurement(report["measurement"])


def worker(output):
    env = os.environ
    require("RUNPOD_API_KEY" not in env and "SPT_RESULT_TOKEN" not in env)
    require(env["SPT_TASK"] == "benchmark" and env["SPT_BENCHMARK_PROFILE"] == "synthesis")
    require(re.fullmatch("[0-9]+-1", env["SPT_EXPERIMENT"]))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(commit == env["SPT_COMMIT"])
    from precision_worker import snapshot_hash

    require(snapshot_hash() == VALIDATION_SNAPSHOT_SHA256)
    sys.path.insert(0, str(ROOT / "scripts"))
    import torch
    from probe_synthesis_batches import run
    from study_cuda_precision import hardware

    target = next(k for k, v in GPUS.items() if v == env["SPT_GPU_ID"])
    torch.set_num_threads(2)
    runtime, driver = hardware("cuda", target, synthesis=True)
    report = provenance(
        commit, env["SPT_EXPERIMENT"], env["RUNPOD_POD_ID"], env["SPT_GLOBAL_VOLUME_ID"]
    )
    measurement = run(FIXTURE["samples"], "cuda", portable=True)
    report.update(runtime=runtime, driver=driver, measurement=measurement)
    # Normalize tuples before applying the exact same schema as the runner.
    normalized = json.loads(json.dumps(report, allow_nan=False))
    validate(
        normalized,
        {
            "commit": commit,
            "pod_id": report["pod_id"],
            "global_volume_id": report["global_volume_id"],
            "gpu_id": GPUS[target],
        },
        report["experiment"],
    )
    output.write_text(json.dumps(normalized, allow_nan=False))


def folder(target):
    return Path(os.environ["RUNNER_TEMP"]) / ("synthesis-" + target)


def receipt(target, commit, experiment, volume):
    root = folder(target)
    meta = json.loads((root / "provision.json").read_bytes())
    require(meta["commit"] == commit and meta["image"] == IMAGE and meta["gpu_id"] == GPUS[target])
    require(meta["benchmark_profile"] == "synthesis" and meta["global_volume_id"] == volume)
    require(meta["cleanup_confirmed"] is True and meta["measurement_verified"] is True)
    report = json.loads((root / "measurement.json").read_bytes())
    validate(report, meta, experiment)
    rate, elapsed = meta["cost_per_hour"], meta["controller_elapsed_seconds"]
    require(type(rate) in (int, float) and 0 < rate <= CAPS[target])
    require(meta["budget"]["lease_seconds"] == LEASES[target])
    require(meta["gpu_rate_cap_usd_per_hour"] == CAPS[target])
    require(type(elapsed) in (int, float) and 0 < elapsed <= LEASES[target])
    cost = rate * elapsed / 3600
    require(math.isclose(meta["compute_cost_upper_estimate_usd"], cost))
    return {key: report[key] for key in ("runtime", "driver", "measurement")} | {
        "hourly_usd": rate,
        "lease_seconds": LEASES[target],
        "controller_seconds": elapsed,
        "compute_estimate_usd": cost,
        "cleanup_confirmed": True,
    }


def summarize():
    env = os.environ
    experiment = env["GITHUB_RUN_ID"] + "-1"
    commit = env["GITHUB_SHA"]
    first = first_target()
    volume = json.loads((folder(first) / "provision.json").read_bytes())["global_volume_id"]
    devices = {k: receipt(k, commit, experiment, volume) for k in (first, "blackwell")}
    summary = {
        "study": STUDY,
        "source_commit": commit,
        "experiment": experiment,
        "image": IMAGE,
        "script_sha256": hashlib.sha256(PROBE.read_bytes()).hexdigest(),
        "cuda": "12.8",
        "lease_seconds": max(LEASES[k] for k in devices),
        "first_target": first,
        "devices": devices,
        "holdout_opened": False,
        "release_eligible": False,
    }
    path = Path(env["RUNNER_TEMP"]) / "synthesis-summary.json"
    with path.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--check-cpu", type=Path)
    group.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize()
    elif args.check_cpu:
        validate_measurement(json.loads(args.check_cpu.read_bytes()), cpu=True)
    else:
        worker(args.output)
