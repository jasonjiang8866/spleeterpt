"""One calibration-only FFT64 replay. Private files live on ephemeral worker disk."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from global_inputs import PREFIX, checked_path, encoded, manifest
from gpu_profile import validate_runtime
from paired_pcm import ROOT, verify_predictions, verify_reference
from quality import command


def run(output):
    import torch

    os.umask(0o077)
    work = Path("/workspace/paired")
    work.mkdir()
    reference = Path("/workspace/restore.tar")  # Transport slot, never unpack a tar.
    predictions = Path("/workspace/checkpoint.tar")
    if torch.__version__ != "2.8.0+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError("Unexpected CUDA runtime")
    runtime = {
        "requested_gpu": os.environ["SPT_GPU_ID"],
        "name": torch.cuda.get_device_name(),
        "device_count": torch.cuda.device_count(),
        "capability": list(torch.cuda.get_device_capability()),
        "total_memory_bytes": torch.cuda.get_device_properties().total_memory,
    }
    validate_runtime(runtime, runtime["requested_gpu"])
    if not os.path.ismount("/global"):
        raise ValueError("Missing existing Global Volume")
    root = Path("/global") / PREFIX
    snapshot = manifest(checked_path(root, "musdb18/provenance.json").read_text())
    raw = checked_path(root, "snapshot.json").read_bytes()
    if raw != encoded(snapshot):
        raise ValueError("Unverified global input snapshot")
    # No audio read from the mount. No holdout code path.
    deadline = min(time.time() + 240, int(os.environ["SPT_EXPIRY"]) - 240)
    while not reference.is_file() and time.time() < deadline:
        time.sleep(1)
    verify_reference(reference)
    pins = json.loads((ROOT / "scripts/five_stem_source.json").read_text())
    upstream = work / "upstream"
    command("git", "clone", "-q", "https://github.com/deezer/spleeter.git", upstream)
    command("git", "-C", upstream, "checkout", "--detach", pins["upstream_commit"])
    command(sys.executable, "scripts/prepare_five_stem.py", "--work", work / "weights")
    path = work / "report.json"
    command(
        sys.executable,
        "scripts/compare_five_stem_reference.py",
        "cuda",
        "--reference",
        reference,
        "--output",
        path,
        "--private-pcm",
        predictions,
        "--upstream-root",
        upstream,
        "--weights",
        work / "weights",
    )
    report = json.loads(path.read_text())
    verify_predictions(predictions, report)
    report.update(
        gpu_runtime=runtime,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        )
        .strip()
        .splitlines()[0],
        experiment=os.environ["SPT_EXPERIMENT"],
        pod_id=os.environ["RUNPOD_POD_ID"],
        global_volume_id=os.environ["SPT_GLOBAL_VOLUME_ID"],
        snapshot_sha256=hashlib.sha256(raw).hexdigest(),
        holdout_opened=False,
    )
    output.write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
