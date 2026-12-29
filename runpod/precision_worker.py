"""One private CUDA calibration replay. Only the measurement report leaves the Pod."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from control import NoRedirect
from global_inputs import PREFIX, checked_path, encoded, manifest
from global_storage import valid_id
from gpu_profile import ADA, MIG24
from paired_pcm import ROOT, SIZE, verify_reference
from paired_pcm import manifest as frozen_manifest
from precision_status import READY, mark
from precision_transfer import VALIDATION_SNAPSHOT_SHA256, descriptor

WORKSPACE = Path("/workspace")
GLOBAL = Path("/global")
TARGETS = {ADA: "4090", MIG24: "blackwell"}
GRAPH_FILES = {"model/__init__.py", "utils/tensor.py", "utils/__init__.py", "resources/5stems.json"}


def remaining(deadline):
    seconds = deadline - time.time()
    if seconds <= 0:
        raise TimeoutError("Precision worker deadline exceeded")
    return seconds


def environment(env=None):
    """Check the same contract before setup and again inside the study process."""
    if env is None:
        env = os.environ
    if "SPT_RESULT_TOKEN" in env or "RUNPOD_API_KEY" in env:
        raise ValueError("env-credentials")
    if (
        env.get("SPT_TASK") != "benchmark"
        or env.get("SPT_BENCHMARK_PROFILE") != "paired"
        or env.get("SPT_PRECISION_PAIR") != "true"
    ):
        raise ValueError("env-profile")
    if env.get("TF_ENABLE_ONEDNN_OPTS") != "0" or env.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("env-numerics")
    if env.get("SPT_GPU_ID") not in TARGETS:
        raise ValueError("env-gpu")
    if not re.fullmatch(r"[0-9a-f]{40}", env.get("SPT_COMMIT", "")):
        raise ValueError("env-revision")
    if not re.fullmatch(r"[0-9]+-[0-9]+", env.get("SPT_EXPERIMENT", "")):
        raise ValueError("env-experiment")
    if not valid_id(env.get("RUNPOD_POD_ID")):
        raise ValueError("env-pod")
    if not valid_id(env.get("SPT_GLOBAL_VOLUME_ID")):
        raise ValueError("env-volume")
    if not re.fullmatch(r"[0-9]{1,12}", env.get("SPT_EXPIRY", "")):
        raise ValueError("env-lease")
    expiry = int(env["SPT_EXPIRY"])
    if remaining(expiry) > 3600:
        raise ValueError("env-lease")
    remaining(expiry - 240)
    return TARGETS[env["SPT_GPU_ID"]], expiry - 240


def step(name):
    if os.getenv("SPT_RELAY_COMMITMENT"):
        mark(WORKSPACE, name)


def snapshot_hash():
    # Only read the receipt and provenance, never audio or holdout data on the mount.
    if not os.path.ismount(GLOBAL):
        raise ValueError("Missing existing Global Volume")
    root = GLOBAL / PREFIX
    step("snapshot-provenance")
    provenance = checked_path(root, "musdb18/provenance.json").read_text()
    step("snapshot-manifest")
    snapshot = manifest(provenance, training=False)
    if snapshot["kind"] != PREFIX or snapshot["verified_audio_files"] != 50:
        raise ValueError("Unexpected validation snapshot selection")
    step("snapshot-receipt")
    raw = checked_path(root, "snapshot.json").read_bytes()
    if raw != encoded(snapshot):
        raise ValueError("Validation snapshot differs from reconstructed manifest")
    step("snapshot-digest")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != VALIDATION_SNAPSHOT_SHA256:
        raise ValueError("Unexpected validation snapshot digest")
    return digest


def private_inputs(work, deadline):
    slot = WORKSPACE / "restore.tar"  # Atomic upload slot, never an archive.
    commitment = os.getenv("SPT_RELAY_COMMITMENT")
    receiver = commitment and os.environ["SPT_GPU_ID"] == MIG24
    until = min(time.time() + (420 if commitment and not receiver else 240), deadline)
    while not slot.is_file():
        time.sleep(min(1, remaining(until)))
    remaining(until)
    spec = descriptor()
    if slot.is_symlink() or slot.stat().st_size != (74 if receiver else spec["bytes"]):
        raise ValueError("Invalid calibration transfer")
    if commitment:
        mark(WORKSPACE, "verify-input")
    raw = slot.read_bytes()
    slot.unlink()
    if receiver:
        from precision_volume import consume

        if hashlib.sha256(raw).hexdigest() != os.environ["SPT_RELAY_IDENTITY_SHA256"]:
            raise ValueError("Unexpected ephemeral receiver")
        raw = consume(
            GLOBAL,
            os.environ["SPT_EXPERIMENT"],
            commitment,
            raw.decode("ascii"),
            os.environ["SPT_RELAY_CIPHERTEXT_SHA256"],
        )
    if (
        len(raw) != spec["bytes"]
        or hashlib.sha256(raw).hexdigest() != spec["sha256"]
        or hashlib.sha256(raw[SIZE:]).hexdigest() != frozen_manifest()["source"]["audio_sha256"]
    ):
        raise ValueError("Calibration transfer digest mismatch")
    frozen, audio = work / "frozen.pcm", work / "audio_example.mp3"
    frozen.write_bytes(memoryview(raw)[:SIZE])
    verify_reference(frozen)
    audio.write_bytes(raw[SIZE:])
    return frozen, audio


def graph_sources(upstream, deadline):
    pins = json.loads((ROOT / "scripts/frame_tf_sources.json").read_text())
    commit = frozen_manifest()["source"]["upstream_commit"]
    if pins["commit"] != commit or set(pins["sha256"]) != GRAPH_FILES:
        raise ValueError("Unexpected upstream source inventory")
    client = urllib.request.build_opener(NoRedirect)
    for name, expected in pins["sha256"].items():
        url = f"https://raw.githubusercontent.com/deezer/spleeter/{commit}/spleeter/{name}"
        with client.open(url, timeout=min(30, remaining(deadline))) as response:
            raw = response.read(2 * 1024**2)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Upstream graph digest mismatch")
        path = upstream / "spleeter" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def finish(report, path, output, target, frozen, audio, deadline):
    from precision_volume import cleanup, publish

    commitment = os.getenv("SPT_RELAY_COMMITMENT")
    experiment = report["experiment"]
    published = None
    if commitment:
        remaining(deadline - 60)
        if target == "4090":
            # Publish only after the measurement has passed independent checks.
            checksum = published = publish(
                GLOBAL,
                experiment,
                commitment,
                os.environ["SPT_RELAY_RECIPIENT"],
                frozen.read_bytes() + audio.read_bytes(),
            )
        else:
            checksum = os.environ["SPT_RELAY_CIPHERTEXT_SHA256"]
        report["relay"] = {
            "state": "written" if published else "consumed",
            "commitment": commitment,
            "ciphertext_sha256": checksum,
        }
    try:
        path.write_text(json.dumps(report, allow_nan=False))
        remaining(deadline)
        os.link(path, output)
    except BaseException:
        if published:
            cleanup(GLOBAL, experiment, commitment, published)
        raise


def run(output):
    os.umask(0o077)

    step("environment")
    target, deadline = environment()
    step("snapshot")
    snapshot = snapshot_hash()
    step("imports")
    sys.path.insert(0, str(ROOT / "scripts"))
    from compare_cuda_precision import validate
    from study_cuda_precision import hardware

    step("cuda")
    runtime, driver = hardware("cuda", target, progress=step)

    def command(*args):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True, timeout=remaining(deadline))

    step("workspace")
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as tmp:
        work = Path(tmp)
        weights, upstream, path = work / "weights", work / "upstream", work / "report.json"
        step("policy-tests")
        command("-m", "pytest", "-q", "tests/test_cuda_precision_policy.py")
        step("graph")
        graph_sources(upstream, deadline)
        step("weights")
        command("scripts/prepare_five_stem.py", "--work", weights)
        # Delay the first private byte (or the receiver key) until setup succeeds.
        step(READY)
        frozen, audio = private_inputs(work, deadline)
        step("measure")
        command(
            "scripts/study_cuda_precision.py",
            weights,
            upstream,
            frozen,
            "--audio",
            audio,
            "--output",
            path,
            "--device",
            "cuda",
            "--target",
            target,
        )
        step("verify-report")
        report = json.loads(path.read_text())
        validate(report, os.environ["SPT_GPU_ID"])
        if (
            report["source_commit"] != os.environ["SPT_COMMIT"]
            or report["runtime"] != runtime
            or report["driver"] != driver
        ):
            raise ValueError("Precision measurement provenance changed")
        report.update(
            experiment=os.environ["SPT_EXPERIMENT"],
            pod_id=os.environ["RUNPOD_POD_ID"],
            global_volume_id=os.environ["SPT_GLOBAL_VOLUME_ID"],
            snapshot_sha256=snapshot,
            transfer=descriptor(),
        )
        step("publish")
        finish(report, path, output, target, frozen, audio, deadline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
