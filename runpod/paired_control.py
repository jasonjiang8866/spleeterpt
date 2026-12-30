"""Narrow paid profile. Never place plaintext or a decryption key in the artifact tree."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from gpu_profile import ADA, MIG24, validate_runtime
from paired_pcm import MANIFEST, PIN, ROOT, SIZE, seal, verify_predictions, verify_reference
from transfer import read_chunk

GPUS = {"4090": ADA, "blackwell": MIG24}


def prepare():
    target = os.environ["SPT_PAIRED_TARGET"]
    if (
        target not in GPUS
        or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or os.environ.get("GITHUB_RUN_ATTEMPT") != "1"
        or os.environ.get("SPT_ALLOW_4090_FALLBACK", "false") != "false"
    ):
        raise ValueError("One explicit first-attempt manual target required")
    import pyrage

    pyrage.x25519.Recipient.from_str(os.environ["SPT_RECIPIENT"])
    ref = Path(os.environ["RUNNER_TEMP"]) / "frozen.pcm"
    verify_reference(ref)
    return target, ref


def validate(report, meta, experiment):
    spec = json.loads(MANIFEST.read_text())
    validate_runtime(report["gpu_runtime"], meta["gpu_id"])
    env = report["environment"]
    if (
        report["study"] != "five-stem-frozen-reference-v1"
        or report["release_eligible"] is not False
        or report["holdout_opened"] is not False
        or report["source_commit"] != meta["commit"]
        or report["experiment"] != experiment
        or report["pod_id"] != meta["pod_id"]
        or report["global_volume_id"] != meta["global_volume_id"]
        or report["device"] != "cuda"
        or report["cli_profile"] != "fft64"
        or report["gpu"] != report["gpu_runtime"]["name"]
        or report["frozen_sha256"] != PIN
        or report["source"] != spec["source"]
        or report["manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        or report["script_sha256"]
        != hashlib.sha256(
            (ROOT / "scripts/compare_five_stem_reference.py").read_bytes()
        ).hexdigest()
        or report["thresholds"] != {"atol": 1e-5, "rtol": 1e-4}
        or report["tf_enable_onednn_opts"] != "0"
        or report["local_onednn_max_cpu_isa"] is not None
        or env["tensorflow"] != "2.18.1"
        or env["torch"] != "2.8.0+cu128"
        or env["cuda"] != "12.8"
        or not env["cpu_model"]
        or not report["driver"]
        or report["private_pcm"]["bytes"] != SIZE * 3
    ):
        raise ValueError("Unexpected paired measurement provenance")


def retrieve(url, token, result, output, meta, experiment, expiry):
    """Download exactly 3 x 25 planar float32 waveforms and encrypt only verified data."""
    if result.get("status") != "passed":
        raise ValueError("Worker did not finish the paired measurement")
    report = result["report"]
    validate(report, meta, experiment)
    chunk = 4 * 1024 * 1024
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        plain = Path(directory) / "private.pcm"
        with plain.open("xb") as stream:
            for offset in range(0, SIZE * 3, chunk):
                length = min(chunk, SIZE * 3 - offset)
                for attempt in range(3):
                    try:
                        data = read_chunk(url, token, offset, length)
                        break
                    except RuntimeError:
                        if attempt == 2 or time.time() > expiry - 180:
                            raise
                        time.sleep(2)
                stream.write(data)
        verify_predictions(plain, report)
        # Preserve the verified plaintext only until the isolated CPU replay step finishes.
        seal(plain, output / "predictions.age", [os.environ["SPT_RECIPIENT"]])
        plain.rename(output.parent / (output.name + ".pcm"))
    (output / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified and encrypted all 75 waveforms", flush=True)


def preflight():
    from benchmark_budget import RATE_CAP, check
    from benchmark_preflight import ReadOnly
    from control import Runpod, identity, owned
    from global_storage import ensure_global, mig_regions
    from gpu_profile import ADA_BLOCK6_RATE_CAP

    repo, repo_id = identity()
    api = Runpod()
    reader = ReadOnly(api)
    if any(owned(p, repo, repo_id) for p in reader.pods()):
        raise RuntimeError("Managed compute already present")
    ensure_global(reader, create=False)
    targets = os.environ["SPT_TARGETS"]
    if os.environ.get("SPT_BENCHMARK_PROFILE") == "synthesis":
        from synthesis_pair import choose_first

        if targets != "pair":
            raise ValueError("Synthesis requires both devices")
        choose_first(reader, mig_regions)
        targets = "blackwell"
    for target in GPUS if targets == "pair" else [targets]:
        cap = ADA_BLOCK6_RATE_CAP if target == "4090" else RATE_CAP
        mig_regions(reader, GPUS[target], rate_cap=cap)
    check(api, reserve=3.0)
    print("Verified budget headroom, storage and capacity. No compute created.")


if __name__ == "__main__":
    try:
        preflight()
    except Exception as error:  # noqa: BLE001 -- never include provider response text
        print(f"Preflight failed: {type(error).__name__}. No compute created.")
        raise SystemExit(1) from None
