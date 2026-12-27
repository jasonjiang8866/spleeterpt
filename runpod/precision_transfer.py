"""Stage only the authorized private calibration pair. No credentials on the GPU."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from paired_pcm import ROOT, SIZE, manifest, verify_reference

LENGTH = 61_976_587
DIGEST = "b8192e75f222c49d81c35b7130e20e36014cd67e90a86e4ebabe96319d5e4347"
# step90-validation-v1, as recorded by the 50-file validation benchmark and
# the five-stem CUDA study. The 500-file training snapshot is a different object.
VALIDATION_SNAPSHOT_SHA256 = "308c47f1005e1409b6f4f592480a708ffea4d6c92ac0c15fb10f1908810a1bec"


def descriptor():
    return {"bytes": LENGTH, "sha256": DIGEST}


def verify(bundle):
    if (
        bundle.is_symlink()
        or bundle.resolve().is_relative_to(ROOT)
        or not bundle.is_file()
        or bundle.stat().st_size != LENGTH
    ):
        raise ValueError("Expected the private calibration bundle outside the checkout")
    with bundle.open("rb") as src:
        frozen = src.read(SIZE)
        audio = src.read(LENGTH - SIZE + 1)
    digest = hashlib.sha256(frozen)
    digest.update(audio)
    if (
        digest.hexdigest() != DIGEST
        or hashlib.sha256(audio).hexdigest() != manifest()["source"]["audio_sha256"]
    ):
        raise ValueError("Calibration bundle SHA-256 mismatch")
    with tempfile.TemporaryDirectory(dir=bundle.parent) as staging:
        ref = Path(staging) / "frozen.pcm"
        ref.write_bytes(frozen)
        verify_reference(ref)


def pack(reference, audio, output):
    verify_reference(reference)
    if output.resolve().is_relative_to(ROOT) or audio.stat().st_size != LENGTH - SIZE:
        raise ValueError("Check private destination and audio size")
    with output.open("xb") as dst:
        try:
            with reference.open("rb") as src:
                shutil.copyfileobj(src, dst)
            dst.write(audio.read_bytes())
            dst.flush()
            verify(output)
        except Exception:
            output.unlink(missing_ok=True)
            raise


def location():
    return Path(os.environ["RUNNER_TEMP"]) / "precision.bundle"


def stage():
    """The owner supplies one short-lived private object, never a public media URL."""
    from control import NoRedirect

    url = os.environ.pop("SPT_PRECISION_INPUT_URL")
    parts = urllib.parse.urlsplit(url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or not parts.hostname.endswith(
            (".blob.core.windows.net", ".amazonaws.com", ".r2.cloudflarestorage.com")
        )
        or parts.username is not None
        or parts.port is not None
        or parts.fragment
        or not parts.query
    ):
        raise ValueError("Expected a short-lived signed private storage URL")
    dest = location()
    if dest.resolve().is_relative_to(ROOT):
        raise ValueError("Private input inside checkout")
    with dest.open("xb") as dst:
        try:
            with urllib.request.build_opener(NoRedirect).open(url, timeout=90) as src:
                if src.status != 200 or int(src.headers.get("Content-Length", -1)) != LENGTH:
                    raise ValueError("Incorrect object size")
                dst.write(src.read(LENGTH + 1))
            dst.flush()
            verify(dest)
        except Exception:
            dest.unlink(missing_ok=True)
            raise


def prepare():
    target = os.environ["SPT_PAIRED_TARGET"]
    required = {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_RUN_ATTEMPT": "1",
        "SPT_CONFIRM_BENCHMARK": "true",
        "SPT_PRECISION_PAIR": "true",
        "SPT_PAIR_BOTH": "true",
        "SPT_BENCHMARK_PROFILE": "paired",
    }
    if (
        target not in {"4090", "blackwell"}
        or any(os.environ.get(k) != v for k, v in required.items())
        or os.environ.get("SPT_ALLOW_4090_FALLBACK", "false") != "false"
    ):
        raise ValueError("Explicit paired first-attempt manual dispatch on main required")
    if os.getenv("SPT_RELAY_COMMITMENT"):
        from precision_relay import digest, identity_path

        digest(os.environ["SPT_RELAY_COMMITMENT"])
        if location().exists() or os.getenv("SPT_PRECISION_INPUT_URL"):
            raise ValueError("Cannot mix input transport modes")
        return target, identity_path()
    verify(location())
    return target, location()


def upload(url, token, reference):
    from transfer import _upload

    verify(reference)
    _upload(url, token, reference, descriptor())


def retrieve(result, output, meta, experiment):
    from compare_cuda_precision import validate

    if result.get("status") != "passed":
        raise ValueError("Incomplete precision study")
    report = result["report"]
    expected = {
        "source_commit": meta["commit"],
        "global_volume_id": meta["global_volume_id"],
        "pod_id": meta["pod_id"],
        "experiment": experiment,
        "snapshot_sha256": VALIDATION_SNAPSHOT_SHA256,
        "transfer": descriptor(),
    }
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Unmatched precision measurement")
    validate(report, meta["gpu_id"])
    # Keep the device report private. Only the comparator's fixed fields leave the runner.
    with (output / "measurement.json").open("x") as dst:
        json.dump(report, dst, allow_nan=False)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("stage")
    packer = sub.add_parser("pack")
    for arg in ("reference", "audio", "output"):
        packer.add_argument(arg, type=Path)
    args = parser.parse_args()
    try:
        if args.action == "stage":
            stage()
        else:
            pack(args.reference, args.audio, args.output)
    except Exception as error:  # noqa: BLE001 -- redact the private URL
        raise SystemExit(f"Private input verification failed ({type(error).__name__})") from None
