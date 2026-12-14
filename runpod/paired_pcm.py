"""Pinned calibration transport. No untrusted filenames, archives, or serialized objects."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "scripts/five_stem_reference.json"
PIN = "d4c50ed8848fac3846e29e80b35ac31ac276a2c6a0acfab85c4bce5ab98a4c9f"
SIZE = 61_713_720
STREAMS = ("local", "full", "bounded")


def manifest():
    spec = json.loads(MANIFEST.read_text())
    if spec["sha256"] != PIN or spec["bytes"] != SIZE:
        raise ValueError("Expected the PR 83 frozen reference")
    return spec


def descriptor():
    return {"bytes": SIZE, "sha256": PIN}


def verify_reference(path):
    """Check the whole file and every planar stereo stem before any GPU request."""
    spec = manifest()
    if path.is_symlink() or path.resolve().is_relative_to(ROOT) or path.stat().st_size != SIZE:
        raise ValueError("Private reference path or length mismatch")
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for name in spec["case_order"]:
            case = spec["cases"][name]
            for stem in spec["instruments"]:
                block = stream.read(case["samples"] * 8)
                if hashlib.sha256(block).hexdigest() != case["reference_sha256"][stem]:
                    raise ValueError(f"Wrong frozen PCM at {name}/{stem}")
                h.update(block)
        if stream.read(1) or h.hexdigest() != PIN:
            raise ValueError("Wrong frozen PCM digest")


def verify_predictions(path, report):
    """Exact 75 waveforms, case then stream then stem. Recheck the bytes used for scoring."""
    spec = manifest()
    bundle = report["private_pcm"]
    streams = STREAMS if report["device"] == "cuda" else ("local", "default", "precision")
    if (
        bundle["bytes"] != SIZE * 3
        or path.stat().st_size != SIZE * 3
        or bundle["streams"] != list(streams)
        or bundle["layout"] != "case/stream/stem/channel/frame:<f4"
    ):
        raise ValueError("Missing or truncated private PCM")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for name in spec["case_order"]:
            case = spec["cases"][name]
            row = report["calibration"][name]
            if row["input_pcm_sha256"] != case["input_pcm_sha256"]:
                raise ValueError("Wrong calibration input")
            for mode in streams:
                for stem in spec["instruments"]:
                    block = stream.read(case["samples"] * 8)
                    expected = (
                        row["local_sha256"][stem]
                        if mode == "local"
                        else row["modes"][mode][stem]["output_pcm_sha256"]
                    )
                    if hashlib.sha256(block).hexdigest() != expected:
                        raise ValueError(f"Wrong private PCM at {name}/{mode}/{stem}")
                    h.update(block)
        if stream.read(1) or h.hexdigest() != bundle["sha256"]:
            raise ValueError("Private PCM digest mismatch")


def private_file(path):
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Keep private files outside the checkout")
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def seal(source, out, recipients):
    import pyrage

    keys = [pyrage.x25519.Recipient.from_str(item) for item in recipients]
    with source.open("rb") as plain, private_file(out) as sealed:
        pyrage.encrypt_io(plain, sealed, keys)


def receive(source, out, key, report=None, *, metadata=False):
    """Never expose partial plaintext, including on an invalid age authentication tag."""
    import pyrage

    if key.stat().st_mode & 0o077 or key.is_symlink() or out.resolve().is_relative_to(ROOT):
        raise ValueError("Unsafe key permissions or output path")
    expected_size = SIZE * (3 if report is not None else 1)
    low, high = (0, 2_000_000) if metadata else (expected_size, expected_size + 1_000_000)
    if not low < source.stat().st_size < high:
        raise ValueError("Unexpected ciphertext length")
    identity = pyrage.x25519.Identity.from_str(key.read_text().strip())
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        plain = Path(tmp) / "received"
        with source.open("rb") as encrypted, private_file(plain) as stream:
            pyrage.decrypt_io(encrypted, stream, [identity])
        if metadata:
            if not isinstance(json.loads(plain.read_bytes()), dict):
                raise ValueError("Expected measurement metadata")
        elif report is None:
            verify_reference(plain)
        else:
            verify_predictions(plain, report)
        os.link(plain, out)


if __name__ == "__main__":
    import argparse

    import pyrage

    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    keygen = subs.add_parser("keygen")
    keygen.add_argument("key", type=Path)
    publish = subs.add_parser("send-reference")
    publish.add_argument("source", type=Path)
    publish.add_argument("output", type=Path)
    publish.add_argument("recipient", nargs="+")
    metadata = subs.add_parser("seal-json")
    metadata.add_argument("source", type=Path)
    metadata.add_argument("recipient")
    read = subs.add_parser("receive")
    read.add_argument("source", type=Path)
    read.add_argument("output", type=Path)
    read.add_argument("key", type=Path)
    kind = read.add_mutually_exclusive_group()
    kind.add_argument("--report", type=Path)
    kind.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.action == "keygen":
        identity = pyrage.x25519.Identity.generate()
        with private_file(args.key) as stream:
            stream.write((str(identity) + "\n").encode())
        print(identity.to_public())
    elif args.action == "send-reference":
        verify_reference(args.source)
        seal(args.source, args.output, args.recipient)
    elif args.action == "seal-json":
        if args.source.name not in {"paired.json", "provision.json", "comparison.json"}:
            parser.error("Unexpected metadata filename")
        seal(args.source, args.source.with_suffix(".json.age"), [args.recipient])
    else:
        receive(
            args.source,
            args.output,
            args.key,
            json.loads(args.report.read_text()) if args.report else None,
            metadata=args.json,
        )
        print("Verified", args.output.name, args.output.stat().st_size, "bytes")
