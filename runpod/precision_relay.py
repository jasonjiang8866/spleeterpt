"""Bind an ephemeral age key and encrypted Global Volume object to one manual pair."""

import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

from paired_pcm import ROOT
from precision_status import stage

COMMITMENT = "SPT_RELAY_COMMITMENT"


def digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Invalid relay commitment or digest")
    return value


def identity_path():
    directory = Path(os.environ["RUNNER_TEMP"])
    if directory.resolve().is_relative_to(ROOT):
        raise ValueError("Private relay keys cannot be inside the checkout")
    return directory / "precision-relay.agekey"


def check_limits():
    from benchmark_budget import LEASE_SECONDS, RATE_CAP
    from gpu_profile import ADA_BLOCK6_RATE_CAP

    if (
        not 0 < LEASE_SECONDS <= 3600
        or not 0 < ADA_BLOCK6_RATE_CAP <= 0.90
        or not 0 < RATE_CAP <= 0.69
    ):
        raise ValueError("Pair exceeds approved duration or pricing")
    # Reserve at least $1.41 of the $3 envelope for transfer, storage and cleanup.
    # Provider billing may lag. This is a planning bound, not a billing meter.
    compute = (Decimal(str(ADA_BLOCK6_RATE_CAP)) + Decimal(str(RATE_CAP))) * LEASE_SECONDS / 3600
    if compute + Decimal("1.41") > Decimal("3.00"):
        raise ValueError("Insufficient allowance for non-compute charges")


def generate():
    from pyrage import x25519

    digest(os.environ[COMMITMENT])
    check_limits()
    identity = str(x25519.Identity.generate()).encode("ascii")
    if len(identity) != 74:
        raise ValueError("Unexpected identity length")
    with os.fdopen(
        os.open(identity_path(), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as f:
        f.write(identity)


def identity_descriptor(path):
    if (
        path != identity_path()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != 74
    ):
        raise ValueError("Missing private receiver key")
    return {"bytes": 74, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def provision(target, path, experiment):
    """Only public encryption material and fingerprints enter Pod configuration."""
    from pyrage import x25519

    check_limits()
    commitment = digest(os.environ[COMMITMENT])
    checksum = identity_descriptor(path)["sha256"]
    identity = x25519.Identity.from_str(path.read_text("ascii"))
    params = {COMMITMENT: commitment}
    if target == "4090":
        params["SPT_RELAY_RECIPIENT"] = str(identity.to_public())
    elif target == "blackwell":
        first = json.loads((path.parent / "paired-4090/provision.json").read_bytes())
        if (
            first["relay_experiment"] != experiment
            or first["relay_commitment"] != commitment
            or first["relay_identity_sha256"] != checksum
            or first["relay_state"] != "written"
            or first["cleanup_confirmed"] is not True
            or first["measurement_verified"] is not True
            or type(first["compute_cost_upper_estimate_usd"]) not in (int, float)
            or not 0 <= first["compute_cost_upper_estimate_usd"] <= 0.90
        ):
            raise ValueError("Unverified or unrelated previous relay")
        params["SPT_RELAY_IDENTITY_SHA256"] = checksum
        params["SPT_RELAY_CIPHERTEXT_SHA256"] = digest(first["relay_ciphertext_sha256"])
    else:
        raise ValueError("Invalid relay target")
    return params, {
        "relay_experiment": experiment,
        "relay_commitment": commitment,
        "relay_identity_sha256": checksum,
    }


def send_identity(url, token, path, expected):
    from transfer import _upload

    spec = identity_descriptor(path)
    if spec["sha256"] != expected:
        raise ValueError("Receiver key changed")
    _upload(url, token, path, spec)


def receipt(target, result, params, meta):
    report = result["report"]["relay"]
    checksum = digest(report["ciphertext_sha256"])
    state = "written" if target == "4090" else "consumed"
    if (
        report["state"] != state
        or report["commitment"] != params[COMMITMENT]
        or (target == "blackwell" and checksum != params["SPT_RELAY_CIPHERTEXT_SHA256"])
    ):
        raise ValueError("Unexpected Global Volume handoff receipt")
    meta.update(relay_ciphertext_sha256=checksum, relay_state=state)


def summarize():
    """Emit only fixed status fields and, if needed, a sealed-object cleanup locator."""
    directory = identity_path().parent
    commitment = digest(os.environ[COMMITMENT])
    experiment = os.environ["GITHUB_RUN_ID"] + "-1"
    if not re.fullmatch(r"[0-9]{1,20}-1", experiment):
        raise ValueError("Invalid experiment")
    first = None
    consumed = False
    for target in ("4090", "blackwell"):
        path = directory / ("paired-" + target) / "provision.json"
        if not path.exists():
            continue
        meta = json.loads(path.read_bytes())
        if meta["relay_experiment"] != experiment or meta["relay_commitment"] != commitment:
            raise ValueError("Unexpected receipt")
        cost = meta.get("compute_cost_upper_estimate_usd")
        estimate = (
            f"${cost:.5f}" if type(cost) in (int, float) and math.isfinite(cost) else "unknown"
        )
        print(
            f"{target} compute estimate {estimate}, deletion confirmed {meta.get('cleanup_confirmed') is True}"
        )
        if target == "4090":
            first = meta
        elif first and meta.get("relay_state") == "consumed":
            consumed = digest(meta["relay_ciphertext_sha256"]) == first["relay_ciphertext_sha256"]
    if first and not consumed:
        failure = stage(first.get("relay_failed_at"))
        if (
            failure not in {"publish", "unknown"}
            and not first.get("relay_state")
            and not first.get("relay_ciphertext_sha256")
        ):
            print("4090 stopped before the encrypted object publication stage.")
            return
        checksum = first.get("relay_ciphertext_sha256")
        print(
            f"::warning::Unconfirmed object cleanup for spt-precision-{experiment}-{commitment}.age"
        )
        if checksum:
            print("Ciphertext SHA-256", digest(checksum))
    if consumed:
        print("Sealed object removal confirmed on the receiver mount.")


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summarize()
    else:
        generate()
