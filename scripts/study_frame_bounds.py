"""Count archived failures outside the synthesis support of a local logit edit."""

import argparse
import json
from pathlib import Path

from localize_paired_errors import CASES, failures, stable_only, summarize_mask
from paired_replay import MODES, checked_manifest, compare, load, unpack, verify_reference
from verify_cuda_cli import CONFIG

FIRST, LAST = 198, 202  # zero-based, inclusive
HOP = CONFIG.hop_length
CORE = ((FIRST - 1) * HOP, (LAST + 1) * HOP - CONFIG.n_fft)
SUPPORT = (FIRST * HOP - CONFIG.n_fft + 1, LAST * HOP)


def counts(mask):
    """Stereo scalar samples. The first Hann coefficient is zero."""
    lo, hi = SUPPORT
    a, b = CORE
    inside = int(mask[:, lo:hi].sum())
    total = int(mask.sum())
    return {
        "failed": total,
        "core": int(mask[:, a:b].sum()),
        "reachable": inside,
        "outside": total - inside,
    }


def ceiling(rows):
    return {
        "failed": sum(row["failed"] for row in rows),
        "outside": sum(row["outside"] for row in rows),
        "passed": sum(row["failed"] == 0 for row in rows),
        "pass_ceiling": sum(row["outside"] == 0 for row in rows),
    }


def measure(frozen, ada, blackwell):
    results = {}
    for device, streams in (("4090", ada), ("blackwell", blackwell)):
        results[device] = {}
        for mode in MODES:
            cases = {
                name: {
                    s: counts(failures(ref, streams[name][mode][s])) for s, ref in tracks.items()
                }
                for name, tracks in frozen.items()
            }
            summary = ceiling([r for stems in cases.values() for r in stems.values()])
            results[device][mode] = {"summary": summary, "cases": cases}
    stable = {}
    for case in CASES:
        masks = [
            stable_only(s, frozen[case], ada[case], blackwell[case]) for s in ("drums", "bass")
        ]
        stable[case] = {
            key: summarize_mask(*(mask[:, start:stop] for mask in masks))
            for key, (start, stop) in (("core", CORE), ("reachable", SUPPORT))
        }
    return {"vs_frozen": results, "stable_4090_only": stable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "ada", "blackwell"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec, hashes = checked_manifest()
    verify_reference(args.reference)
    frozen = unpack(args.reference.read_bytes(), spec)
    a, b = (load(folder, spec, frozen, hashes) for folder in (args.ada, args.blackwell))
    comparison = compare(frozen, a, b)
    if a[1]["experiment"] != b[1]["experiment"]:
        raise ValueError("Mismatched runs")
    result = {
        "study": "frame-support-ceiling-v1",
        "release_eligible": False,
        "commit": comparison["commit"],
        "frozen_sha256": spec["sha256"],
        "frames_inclusive": [FIRST, LAST],
        "support_half_open": SUPPORT,
        "core_half_open": CORE,
        **measure(frozen, a[2], b[2]),
    }
    with args.output.open("x") as target:
        target.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
