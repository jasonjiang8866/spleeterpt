"""Replay preselected precision policies on all five pinned CPU calibration cases."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from study_frame_grid import (
    ATOL,
    CASES,
    CONFIG,
    PROFILES,
    RTOL,
    STEMS,
    audio,
    check_sources,
    checked_manifest,
    fingerprints,
    load_model,
    pcm_hash,
    prepare,
    ratios,
    stats,
    unpack,
)
from study_frame_logits import checked
from verify_frame_candidates import CANDIDATES, verify_policy

POLICIES = ("native", "all_tail", *CANDIDATES)


def measure(baseline, result, reference):
    length = reference.shape[-1]
    ref = checked(reference, length)
    before = ratios(checked(baseline, length), ref)
    after = ratios(checked(result, length), ref)
    item = stats(before, after)
    if item["failed"]:
        ch, sample = np.unravel_index(np.abs(after).argmax(), after.shape)
        item["worst"] = [int(ch), int(sample)]
        if item["failed"] <= 24:
            item["violations"] = np.argwhere(np.abs(after) > 1).tolist()
    return item


def score_case(model, wave, local, frozen):
    baseline = audio.separate(model, wave, wide_fft=True)
    results = {}
    for key in POLICIES:
        if key == "native":
            pred = baseline
        elif key == "all_tail":
            pred = audio.separate(model, wave, five_stem_cpu_precision=True)
        else:
            # Independent forward assignments rather than grid pre-hooks.
            pred = verify_policy(model, wave, CANDIDATES[key])
        row = results[key] = {"hashes": fingerprints(pred)}
        for mode, reference in (("frozen", frozen), ("local", local)):
            row[mode] = {s: measure(baseline[s], pred[s], reference[s]) for s in STEMS}
        del pred
    return results


def setup(args):
    torch.set_num_threads(2)
    expected = "AVX2" if args.profile == "avx2" else None
    if (
        os.getenv("TF_ENABLE_ONEDNN_OPTS") != "0"
        or os.getenv("DNNL_MAX_CPU_ISA") is not None
        or os.getenv("ONEDNN_MAX_CPU_ISA") != expected
    ):
        raise ValueError("Unexpected CPU settings")
    spec, hashes = checked_manifest()
    prefix, converted = check_sources(args.weights, args.upstream_root, spec, hashes)
    frozen = unpack(args.frozen.read_bytes(), spec)
    model = load_model(converted, "cpu")
    if model.config != CONFIG:
        raise ValueError("Unexpected model configuration")
    return spec, prefix, model, frozen


@torch.inference_mode()
def replay(args, score=score_case):
    from verify_audio_parity import OfficialGraph, audio_cases, tf

    spec, prefix, model, frozen = setup(args)
    cases = audio_cases(prepare(args.audio, spec, frozen)["music_original"], CONFIG, True)
    if set(cases) != set(spec["cases"]) or set(frozen) != set(cases):
        raise ValueError("Missing calibration case")
    result = {
        "versions": {
            "torch": str(torch.__version__),
            "tf": tf.__version__,
            "numpy": np.__version__,
        },
        "cases": {},
    }
    with closing(OfficialGraph(prefix, STEMS, args.upstream_root)) as oracle:
        for name, wave in cases.items():
            case = spec["cases"][name]
            x = pcm_hash(checked(wave, case["samples"]))
            if (
                x != case["input_pcm_sha256"]
                or fingerprints(frozen[name]) != case["reference_sha256"]
            ):
                raise ValueError("Unexpected input or reference PCM")
            local = oracle.separate(wave)
            row = result["cases"][name] = {
                "input": x,
                "samples": wave.shape[-1],
                "local": fingerprints(local),
                "frozen": fingerprints(frozen[name]),
                "policies": score(model, wave, local, frozen[name]),
            }
            counts = {
                k: sum(t["failed"] for t in v["frozen"].values())
                for k, v in row["policies"].items()
            }
            print(args.profile, name, counts, file=sys.stderr, flush=True)
            del local
    return result


def cross_check(grid, replay, spec):
    """Reject unpinned inputs or any discrepancy between the two calibration paths."""
    identity = {
        "verified_mp3_sha256": spec["source"]["audio_sha256"],
        "converted_sha256": spec["source"]["converted_sha256"],
        "upstream_commit": spec["source"]["upstream_commit"],
        "frozen_sha256": spec["sha256"],
        "release_eligible": False,
        "holdout_opened": False,
        "atol": ATOL,
        "rtol": RTOL,
    }
    if grid["input_kind"] != "verified_calibration":
        raise ValueError("Only original calibration inputs can be cross-checked")
    for data in (grid, replay):
        if any(data[k] != v for k, v in identity.items()) or set(data["profiles"]) != set(PROFILES):
            raise ValueError("Invalid calibration identity")
    matched = 0
    for profile, run in replay["profiles"].items():
        cells = grid["profiles"][profile]
        if set(run["cases"]) != set(spec["cases"]) or set(cells) != set(CASES):
            raise ValueError("Unexpected input set")
        for name, case in run["cases"].items():
            known = spec["cases"][name]
            if (
                case["input"] != known["input_pcm_sha256"]
                or case["samples"] != known["samples"]
                or case["frozen"] != known["reference_sha256"]
                or set(case["policies"]) != set(POLICIES)
            ):
                raise ValueError("Unpinned replay case")
            if name not in cells:
                continue
            cell = cells[name]
            if (
                cell["input"] != case["input"]
                or cell["samples"] != case["samples"]
                or cell["tf"]["frozen"] != case["frozen"]
                or cell["versions"] != run["versions"]
                or set(cell["tf"]) != {"frozen", *PROFILES}
                or any(
                    cell["tf"][p] != replay["profiles"][p]["cases"][name]["local"] for p in PROFILES
                )
            ):
                raise ValueError("Grid reference or fixture mismatch")
            for key, row in case["policies"].items():
                control = None if key == "native" else cell["global"][key]
                hashes = control["hashes"] if control is not None else cell["native"]
                if row["hashes"] != hashes or set(hashes) != set(STEMS):
                    raise ValueError("Prediction mismatch")
                matched += len(hashes)
                for reference, label in (("frozen", "frozen"), (profile, "local")):
                    for s in STEMS:
                        expected = (
                            control["scores"][reference][s]["full"]
                            if control is not None
                            else cell["baseline_full"][reference][s]
                        )
                        if any(row[label][s][k] != v for k, v in expected.items()):
                            raise ValueError("Independent full-waveform score mismatch")
    return matched


def launch(worker, script, description, **metadata):
    parser = argparse.ArgumentParser(description=description)
    for name in ("weights", "upstream_root", "frozen"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.profile:
        print(json.dumps(worker(args), allow_nan=False))
        return
    if args.output.exists():
        raise FileExistsError("Use a fresh output path")
    spec, _ = checked_manifest()
    result = {
        **metadata,
        "verified_mp3_sha256": spec["source"]["audio_sha256"],
        "converted_sha256": spec["source"]["converted_sha256"],
        "upstream_commit": spec["source"]["upstream_commit"],
        "frozen_sha256": spec["sha256"],
        "atol": ATOL,
        "rtol": RTOL,
        "release_eligible": False,
        "holdout_opened": False,
        "profiles": {},
    }
    for profile in PROFILES:
        env = {
            **os.environ,
            "TF_ENABLE_ONEDNN_OPTS": "0",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "TF_NUM_INTRAOP_THREADS": "2",
            "TF_NUM_INTEROP_THREADS": "2",
        }
        for var in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"):
            env.pop(var, None)
        if profile == "avx2":
            env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
        raw = subprocess.check_output(
            [sys.executable, script, *sys.argv[1:], "--profile", profile], env=env
        )
        result["profiles"][profile] = json.loads(raw)
    with args.output.open("x") as file:
        json.dump(result, file, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    launch(replay, __file__, __doc__, study="verified-calibration-cpu-replay-v1")
