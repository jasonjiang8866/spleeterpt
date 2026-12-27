"""Rescore the same CPU proxy predictions against both local TF references."""

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROFILES = {"avx2": "proxy.json.gz", "default": "default.json.gz"}
ARMS = ("native", "both", "trio", "all")
ARCHIVE = Path(__file__).resolve().parents[1] / "docs/results/frame-logits-20261227"


def record(args, profile, work):
    from contextlib import closing

    import numpy as np
    import torch
    from study_frame_logits import (
        CONFIG,
        PAIR,
        STEMS,
        audio,
        check_sources,
        checked_manifest,
        load_model,
        pcm_hash,
        prepare,
        unpack,
        wide_infer,
    )
    from verify_audio_parity import OfficialGraph

    r = json.loads(gzip.decompress((ARCHIVE / PROFILES[profile]).read_bytes()))
    torch.set_num_threads(2)
    spec, hashes = checked_manifest()
    prefix, converted = check_sources(args.weights, args.upstream_root, spec, hashes)
    frozen = unpack(args.frozen.read_bytes(), spec)
    model = load_model(converted, "cpu")
    if model.config != CONFIG:
        raise ValueError("Unexpected model config")
    cases = prepare(None, spec, frozen)
    with (
        torch.inference_mode(),
        closing(OfficialGraph(prefix, STEMS, args.upstream_root)) as oracle,
    ):
        for case, wave in cases.items():
            baseline = r["cases"][case]
            if pcm_hash(wave.numpy()) != baseline["input_sha256"]:
                raise ValueError("Input changed")
            for label in ("tf", *ARMS):
                if label == "tf":
                    x = oracle.separate(wave)
                elif label == "native":
                    x = audio.separate(model, wave, wide_fft=True)
                else:
                    x = wide_infer(
                        model, wave, {"both": PAIR, "trio": (*PAIR, "piano"), "all": STEMS}[label]
                    )
                if label in ("native", "tf"):
                    key = "native_sha256" if label == "native" else "local_tf_sha256"
                    if {s: pcm_hash(x[s]) for s in STEMS} != baseline[key]:
                        raise ValueError("Replay hash mismatch")
                np.save(
                    work / f"{profile}-{case}-{label}.npy",
                    np.stack([np.asarray(x[s]) for s in STEMS]),
                    allow_pickle=False,
                )
                del x
            print(profile, case, "verified", flush=True)


def compare(work):
    import numpy as np
    from study_frame_logits import CASES, CORE, STEMS, checked, ratios

    sources = {
        p: json.loads(gzip.decompress((ARCHIVE / f).read_bytes())) for p, f in PROFILES.items()
    }
    result = {"study": "proxy-cross-reference-v1", "release_eligible": False, "cases": {}}
    for case in CASES:

        def read(profile, label, case=case):
            return np.load(
                work / f"{profile}-{case}-{label}.npy", mmap_mode="r", allow_pickle=False
            )

        rows = result["cases"][case] = {}
        for profile in PROFILES:
            detail = rows[profile] = {}
            base = sources[profile]["cases"][case]
            for arm in ARMS:
                prediction = read(profile, arm)
                row = detail[arm] = {}
                for ref in PROFILES:
                    reference = read(ref, "tf")
                    row[ref] = {}
                    for i, s in enumerate(STEMS):
                        err = np.abs(
                            ratios(
                                checked(prediction[i], base["samples"]),
                                checked(reference[i], base["samples"]),
                            )
                        )
                        failed = err > 1
                        n = int(failed.sum())
                        expected = (
                            base["baseline"]["local"]["stems"][s]["full_failed"]
                            if arm == "native"
                            else base["wide_all_frames"][arm]["local"][s]["full"]["failed"]
                        )
                        if ref == profile and n != expected:
                            raise ValueError("Local score mismatch")
                        a, b = CORE
                        item = {
                            "failed": n,
                            "peak": float(err.max()),
                            "core_failed": int(failed[:, a:b].sum()),
                            "core_peak": float(err[:, a:b].max()),
                        }
                        if n == 1:
                            item["only_channel_sample"] = np.argwhere(failed)[0].tolist()
                        row[ref][s] = item
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "upstream_root", "frozen"):
        p.add_argument(name, type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", choices=PROFILES, help=argparse.SUPPRESS)
    p.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        record(args, args.worker, args.work)
        return
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for profile in PROFILES:
            env = {**os.environ, "TF_ENABLE_ONEDNN_OPTS": "0"}
            env.pop("DNNL_MAX_CPU_ISA", None)
            env.pop("ONEDNN_MAX_CPU_ISA", None)
            if profile == "avx2":
                env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--worker", profile, "--work", str(work)],
                env=env,
                check=True,
            )
        result = compare(work)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
