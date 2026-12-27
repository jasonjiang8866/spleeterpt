"""Re-execute both exploratory CPU candidates without the grid's forward hooks."""

import argparse
import gzip
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from study_frame_grid import (
    CONFIG,
    PROFILES,
    STEMS,
    audio,
    check_sources,
    checked_manifest,
    fingerprints,
    load_model,
    pcm_hash,
    prepare,
    ratios,
    unpack,
)

# Independent per-module assignments. No frame, channel or input-dependent routing.
CANDIDATES = {
    "D6_p_vocals": ("vocals", "piano", "drums", "bass"),
    "D6_p_all": tuple(STEMS),
}


def verify_policy(model, wave, d6_stems):
    with ExitStack() as stack:
        layers = [model.unets[s].decoder[5] for s in d6_stems] + [model.unets["piano"].output]
        for layer in layers:
            stack.enter_context(patch.object(layer, "forward", partial(layer.forward, wide=True)))
        return audio.separate(model, wave, wide_fft=True)


@torch.inference_mode()
def verify(args, profile):
    from verify_audio_parity import audio_cases

    torch.set_num_threads(2)
    spec, h = checked_manifest()
    _, weights = check_sources(args.weights, args.upstream_root, spec, h)
    frozen = unpack(args.frozen.read_bytes(), spec)
    grid = json.loads(gzip.decompress(args.grid.read_bytes()))
    if (
        grid["input_kind"] != "frozen_stem_sum_proxy"
        or grid["verified_mp3_sha256"] is not None
        or grid["frozen_sha256"] != spec["sha256"]
        or grid["converted_sha256"] != spec["source"]["converted_sha256"]
    ):
        raise ValueError("Expected the archived proxy grid")
    model = load_model(weights, "cpu")
    if model.config != CONFIG:
        raise ValueError("Unexpected model configuration")
    samples = prepare(None, spec, frozen)
    generated = audio_cases(torch.zeros(2, 1), CONFIG, True)
    for name in ("silence", "boundary_impulses"):
        samples[name] = generated[name]
    result = {}
    for name, wave in samples.items():
        case = grid["profiles"][profile].get(name)
        x = pcm_hash(wave.numpy())
        if x != (case["input"] if case else spec["cases"][name]["input_pcm_sha256"]):
            raise ValueError("Unexpected input PCM")
        record = result[name] = {
            "input": x,
            "kind": "proxy" if case else "frozen_edge",
            "policies": {},
        }
        for key, d6_stems in CANDIDATES.items():
            prediction = verify_policy(model, wave, d6_stems)
            hashes = fingerprints(prediction)
            row = record["policies"][key] = {"hashes": hashes}
            if case:
                if hashes != case["global"][key]["hashes"]:
                    raise ValueError("Independent five-stem replay mismatch")
                row["matches_grid"] = True
            else:
                scores = row["vs_frozen"] = {}
                for stem in STEMS:
                    ref = frozen[name][stem]
                    y = prediction[stem].numpy()
                    if y.shape != ref.shape or not np.isfinite(y).all():
                        raise ValueError("Invalid edge prediction")
                    ratio = np.abs(ratios(y, ref))
                    scores[stem] = {"failed": int((ratio > 1).sum()), "peak": float(ratio.max())}
            del prediction
        print(profile, name, "verified", file=sys.stderr, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "upstream_root", "frozen", "grid"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.profile:
        print(json.dumps(verify(args, args.profile), allow_nan=False))
        return
    if args.output.exists():
        raise FileExistsError("Use a new output path")
    result = {
        "study": "cpu-candidate-replay-v1",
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
        }
        env.pop("DNNL_MAX_CPU_ISA", None)
        env.pop("ONEDNN_MAX_CPU_ISA", None)
        if profile == "avx2":
            env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
        raw = subprocess.check_output(
            [sys.executable, __file__, *sys.argv[1:], "--profile", profile], env=env
        )
        result["profiles"][profile] = json.loads(raw)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
