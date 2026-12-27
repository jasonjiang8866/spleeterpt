"""Verify the CPU rehearsal on the same host with independent layer assignments."""

import argparse
import json
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from study_cuda_precision import (
    CONFIG,
    POLICIES,
    STEMS,
    audio,
    check_sources,
    checked_manifest,
    load_model,
    pcm_hash,
    predict,
    prepare,
    ratios,
    unpack,
)


def full(model, wave, policy):
    if policy == "fft64":
        return audio.separate(model, wave, wide_fft=True)
    if policy == "all_tail":
        return audio.separate(model, wave, five_stem_cpu_precision=True)
    if policy != "d6_piano_drums":
        raise ValueError("Unknown policy")
    with ExitStack() as stack:
        layers = [model.unets[s].decoder[5] for s in STEMS]
        for layer in layers + [model.unets[s].output for s in ("drums", "piano")]:
            stack.enter_context(patch.object(layer, "forward", partial(layer.forward, wide=True)))
        return audio.separate(model, wave, wide_fft=True)


@torch.inference_mode()
def verify(args):
    from five_stem_precision import FiveStemPrecision
    from verify_audio_parity import audio_cases

    torch.set_num_threads(2)
    spec, hashes = checked_manifest()
    _, converted = check_sources(args.weights, args.upstream_root, spec, hashes)
    result = json.loads(args.report.read_bytes())
    if result["device"] != "cpu" or result["frozen_sha256"] != spec["sha256"]:
        raise ValueError("Expected CPU rehearsal")
    frozen = unpack(args.frozen.read_bytes(), spec)
    cases = audio_cases(prepare(args.audio, spec, frozen)["music_original"], CONFIG, True)
    if set(cases) != set(spec["cases"]) or set(cases) != set(result["cases"]):
        raise ValueError("Expected all five cases")
    model = load_model(converted, "cpu")
    probes = {p: FiveStemPrecision(model, p) for p in POLICIES}
    detail = {}
    for name, wave in cases.items():
        case = result["cases"][name]
        if (
            pcm_hash(wave.numpy()) != case["input"]
            or case["input"] != spec["cases"][name]["input_pcm_sha256"]
        ):
            raise ValueError("Unexpected input")
        row = detail[name] = {}
        for policy in POLICIES:
            first = full(model, wave, policy)
            second = predict(probes[policy], wave, "bounded")
            row[policy] = {}
            for stem in STEMS:
                a, b = first[stem].numpy(), second[stem].numpy()
                for mode, value in (("full", a), ("bounded", b)):
                    expected = case["policies"][policy][mode][stem]["hash"]
                    if pcm_hash(value) != expected:
                        raise ValueError(f"Mismatch in {name}/{policy}/{mode}/{stem}")
                diff = np.abs(b.astype(np.float64) - a)
                row[policy][stem] = {
                    "bitwise_equal": pcm_hash(a) == pcm_hash(b),
                    "different_values": int(np.count_nonzero(diff)),
                    "max_absolute": float(diff.max()),
                    "peak_ratio": float(np.abs(ratios(b, a)).max()),
                }
        print(name, "verified", flush=True)
    return detail


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "upstream_root", "frozen", "audio", "report", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = verify(args)
    with args.output.open("x") as destination:
        json.dump(data, destination, indent=2, allow_nan=False)
        destination.write("\n")
