"""Hold the synthesis frames fixed and replay the two CPU overlap-add reductions.

Offline diagnostic on the verified multi-window case. Capturing full frame tensors
is intentional for this comparison. No waveforms or fingerprints are exported.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from study_cuda_precision import (
    CONFIG,
    POLICIES,
    STEMS,
    FiveStemPrecision,
    check_sources,
    checked_manifest,
    load_model,
    pcm_hash,
    predict,
    prepare,
    ratios,
    unpack,
)
from torch.nn import functional as F

CASE = "music_multiwindow"


def same_bits(x, y):
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError("Expected FP32 synthesis")
    return torch.equal(x.view(torch.int32), y.view(torch.int32))


def replay(frames, *, hop, block_size):
    """Compare adding a pre-summed tail with carrying unmodified preceding frames."""
    channels, width, count = frames.shape
    if not 0 < hop < width or width % hop or min(block_size, count) < 1:
        raise ValueError("Invalid overlap geometry")
    overlap = width - hop
    context = overlap // hop
    if block_size < context:
        raise ValueError("An overlap cannot span more than two blocks in this probe")

    def fold(x):
        length = x.shape[-1] * hop + overlap
        return F.fold(x, (1, length), (1, width), stride=(1, hop)).flatten(1)

    tails = frames.new_empty(channels, count * hop + overlap)
    history = torch.empty_like(tails)
    for start in range(0, count, block_size):
        end = min(start + block_size, count)
        a, b = start * hop, end * hop + overlap
        block = fold(frames[..., start:end])
        if start:
            block[..., :overlap] += tails[..., a : a + overlap]
        tails[..., a:b] = block

        # Recompute the overlap in a single fold with the same frame ordering
        # as the full-file reduction. The left context is cropped, not emitted.
        prev = max(0, start - context)
        history[..., a:b] = fold(frames[..., prev:end])[..., (start - prev) * hop :]
    return tails, history


def capture(probe, wave):
    observed = []
    native = F.fold

    def observe(x, *args, **kwargs):
        observed.append(x.clone())
        return native(x, *args, **kwargs)

    with patch.object(F, "fold", observe):
        full = predict(probe, wave, "full")
        if len(observed) != 1:
            raise ValueError("Expected one full-file fold")
        bounded = predict(probe, wave, "bounded")
    frames, *parts = observed
    size = CONFIG.segment_frames
    count = frames.shape[-1]
    if len(parts) != (count + size - 1) // size or any(
        not same_bits(frames[..., i * size : (i + 1) * size], part) for i, part in enumerate(parts)
    ):
        raise ValueError("Modes already differ before overlap-add")
    return frames, full, bounded


def boundaries(length):
    hop, width = CONFIG.hop_length, CONFIG.n_fft
    stride = CONFIG.segment_frames * hop
    return [
        (origin - width, min(origin - hop, length))
        for origin in range(stride, length + width, stride)
    ]


def measure(probe, wave, expected):
    frames, full, bounded = capture(probe, wave)
    length = wave.shape[-1]
    width = CONFIG.n_fft
    tails, history = replay(frames, hop=CONFIG.hop_length, block_size=CONFIG.segment_frames)

    def crop(samples):
        return (samples[..., width : width + length] * (2.0 / 3.0)).reshape(len(STEMS), 2, length)

    tail_pcm, history_pcm = crop(tails), crop(history)
    rows = {}
    for i, stem in enumerate(STEMS):
        a, b = full[stem], bounded[stem]
        for mode, value in (("full", a), ("bounded", b)):
            if pcm_hash(value.numpy()) != expected[mode][stem]["hash"]:
                raise ValueError(f"Unreproduced CPU prediction for {mode}/{stem}")
        if not same_bits(tail_pcm[i], b):
            raise ValueError("Summed-tail replay did not reproduce bounded output")
        changed = a != b
        inside = [int(changed[:, lo:hi].sum()) for lo, hi in boundaries(length)]
        ratio = np.abs(ratios(b.numpy(), a.numpy()))
        rows[stem] = {
            "changed_by_overlap": inside,
            "changed_elsewhere": int(changed.sum()) - sum(inside),
            "max_abs": float((b.double() - a.double()).abs().max()),
            "max_ratio": float(ratio.max()),
            "violations": int((ratio > 1).sum()),
            "history_matches_full": same_bits(history_pcm[i], a),
        }
    return {
        "frames": frames.shape[-1],
        "same_input_frames": True,
        "summed_tail_matches_bounded": True,
        "stems": rows,
    }


@torch.inference_mode()
def study(args):
    torch.set_num_threads(2)
    spec, hashes = checked_manifest()
    _, converted = check_sources(args.weights, args.upstream_root, spec, hashes)
    report = json.loads(args.report.read_bytes())
    if report["device"] != "cpu" or report["frozen_sha256"] != spec["sha256"]:
        raise ValueError("Expected frozen CPU calibration")
    frozen = unpack(args.frozen.read_bytes(), spec)
    wave = prepare(args.audio, spec, frozen)[CASE]
    case = report["cases"][CASE]
    if (
        pcm_hash(wave.numpy()) != case["input"]
        or case["input"] != spec["cases"][CASE]["input_pcm_sha256"]
    ):
        raise ValueError("Unexpected multi-window input")
    model = load_model(converted, "cpu")
    results = {}
    for policy in POLICIES:
        probe = FiveStemPrecision(model, policy)
        results[policy] = measure(probe, wave, case["policies"][policy])
        print(policy, "verified", flush=True)
    return {
        "case": CASE,
        "device": "cpu",
        "release_eligible": False,
        "samples_per_channel": wave.shape[-1],
        "overlap_half_open": boundaries(wave.shape[-1]),
        "history_frames": CONFIG.n_fft // CONFIG.hop_length - 1,
        "policies": results,
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "upstream_root", "frozen", "audio", "report", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = study(args)
    with args.output.open("x") as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
        destination.write("\n")
