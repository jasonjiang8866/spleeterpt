"""Localize five-stem FFT64 drum and bass errors using an already decrypted pair."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from paired_replay import MODES, checked_manifest, compare, load, unpack, verify_reference
from parity_metrics import ATOL, RTOL
from verify_cuda_cli import CONFIG

CASES = ("music_original", "music_multiwindow")
STEMS = ("drums", "bass")
HOP = CONFIG.hop_length


def suffix_support(samples):
    """First possible effect of extending the original mix, in exact arithmetic.

    Follow the first changed time index in the first model window. All intervals
    use zero-based indexing. See UNet.forward and the inference STFT in audio.py.
    """
    first = samples // HOP + 1  # analysis frame f ends at f * HOP (exclusive)
    if first >= CONFIG.segment_frames:
        raise ValueError("Expected the original mix to end within the first window")
    i = first
    skips = []
    for _ in CONFIG.filters:
        # SAME stride two and kernel five read [2j - 1, 2j + 3] inclusive.
        i = max(0, (i - 2) // 2)
        skips.append(i)
    for skip in reversed(skips[:-1]):
        i = min(skip, max(0, 2 * i - 1))  # transposed convolution crops one on the left
    i = max(0, 2 * i - 1)  # final decoder has no skip
    frame = max(0, i - 3)  # output kernel four with dilation two
    # Hann offset zero is zero. The inference crop removes n_fft left samples.
    return {
        "analysis_frame": first,
        "synthesis_frame": frame,
        "sample": max(0, frame * HOP - CONFIG.n_fft + 1),
    }


def failures(reference, output):
    if (
        reference.ndim != 2
        or reference.shape[0] != 2
        or reference.shape != output.shape
        or not np.isfinite(output).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Expected finite, aligned waveforms")
    ref = reference.astype(np.float64)
    return np.abs(output - ref) > ATOL + RTOL * np.abs(ref)


def stable_only(stem, frozen, ada, blackwell):
    """Intersect the six comparisons for one stem before combining stems."""
    mask = np.ones(frozen[stem].shape, dtype=bool)
    for baseline in (frozen, ada["local"], blackwell["local"]):
        for mode in MODES:
            mask &= failures(baseline[stem], ada[mode][stem])
            mask &= ~failures(baseline[stem], blackwell[mode][stem])
    return mask


def summarize_mask(drums, bass):
    return {
        "drums_lr": drums.sum(axis=1).tolist(),
        "bass_lr": bass.sum(axis=1).tolist(),
        "both": int((drums & bass).sum()),
        "either_lr": (drums | bass).sum(axis=1).tolist(),
    }


def frozen_stats(frozen, prediction, drum_mask, bass_mask):
    # Count a channel and sample once even if both stems fail.
    either = drum_mask | bass_mask
    d, b = (prediction[s].astype(np.float64) - frozen[s] for s in STEMS)
    product = d * b
    same = either & (product > 0)
    positions = np.nonzero(same)[1]
    piano = prediction["piano"][same].astype(np.float64) - frozen["piano"][same]
    stride = HOP * CONFIG.segment_frames
    overlap = CONFIG.n_fft - HOP
    starts = range(stride - CONFIG.n_fft, either.shape[1], stride)
    return {
        **summarize_mask(drum_mask, bass_mask),
        "in_overlap": sum(int(either[:, i : i + overlap].sum()) for i in starts),
        "opposite": int((either & (product < 0)).sum()),
        "same": int(same.sum()),
        "same_with_piano_opposite": int((d[same] * piano < 0).sum()),
        "same_span": [int(positions.min()), int(positions.max()) + 1] if positions.size else [],
        "both_pass": int((~either).sum()),
        "both_pass_opposite": int((~either & (product < 0)).sum()),
        "both_pass_zero_product": int((~either & (product == 0)).sum()),
    }


def peak_start(mask, hop=HOP):
    """Highest count in a complete two-hop interval on the hop grid, earliest tie."""
    n = mask.shape[1] // hop
    if n < 2:
        raise ValueError("Need two complete hops")
    counts = mask[:, : n * hop].reshape(2, n, hop).sum(axis=(0, 2))
    return int(np.argmax(counts[1:] + counts[:-1])) * hop if counts.any() else None


def region(masks, start):
    stop = start + 2 * HOP
    if start < 0 or stop > masks["drums"].shape[1]:
        raise ValueError("Region outside the recording")
    return summarize_mask(*(masks[s][:, start:stop] for s in STEMS))


def localize(frozen, ada, blackwell):
    original, repeated = CASES
    length = frozen[original]["drums"].shape[1]
    boundary = suffix_support(length)
    stats, masks = {}, {}
    for case in CASES:
        refs, a, b = frozen[case], ada[case], blackwell[case]
        masks[case] = {s: stable_only(s, refs, a, b) for s in STEMS}
        d, bass = (masks[case][s] for s in STEMS)
        rows = {mode: [failures(refs[s], a[mode][s]) for s in STEMS] for mode in MODES}
        stats[case] = {
            "frozen_4090": {mode: frozen_stats(refs, a[mode], *rows[mode]) for mode in MODES},
            "frozen_mode_disagreements": sum(
                int((x ^ y).sum()) for x, y in zip(rows["full"], rows["bounded"], strict=True)
            ),
            "stable_4090_only": summarize_mask(d, bass),
            "peak_start": peak_start(d | bass),
        }

    # Match the same source samples across the two fixtures and the second copy.
    regions = []
    for case in CASES:
        start = stats[case]["peak_start"]
        if start is None:
            continue
        stop = start + 2 * HOP
        if stop > length:
            continue  # repeated-only peak outside the shared input prefix
        sl = np.s_[:, start:stop]
        regions.append(
            {
                "selected_on": case,
                "range": [start, stop],
                "synthesis_frames_inclusive": [
                    start // HOP + 1,
                    stop // HOP - 1 + CONFIG.n_fft // HOP,
                ],
                "original": region(masks[original], start),
                "repeated": region(masks[repeated], start),
                "second_copy": region(masks[repeated], start + length),
                "identical_stem_masks": all(
                    np.array_equal(masks[original][s][sl], masks[repeated][s][sl]) for s in STEMS
                ),
            }
        )

    # Compare corresponding samples strictly before any new musical context can enter.
    prefix = np.s_[:, : boundary["sample"]]
    prefix_stats = {}
    for name, tracks in (("frozen", frozen), ("4090", ada), ("blackwell", blackwell)):
        for stream in ("reference",) if name == "frozen" else ("local", *MODES):
            x, y = (tracks[c] if name == "frozen" else tracks[c][stream] for c in CASES)
            differences = {}
            for stem in STEMS:
                left, right = x[stem][prefix], y[stem][prefix]
                delta = left.astype(np.float64) - right
                differences[stem] = {
                    "unequal": int(np.count_nonzero(delta)),
                    "max_abs": float(np.abs(delta).max()),
                    "changed_frozen_verdicts": int(
                        (
                            failures(frozen[original][stem][prefix], left)
                            ^ failures(frozen[repeated][stem][prefix], right)
                        ).sum()
                    ),
                }
            prefix_stats[f"{name}_{stream}"] = differences

    return {
        "sample_rate": CONFIG.sample_rate,
        "hop": HOP,
        "repeat_offset": length,
        "first_possible_suffix_effect": boundary,
        "prefix": prefix_stats,
        "cases": stats,
        "regions": regions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("ada", type=Path)
    parser.add_argument("blackwell", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    spec, checkpoint = checked_manifest()
    verify_reference(args.reference)
    frozen = unpack(args.reference.read_bytes(), spec)
    a, b = (load(folder, spec, frozen, checkpoint) for folder in (args.ada, args.blackwell))
    comparison = compare(frozen, a, b)
    experiment = a[1]["experiment"]
    if (
        experiment != b[1]["experiment"]
        or not re.fullmatch(r"[0-9]+-[0-9]+", experiment)
        or not re.fullmatch(r"[0-9a-f]{40}", comparison["commit"])
    ):
        raise ValueError("Require one paired run with a valid source commit")
    report = {
        "study": "fft64-drum-bass-locations-v1",
        "experiment": experiment,
        "source_commit": comparison["commit"],
        "frozen_sha256": spec["sha256"],
        "release_eligible": False,
        "holdout_opened": False,
        **localize(frozen, a[2], b[2]),
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
