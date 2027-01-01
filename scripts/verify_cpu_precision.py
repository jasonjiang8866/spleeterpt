"""Verify the CPU rehearsal on the same host with independent layer assignments."""

import argparse
import json
import os
import tempfile
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from parity_metrics import ATOL, RTOL
from study_cuda_precision import (
    CONFIG,
    CORE,
    GUARDS,
    POLICIES,
    SAMPLES,
    STEMS,
    SUPPORT,
    audio,
    check_sources,
    checked,
    checked_manifest,
    load_model,
    pcm_hash,
    predict,
    prepare,
    ratios,
    unpack,
)
from verify_cuda_cli import read_outputs

from spleeterpt.streaming import separate_file

# Independent of the study's dispatch tables and inference wrapper.
ROUTES = {
    "bounded": ("tail", "native"),
    "bounded_frames": ("frames", "native"),
    "padded": ("tail", "pad-long-tail"),
    "padded_frames": ("frames", "pad-long-tail"),
}


@contextmanager
def assigned(model, policy):
    """Widen the selected layers directly, without relying on the probe's hooks."""
    with ExitStack() as stack:
        if policy == "all_tail":
            layers = [model]
        elif policy == "d6_piano_drums":
            layers = [model.unets[s].decoder[5] for s in STEMS]
            layers += [model.unets[s].output for s in ("drums", "piano")]
        elif policy == "fft64":
            layers = []
        else:
            raise ValueError("Unknown policy")
        for layer in layers:
            stack.enter_context(patch.object(layer, "forward", partial(layer.forward, wide=True)))
        yield


def full(model, wave, policy):
    if policy == "all_tail":
        return audio.separate(model, wave, five_stem_cpu_precision=True)
    with assigned(model, policy):
        return audio.separate(model, wave, wide_fft=True)


def file_replay(model, wave, policy, mode):
    overlap_add, synthesis = ROUTES[mode]
    with tempfile.TemporaryDirectory() as folder, assigned(model, policy):
        root = Path(folder)
        mix = root / "mix.wav"
        sf.write(mix, wave.numpy().T, CONFIG.sample_rate, subtype="FLOAT")
        if pcm_hash(audio.read_audio(mix, CONFIG.sample_rate).numpy()) != pcm_hash(wave.numpy()):
            raise ValueError("Replay input changed")
        separate_file(
            model,
            mix,
            root / mode,
            wide_fft=True,
            overlap_add=overlap_add,
            synthesis_fft_batch_policy=synthesis,
        )
        return read_outputs(root, mode, wave.shape[-1])


def frozen_score(base, output, reference):
    """Rescore each region directly against the pinned reference and its route's FFT64."""
    ref = reference.astype(np.float64)
    limit = ATOL + RTOL * np.abs(ref)
    previous = np.abs((base - ref) / limit) > 1
    error = np.abs((output - ref) / limit)

    def region(selection):
        was = previous[:, selection]
        values = error[:, selection]
        bad = values > 1
        return {
            "failed": int(np.count_nonzero(bad)),
            "failed_l": int(np.count_nonzero(bad[0])),
            "fixed": int(np.count_nonzero(was & ~bad)),
            "new": int(np.count_nonzero(~was & bad)),
            "peak": float(values.max()),
            "rms": float(np.sqrt(np.mean(values**2))),
        }

    length = ref.shape[-1]
    result = region(slice(None))
    result["windows"] = {
        key: region(slice(a, b))
        for key, (a, b) in {"core": CORE, "support": SUPPORT, **GUARDS}.items()
        if b <= length
    }
    result["left_ratios"] = {str(i): float(error[0, i]) for i in SAMPLES.get(length, ())}
    if result["failed"]:
        result["worst"] = list(divmod(int(error.argmax()), length))
    return result


def bit_changes(first, other):
    """Check signed zeros and the cropped overlap intervals independently."""
    changed = first.view(np.int32) != other.view(np.int32)
    stride = CONFIG.segment_frames * CONFIG.hop_length
    width = CONFIG.n_fft - CONFIG.hop_length
    starts = range(stride - CONFIG.n_fft, changed.shape[1], stride)
    joins = sum(int(np.count_nonzero(changed[:, i : i + width])) for i in starts)
    return {"at_joins": joins, "elsewhere": int(np.count_nonzero(changed)) - joins}


def _same(actual, expected):
    # A legitimate zero count must not compare equal to a JSON false.
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False
    )


def verify_case(model, wave, frozen, case):
    """Verify 75 hashes and frozen scores plus 60 bounded counters. Return counts only."""
    length = wave.shape[-1]
    modes = ("full", *ROUTES)
    raw = case["policies"]
    if (
        case["samples"] != length
        or set(raw) != set(POLICIES)
        or any(set(paths) != set(modes) for paths in raw.values())
    ):
        raise ValueError("Unexpected v3 case coverage")
    detail = {policy: {} for policy in POLICIES}
    originals = {}
    for mode in modes:
        for policy in POLICIES:
            out = (
                full(model, wave, policy)
                if mode == "full"
                else file_replay(model, wave, policy, mode)
            )
            stored = raw[policy][mode]
            if set(stored) != set(STEMS) or set(out) != set(STEMS):
                raise ValueError("Expected exactly five stems")
            if policy == "fft64":
                baseline = out
            if mode == "full":
                originals[policy] = out
            row = detail[policy][mode] = {"verified": 0, "passed_frozen": 0, "failed": 0}
            if mode != "full":
                row.update(exact=0, at_joins=0, elsewhere=0)
            for stem in STEMS:
                record = stored[stem]
                value = checked(out[stem], length)
                if record["hash"] != pcm_hash(value):
                    raise ValueError(f"PCM mismatch in {policy}/{mode}/{stem}")
                score = frozen_score(
                    checked(baseline[stem], length), value, checked(frozen[stem], length)
                )
                if not _same(record["frozen"], score):
                    raise ValueError(f"Frozen score mismatch in {policy}/{mode}/{stem}")
                if mode == "full":
                    if "vs_full" in record:
                        raise ValueError("Full result cannot have overlap counters")
                else:
                    diff = bit_changes(originals[policy][stem].numpy(), value)
                    if not _same(record["vs_full"], diff):
                        raise ValueError(f"Overlap mismatch in {policy}/{mode}/{stem}")
                    row["exact"] += int(not any(diff.values()))
                    for key, count in diff.items():
                        row[key] += count
                row["verified"] += 1
                row["passed_frozen"] += int(not score["failed"])
                row["failed"] += score["failed"]
    return detail


def v3_report(result, spec):
    if result.get("study") in {"five-stem-cuda-precision-v1", "five-stem-cuda-precision-v2"}:
        if "synthesis_fft_batch_policy" in result or any(
            "padded" in paths or "padded_frames" in paths
            for case in result["cases"].values()
            for paths in case["policies"].values()
        ):
            raise ValueError("Cannot downgrade v3 results")
        return False
    expected = {
        "study": "five-stem-cuda-precision-v3",
        "overlap_add": {mode: path[0] for mode, path in ROUTES.items()},
        "synthesis_fft_batch_policy": {mode: path[1] for mode, path in ROUTES.items()},
        "verified_mp3_sha256": spec["source"]["audio_sha256"],
        "upstream_commit": spec["source"]["upstream_commit"],
        "converted_sha256": spec["source"]["converted_sha256"],
        "atol": ATOL,
        "rtol": RTOL,
        "release_eligible": False,
        "holdout_opened": False,
    }
    if any(not _same(result.get(k), value) for k, value in expected.items()):
        raise ValueError("Unexpected v3 CPU calibration settings")
    return True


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
    v3 = v3_report(result, spec)
    frozen = unpack(args.frozen.read_bytes(), spec)
    cases = audio_cases(prepare(args.audio, spec, frozen)["music_original"], CONFIG, True)
    if set(cases) != set(spec["cases"]) or set(cases) != set(result["cases"]):
        raise ValueError("Expected all five cases")
    model = load_model(converted, "cpu")
    if not v3:
        probes = {p: FiveStemPrecision(model, p) for p in POLICIES}
    detail = {}
    for name, wave in cases.items():
        case = result["cases"][name]
        if (
            pcm_hash(wave.numpy()) != case["input"]
            or case["input"] != spec["cases"][name]["input_pcm_sha256"]
        ):
            raise ValueError("Unexpected input")
        if v3:
            detail[name] = verify_case(model, wave, frozen[name], case)
            print(name, "verified", flush=True)
            continue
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
