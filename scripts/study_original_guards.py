"""Exploratory whole-file CPU controls against the pinned five-stem reference."""

import sys

import numpy as np
import torch
from study_frame_grid import (
    ARMS,
    CORE,
    STEMS,
    audio,
    fingerprints,
    pcm_hash,
    prepare,
    ratios,
    split_precision,
    stats,
)
from study_frame_logits import GUARDS, checked
from verify_frame_candidates import CANDIDATES, verify_policy
from verify_original_candidates import launch, setup

D6_ONLY = {"drums_D6": ARMS["drums"], "bass_D6": ARMS["bass"], "pair_D6": ARMS["both"]}
POLICIES = ("native", "all_tail", *CANDIDATES, *D6_ONLY)
WINDOWS = {"core": CORE, **GUARDS}
LEFT_SAMPLES = (533639, 769895)


def measure(baseline, prediction, reference):
    """All errors are normalized by the frozen reference, with no alignment."""
    length = reference.shape[-1]
    ref = checked(reference, length)
    before = ratios(checked(baseline, length), ref)
    after = ratios(checked(prediction, length), ref)
    result = {"full": stats(before, after)}
    for name, (start, stop) in WINDOWS.items():
        if stop <= length:
            result[name] = stats(before[:, start:stop], after[:, start:stop])
    if length > max(LEFT_SAMPLES):
        result["ratios_l"] = {str(i): float(abs(after[0, i])) for i in LEFT_SAMPLES}
    return result


def score_case(model, wave, reference):
    baseline = audio.separate(model, wave, wide_fft=True)
    policies = {}
    for key in POLICIES:
        if key == "native":
            pred = baseline
        elif key == "all_tail":
            pred = audio.separate(model, wave, five_stem_cpu_precision=True)
        elif key in CANDIDATES:
            pred = verify_policy(model, wave, CANDIDATES[key])
        else:
            pred = split_precision(model, wave, D6_ONLY[key], ())
        policies[key] = {
            "hashes": fingerprints(pred),
            "frozen": {s: measure(baseline[s], pred[s], reference[s]) for s in STEMS},
        }
        del pred
    return policies


@torch.inference_mode()
def replay(args):
    spec, _, model, frozen = setup(args)
    cases = prepare(args.audio, spec, frozen)
    result = {"versions": {"torch": str(torch.__version__), "numpy": np.__version__}, "cases": {}}
    for name, wave in cases.items():
        case = spec["cases"][name]
        x = pcm_hash(checked(wave, case["samples"]))
        ref = fingerprints(frozen[name])
        if x != case["input_pcm_sha256"] or ref != case["reference_sha256"]:
            raise ValueError("Unexpected input or reference PCM")
        policies = score_case(model, wave, frozen[name])
        result["cases"][name] = {
            "input": x,
            "samples": wave.shape[-1],
            "frozen": ref,
            "policies": policies,
        }
        counts = {
            k: sum(t["full"]["failed"] for t in v["frozen"].values()) for k, v in policies.items()
        }
        print(args.profile, name, counts, file=sys.stderr, flush=True)
    return result


if __name__ == "__main__":
    launch(
        replay,
        __file__,
        __doc__,
        study="verified-calibration-cpu-guards-v1",
        exploratory=True,
        windows_half_open=WINDOWS,
        left_samples_zero_based=LEFT_SAMPLES,
    )
