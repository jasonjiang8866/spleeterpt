"""Recheck CPU overlap with the historical two-GPU predictions. No CUDA execution."""

import json
import sys
from contextlib import redirect_stdout

import torch
from localize_paired_errors import failures, stable_only
from paired_replay import MODES, checked_manifest, compare, load, verify_reference
from study_frame_grid import CORE, PAIR, audio, fingerprints, pcm_hash, prepare, ratios
from study_output_heads import SAMPLES
from verify_original_candidates import launch, setup


def overlap(cpu, gpu):
    return {
        "cpu": int(cpu.sum()),
        "stable_4090_only": int(gpu.sum()),
        "both": int((cpu & gpu).sum()),
        "cpu_only": int((cpu & ~gpu).sum()),
        "stable_only": int((~cpu & gpu).sum()),
    }


def sites(ref, stream, indices):
    return {
        mode: {
            name: dict(
                zip(
                    map(str, indices),
                    abs(
                        ratios(
                            stream[mode]["drums"][0, list(indices)],
                            waves["drums"][0, list(indices)],
                        )
                    ).tolist(),
                    strict=True,
                )
            )
            for name, waves in (("local", stream["local"]), ("frozen", ref))
        }
        for mode in MODES
    }


@torch.inference_mode()
def replay(args):
    spec, _, model, frozen = setup(args)
    parent = args.frozen.parent
    verify_reference(args.frozen)
    _, checkpoint = checked_manifest()
    with redirect_stdout(sys.stderr):
        a, b = [
            load(parent / f"paired-{dev}", spec, frozen, checkpoint)
            for dev in ("4090", "blackwell")
        ]
    comparison = compare(frozen, a, b)
    if (
        a[1]["experiment"] != b[1]["experiment"]
        or comparison != json.loads((parent / "comparison.json").read_bytes())
        or comparison["commit"] != "599c391fad000ead21d935b9f0cd505663ba248d"
    ):
        raise ValueError("Historical comparison mismatch")
    cases = prepare(args.audio, spec, frozen)
    result = {"archived_commit": comparison["commit"], "cases": {}}
    region = slice(*CORE)
    for name, wave in cases.items():
        baseline = audio.separate(model, wave, wide_fft=True)
        ref, left, right = frozen[name], a[2][name], b[2][name]
        cpu = {s: failures(ref[s], baseline[s].numpy())[:, region] for s in PAIR}
        gpu = {s: stable_only(s, ref, left, right)[:, region] for s in PAIR}
        for masks in (cpu, gpu):
            masks["either"] = masks["drums"] | masks["bass"]
        indices = SAMPLES[wave.shape[-1]]
        result["cases"][name] = {
            "input": pcm_hash(wave.numpy()),
            "native": fingerprints(baseline),
            "core": {s: overlap(cpu[s], gpu[s]) for s in cpu},
            "historical_left_drum_ratios": {
                "4090": sites(ref, left, indices),
                "blackwell": sites(ref, right, indices),
            },
        }
        print(args.profile, name, result["cases"][name]["core"], file=sys.stderr, flush=True)
        del baseline
    return result


if __name__ == "__main__":
    launch(
        replay,
        __file__,
        __doc__,
        study="original-cpu-archived-gpu-overlap-v1",
        exploratory=True,
        new_cuda_run=False,
        core=CORE,
    )
