"""Cross two native drum-decoder precisions throughout the five-input FFT64 calibration."""

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import tensorflow as tf
import torch
from parity_metrics import ATOL, RTOL
from study_bass_window import ROOT, load_calibration, score
from study_early_decoder import infer_waveform, widen
from verify_audio_parity import OfficialGraph
from verify_cuda_cli import pcm_hash

from spleeterpt import audio
from spleeterpt.cli import _cuda_precision
from spleeterpt.pretrained import digest

sys.path.insert(0, str(ROOT / "runpod"))
from drum_logits_result import historical_archive
from native_drum_tail_result import ARMS, MODES, TRACK, compact, frozen_points


@contextmanager
def precision(model, arm):
    if arm not in ARMS:
        raise ValueError("Unknown native drum precision")
    with ExitStack() as stack:
        stack.enter_context(widen(model, (0, 1)))
        if arm in ("drum_block6", "drum_block6_head"):
            stack.enter_context(widen(model, (5,), stems={"drums"}))
        if arm in ("drum_head", "drum_block6_head"):
            head = model.unets["drums"].output
            stack.enter_context(patch.object(head, "forward", partial(head.forward, wide=True)))
        yield


def probes(waves, points):
    result = {}
    for group, (stem, coords) in points.items():
        channels, samples = np.asarray(coords, dtype=np.int64).T
        result[group] = waves[stem][channels, samples].tolist()
    return result


@torch.inference_mode()
def measure(oracle, model, waveform, temp, points):
    path = temp / "input.wav"
    sf.write(path, waveform.numpy().T, model.config.sample_rate, subtype="FLOAT")
    waveform = audio.read_audio(path, model.config.sample_rate)
    ref = oracle.separate(waveform)
    case = {
        "reference_sha256": {s: pcm_hash(v) for s, v in ref.items()},
        "input_pcm_sha256": pcm_hash(waveform.numpy()),
        "probe_reference": probes(ref, points),
        "modes": {},
    }
    for mode in MODES:
        arms = case["modes"][mode] = {}
        for arm in ARMS:
            with precision(model, arm):
                out = infer_waveform(model, waveform, path, temp / arm, mode)
            _, masks = score(ref, out, [], None)
            arms[arm] = {
                "pcm_sha256": {s: pcm_hash(v) for s, v in out.items()},
                "failed": {
                    s: [np.flatnonzero(c).tolist() for c in mask] for s, mask in masks.items()
                },
                "probe_output": probes(out, points),
            }
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], required=True)
    for arg in ("weights", "upstream-root", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Disable oneDNN for the reference")
    archive, _, model, cases, prefix, upstream = load_calibration(
        args.weights, args.upstream_root, args.device
    )
    hist = historical_archive(args.device)
    oracle = OfficialGraph(prefix, model.config.instruments, args.upstream_root)
    observed = {}
    matched = True
    try:
        with _cuda_precision() if args.device == "cuda" else nullcontext():
            for name, wave in cases.items():
                with tempfile.TemporaryDirectory() as temp:
                    case = measure(
                        oracle, model, wave, Path(temp), frozen_points() if name == TRACK else {}
                    )
                observed[name] = case
                old = hist["cases"][name]
                if case["input_pcm_sha256"] != old["input_pcm_sha256"]:
                    raise ValueError("Calibration input changed")
                matched &= case["reference_sha256"] == old["reference_sha256"] and all(
                    case["modes"][m][ARMS[0]]["pcm_sha256"]
                    == old["modes"][m]["arms"]["all_stems"]["pcm_sha256"]
                    for m in MODES
                )
                if args.device == "cuda" and not matched:
                    raise ValueError("Blackwell historical waveform replay failed")
    finally:
        oracle.close()
    report = {
        "study_kind": "native-drum-tail",
        "reference_run": 48283695669,
        "device": args.device,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "upstream_commit": upstream,
        "checkpoint_sha256": archive["checkpoint_sha256"],
        "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "tensorflow_version": tf.__version__,
        "torch_version": str(torch.__version__),
        "script_sha256": digest(Path(__file__)),
        "cases": observed,
        "historical_control_match": matched,
        "atol": ATOL,
        "rtol": RTOL,
        "release_eligible": False,
    }
    if args.device == "cuda":
        cli = json.loads((args.output.parent / "cuda-cli.json").read_bytes())
    else:
        cli = json.loads(
            gzip.decompress(
                (ROOT / "docs/results/drum-frames-20261209/cuda-cli.json.gz").read_bytes()
            )
        )
    summary = compact(report, cli)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
