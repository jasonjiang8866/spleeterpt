"""Screen native FP64 transposed convolutions in the first two five-stem decoder blocks."""

import argparse
import json
import os
import subprocess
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
from study_bass_window import RAW_SHA, ROOT, load_calibration, score
from verify_audio_parity import OfficialGraph
from verify_cuda_cli import pcm_hash

from spleeterpt import audio
from spleeterpt.cli import _cuda_precision
from spleeterpt.streaming import separate_file

ARMS = {"native": (), "block_1": (0,), "block_2": (1,), "both": (0, 1)}
CONTRASTS = (
    ("native", "block_1"),
    ("native", "block_2"),
    ("native", "both"),
    ("block_1", "both"),
    ("block_2", "both"),
)


@contextmanager
def widen(model, indices):
    with ExitStack() as stack:
        for net in model.unets.values():
            for index in indices:
                layer = net.decoder[index]
                stack.enter_context(
                    patch.object(layer, "forward", partial(layer.forward, wide=True))
                )
        yield


def transitions(before, after, targets):
    """Count actual threshold crossings, including changes hidden by equal totals."""
    fixed = introduced = 0
    for stem in before:
        fixed += np.count_nonzero(before[stem] & ~after[stem])
        introduced += np.count_nonzero(after[stem] & ~before[stem])
    left = before["bass"][0, targets]
    right = after["bass"][0, targets]
    target_fixed = np.count_nonzero(left & ~right)
    target_introduced = np.count_nonzero(right & ~left)
    return {
        "target_fixed": target_fixed,
        "target_introduced": target_introduced,
        "outside_fixed": fixed - target_fixed,
        "outside_introduced": introduced - target_introduced,
    }


@torch.inference_mode()
def measure(oracle, model, waveform, snapshot, targets, device, directory):
    stems = model.config.instruments
    path = directory / "input.wav"
    sf.write(path, waveform.numpy().T, model.config.sample_rate, subtype="FLOAT")
    # Both paths start at the same decoded float WAV boundary as the shipped CLI.
    waveform = audio.read_audio(path, model.config.sample_rate)
    input_hash = pcm_hash(waveform.numpy())
    if input_hash != snapshot["input_pcm_sha256"]:
        raise ValueError("FLOAT WAV input differs from the historical CLI fixture")
    ref = oracle.separate(waveform)
    ref_hash = {s: pcm_hash(ref[s]) for s in stems}
    record = {"input_pcm_sha256": input_hash, "reference_sha256": ref_hash, "modes": {}}
    for mode in ("full", "bounded"):
        arms, masks = {}, {}
        for name, indices in ARMS.items():
            with widen(model, indices):
                if mode == "full":
                    output = {
                        s: x.numpy()
                        for s, x in audio.separate(model, waveform, wide_fft=True).items()
                    }
                else:
                    files = separate_file(model, path, directory / name, wide_fft=True)
                    output = {
                        s: audio.read_audio(files[s], model.config.sample_rate).numpy()
                        for s in stems
                    }
            hashes = {s: pcm_hash(output[s]) for s in stems}
            if (
                name == "native"
                and device == "cuda"
                and (
                    hashes != snapshot["output_pcm_sha256"][mode]
                    or ref_hash != snapshot["reference_sha256"]
                )
            ):
                raise ValueError(f"Historical CUDA {mode} baseline or TF reference differs")
            rows, masks[name] = score(ref, output, targets, None)
            arms[name] = {"pcm_sha256": hashes, "stems": rows}
            if (
                name == "native"
                and device == "cuda"
                and rows["bass"]["target_failed"] != len(targets)
            ):
                raise ValueError("Historical CUDA target failures differ")
        record["modes"][mode] = {
            "arms": arms,
            "contrasts": {
                f"{left}_to_{right}": transitions(masks[left], masks[right], targets)
                for left, right in CONTRASTS
            },
        }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Start the frozen TF reference with oneDNN disabled")
    archive, targets, model, cases, prefix, upstream = load_calibration(
        args.weights, args.upstream_root, args.device
    )
    oracle = OfficialGraph(prefix, model.config.instruments, args.upstream_root)
    results = {}
    try:
        with _cuda_precision() if args.device == "cuda" else nullcontext():
            for name, waveform in cases.items():
                with tempfile.TemporaryDirectory() as temp:
                    results[name] = measure(
                        oracle,
                        model,
                        waveform,
                        archive["calibration"][name],
                        targets if name == "music_multiwindow" else np.array([], dtype=int),
                        args.device,
                        Path(temp),
                    )
    finally:
        oracle.close()
    report = {
        "device": args.device,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "checkpoint_sha256": archive["checkpoint_sha256"],
        "upstream_commit": upstream,
        "evidence_sha256": RAW_SHA,
        "reference_run": 46253940046,
        "targets": targets.tolist(),
        "scopes": list(ARMS),
        "atol": ATOL,
        "rtol": RTOL,
        "torch_version": str(torch.__version__),
        "tensorflow_version": tf.__version__,
        "bounded_fft_batch_policy": "auto",
        "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "cases": results,
        "release_eligible": False,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
