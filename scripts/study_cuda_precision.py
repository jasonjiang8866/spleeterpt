"""Compare three fixed FFT64 policies on verified private inputs. No downloads or leases."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from five_stem_precision import (
    MODES,
    OVERLAP_ADD,
    POLICIES,
    STUDY,
    SYNTHESIS_FFT_BATCH_POLICY,
    FiveStemPrecision,
    boundaries,
)
from study_frame_grid import (
    ATOL,
    CONFIG,
    CORE,
    RTOL,
    STEMS,
    SUPPORT,
    audio,
    check_sources,
    checked_manifest,
    fingerprints,
    load_model,
    pcm_hash,
    prepare,
    ratios,
    stats,
    unpack,
)
from study_frame_logits import GUARDS, checked
from study_output_heads import SAMPLES
from verify_cuda_cli import ROOT, read_outputs

from spleeterpt.cli import _cuda_precision
from spleeterpt.streaming import separate_file

sys.path.insert(0, str(ROOT / "runpod"))
from gpu_profile import ADA, MIG24, RTX5090, GPUProfileMismatch, validate_runtime


def measure(base, prediction, reference):
    """Count fixes and regressions against the same mode, stem and reference."""
    length = reference.shape[-1]
    ref = checked(reference, length)
    before = ratios(checked(base, length), ref)
    after = ratios(checked(prediction, length), ref)
    result = stats(before, after)
    result["windows"] = {
        name: stats(before[:, start:stop], after[:, start:stop])
        for name, (start, stop) in {"core": CORE, "support": SUPPORT, **GUARDS}.items()
        if stop <= length
    }
    result["left_ratios"] = {str(i): float(abs(after[0, i])) for i in SAMPLES.get(length, ())}
    if result["failed"]:
        result["worst"] = [int(v) for v in np.unravel_index(np.abs(after).argmax(), after.shape)]
    return result


def predict(probe, wave, mode):
    if mode == "full":
        return audio.separate(probe, wave, wide_fft=True)
    if mode not in OVERLAP_ADD:
        raise ValueError("Unknown inference mode")
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        wav = root / "mix.wav"
        sf.write(wav, wave.numpy().T, CONFIG.sample_rate, subtype="FLOAT")
        if pcm_hash(audio.read_audio(wav, CONFIG.sample_rate).numpy()) != pcm_hash(wave.numpy()):
            raise ValueError("Bounded input changed")
        separate_file(
            probe,
            wav,
            root / mode,
            wide_fft=True,
            overlap_add=OVERLAP_ADD[mode],
            synthesis_fft_batch_policy=SYNTHESIS_FFT_BATCH_POLICY[mode],
        )
        return read_outputs(root, mode, wave.shape[-1])


def differences(full, bounded):
    """Count changed stereo FP32 values including signed zero, without recording positions."""
    length = full.shape[-1]
    before = checked(full.numpy(), length)
    after = checked(bounded.numpy(), length)
    changed = before.view(np.uint32) != after.view(np.uint32)
    inside = sum(int(changed[:, a:b].sum()) for a, b in boundaries(length))
    return {"at_joins": inside, "elsewhere": int(changed.sum()) - inside}


def timed_predict(probe, wave, mode, device):
    """One end-to-end observation, including the bounded file round trip and cold calls."""
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = predict(probe, wave, mode)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return out, {
        "seconds": seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


def score_case(probes, wave, frozen, local, device):
    # The diagnostic keeps full CPU predictions only for this calibration case.
    # The bounded paths still read and write real float files independently.
    full = {}
    results = {policy: {} for policy in POLICIES}
    performance = {policy: {} for policy in POLICIES}
    for mode in MODES:
        for policy in POLICIES:
            out, performance[policy][mode] = timed_predict(probes[policy], wave, mode, device)
            if policy == "fft64":
                baseline = out
            if set(out) != set(STEMS):
                raise ValueError("Incomplete five-stem output")
            if mode == "full":
                full[policy] = out
            track = results[policy][mode] = {}
            for stem in STEMS:
                track[stem] = {
                    "hash": pcm_hash(out[stem].numpy()),
                    "frozen": measure(baseline[stem], out[stem], frozen[stem]),
                    "local": measure(baseline[stem], out[stem], local[stem]),
                }
                if mode in OVERLAP_ADD:
                    track[stem]["vs_full"] = differences(full[policy][stem], out[stem])
            del out
        del baseline
    return results, performance


def hardware(device, expected, *, progress=lambda stage: None, synthesis=False):
    """Emit only fixed check names. Standalone studies do not write relay state."""
    if device == "cpu":
        if expected:
            raise ValueError("No GPU target for CPU replay")
        return {}, None

    progress("cuda-torch")
    if torch.__version__ != "2.8.0+cu128":
        raise RuntimeError("Require the pinned PyTorch build for real CUDA")
    progress("cuda-runtime")
    if torch.version.cuda != "12.8":
        raise RuntimeError("Require the pinned CUDA runtime")
    progress("cuda-available")
    if not torch.cuda.is_available():
        raise RuntimeError("Require real CUDA")

    progress("cuda-target")
    targets = {"4090": ADA, "blackwell": MIG24}
    if synthesis:
        targets["5090"] = RTX5090
    if expected not in targets:
        raise ValueError("Unexpected CUDA target")
    gpu = targets[expected]
    runtime = {"requested_gpu": gpu}
    progress("cuda-count")
    runtime["device_count"] = torch.cuda.device_count()
    # Avoid a misleading device-name error if no device can be selected.
    if runtime["device_count"] != 1:
        progress("cuda-count-mismatch")
        raise GPUProfileMismatch("count")
    progress("cuda-name")
    runtime["name"] = torch.cuda.get_device_name()
    progress("cuda-capability")
    runtime["capability"] = list(torch.cuda.get_device_capability())
    progress("cuda-memory")
    runtime["total_memory_bytes"] = torch.cuda.get_device_properties().total_memory
    try:
        validate_runtime(runtime, gpu, synthesis=synthesis)
    except GPUProfileMismatch as error:
        progress(f"cuda-{error.field}-mismatch")
        raise

    progress("cuda-driver")
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=15,
        ).strip()
    except FileNotFoundError:
        progress("cuda-driver-missing")
        raise
    except subprocess.TimeoutExpired:
        progress("cuda-driver-timeout")
        raise
    except subprocess.CalledProcessError:
        progress("cuda-driver-exit")
        raise
    if not driver:
        progress("cuda-driver-empty")
        raise RuntimeError("Missing CUDA driver version")
    return runtime, driver.splitlines()[0]


def cpu_model():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return None


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


@torch.inference_mode()
def run(args):
    if os.getenv("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise RuntimeError("Set TF_ENABLE_ONEDNN_OPTS=0 before starting")
    torch.set_num_threads(2)
    runtime, driver = hardware(args.device, args.target)
    spec, hashes = checked_manifest()
    prefix, converted = check_sources(args.weights, args.upstream_root, spec, hashes)
    frozen = unpack(args.frozen.read_bytes(), spec)
    from verify_audio_parity import OfficialGraph, audio_cases, tf

    if tf.__version__ != "2.18.1":
        raise ValueError("Unexpected TensorFlow version")
    inputs = audio_cases(prepare(args.audio, spec, frozen)["music_original"], CONFIG, True)
    if set(inputs) != set(spec["cases"]):
        raise ValueError("Unexpected calibration cases")
    for name, wave in inputs.items():
        c = spec["cases"][name]
        if pcm_hash(checked(wave, c["samples"])) != c["input_pcm_sha256"]:
            raise ValueError("Unpinned calibration input")
    source_commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "scripts", "src", "runpod"))
    if args.device == "cuda" and any(
        key in os.environ for key in ("DNNL_MAX_CPU_ISA", "ONEDNN_MAX_CPU_ISA")
    ):
        raise ValueError("Unexpected CPU dispatch override")
    if args.device == "cuda" and (dirty or os.getenv("SPT_COMMIT", source_commit) != source_commit):
        raise ValueError("CUDA requires clean sources at the expected revision")
    model = load_model(converted, args.device)
    if model.config != CONFIG:
        raise ValueError("Unexpected five-stem configuration")
    probes = {k: FiveStemPrecision(model, k) for k in POLICIES}
    result = {
        "study": STUDY,
        "overlap_add": dict(OVERLAP_ADD),
        "synthesis_fft_batch_policy": dict(SYNTHESIS_FFT_BATCH_POLICY),
        "device": args.device,
        "runtime": runtime,
        "driver": driver,
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "cpu_model": cpu_model(),
        "torch_threads": torch.get_num_threads(),
        "tf_enable_onednn_opts": os.environ["TF_ENABLE_ONEDNN_OPTS"],
        "source_commit": source_commit,
        "source_modified": dirty,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "frozen_sha256": spec["sha256"],
        "verified_mp3_sha256": spec["source"]["audio_sha256"],
        "upstream_commit": spec["source"]["upstream_commit"],
        "converted_sha256": spec["source"]["converted_sha256"],
        "atol": ATOL,
        "rtol": RTOL,
        "release_eligible": False,
        "holdout_opened": False,
        "cases": {},
    }
    with (
        closing(OfficialGraph(prefix, STEMS, args.upstream_root)) as oracle,
        _cuda_precision() if args.device == "cuda" else nullcontext(),
    ):
        for name, wave in inputs.items():
            local = oracle.separate(wave)
            policies, performance = score_case(probes, wave, frozen[name], local, args.device)
            result["cases"][name] = {
                "input": pcm_hash(wave.numpy()),
                "samples": wave.shape[-1],
                "local": fingerprints(local),
                "policies": policies,
                "performance": performance,
            }
            print(name, "measured", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "upstream_root", "frozen"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--target", choices=("4090", "blackwell"))
    args = parser.parse_args()
    if (args.device == "cuda") != bool(args.target):
        parser.error("Supply --target exactly for CUDA runs")
    if args.output.exists():
        parser.error("Output must be a new file")
    os.umask(0o077)
    data = run(args)
    body = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    with args.output.open("x") as out:
        out.write(body + "\n")


if __name__ == "__main__":
    main()
