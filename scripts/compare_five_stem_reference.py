"""Freeze official TF calibration PCM or score each CLI output against two references."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from parity_metrics import ATOL, RTOL, agreement_with_failures
from verify_cuda_cli import CONFIG, MODES, ROOT, cli, pcm_hash, read_outputs

from spleeterpt.audio import read_audio
from spleeterpt.cli import main as cpu_cli
from spleeterpt.pretrained import digest

MANIFEST = ROOT / "scripts/five_stem_reference.json"
HISTORY = ROOT / "docs/results/five-stem-20261102/5stems-strict-final.json"
CPU_MODES = ("default", "precision")
STEMS = CONFIG.instruments


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def checked_manifest():
    spec = json.loads(MANIFEST.read_text())
    pins = json.loads((ROOT / "scripts/five_stem_source.json").read_text())
    history = json.loads(HISTORY.read_text())
    cases = history["case_provenance"]
    if (
        spec["schema_version"] != 1
        or spec["layout"] != "stereo planar float32 little-endian"
        or spec["sample_rate"] != CONFIG.sample_rate
        or spec["case_order"] != list(cases)
        or set(spec["cases"]) != set(cases)
        or spec["instruments"] != list(STEMS)
        or spec["source"]
        != {k: pins[k] for k in ("upstream_commit", "audio_sha256", "converted_sha256")}
        or spec["bytes"] != sum(c["samples"] * 8 * len(STEMS) for c in cases.values())
    ):
        raise ValueError("Invalid frozen calibration manifest")
    for name, old in cases.items():
        case = spec["cases"][name]
        if (
            case["samples"] != old["samples"]
            or case["input_pcm_sha256"] != old["decoded_pcm_sha256"]
            or set(case["reference_sha256"]) != set(STEMS)
        ):
            raise ValueError(f"Calibration inventory mismatch: {name}")
    return spec, history["tf_checkpoint_files"]


def check_sources(upstream, weights, pins, tf_hashes):
    source, checkpoint = upstream / "audio_example.mp3", weights / "5stems.pt"
    prefix = weights / "5stems/model"
    if (
        git(upstream, "rev-parse", "HEAD") != pins["upstream_commit"]
        or git(upstream, "status", "--porcelain", "--", "spleeter")
        or digest(source) != pins["audio_sha256"]
        or digest(checkpoint) != pins["converted_sha256"]
        or any(digest(Path(str(prefix) + k)) != v for k, v in tf_hashes.items())
    ):
        raise ValueError("Source or checkpoint differs from frozen calibration")
    return source, checkpoint, prefix


def check_pcm(array, samples):
    if (
        array.dtype != np.dtype("<f4")
        or array.shape != (2, samples)
        or not np.isfinite(array).all()
    ):
        raise ValueError("Expected finite stereo float32 calibration PCM of the exact length")


def unpack(data, spec):
    """No archive extraction or deserialization. All offsets come from the pinned cases."""
    if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("Frozen PCM digest or length mismatch")
    result = {}
    offset = 0
    for name in spec["case_order"]:
        case = spec["cases"][name]
        samples = case["samples"]
        result[name] = {}
        for stem in spec["instruments"]:
            array = np.frombuffer(data, "<f4", 2 * samples, offset).reshape(2, samples)
            check_pcm(array, samples)
            if pcm_hash(array) != case["reference_sha256"][stem]:
                raise ValueError(f"Frozen PCM mismatch: {name}/{stem}")
            result[name][stem] = array
            offset += array.nbytes
    if offset != len(data):
        raise ValueError("Unexpected trailing PCM")
    return result


def reference_bytes(spec, cases, oracle):
    chunks = []
    for name in spec["case_order"]:
        ref = oracle.separate(cases[name])
        for stem in spec["instruments"]:
            check_pcm(ref[stem], spec["cases"][name]["samples"])
            chunks.append(ref[stem].tobytes("C"))
    return b"".join(chunks)


def fingerprint(spec, data):
    """Identify unsupported hosts without storing or scoring an unpinned reference."""
    if len(data) != spec["bytes"]:
        raise ValueError("Unexpected calibration byte count")
    observed = hashlib.sha256(data).hexdigest()
    matched = observed == spec["sha256"]
    if matched:
        unpack(data, spec)
    return {
        "bytes": len(data),
        "expected_sha256": spec["sha256"],
        "observed_sha256": observed,
        "matched": matched,
    }


def freeze(path, spec, cases, oracle):
    data = reference_bytes(spec, cases, oracle)
    # A different host may produce different bytes. Never rebaseline or write them.
    unpack(data, spec)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(data)


def score(reference, value):
    metrics, mask = agreement_with_failures(reference, value)
    return {
        k: metrics[k]
        for k in ("strict_failed_samples", "max_absolute_error", "max_tolerance_ratio")
    }, mask


def paired(frozen, local, output):
    for value in (frozen, local, output):
        check_pcm(value, frozen.shape[-1])
    a, fails_a = score(frozen, output)
    b, fails_b = score(local, output)
    return {
        "output_pcm_sha256": pcm_hash(output),
        "frozen": a,
        "local": b,
        "failed_both": int((fails_a & fails_b).sum()),
        "failed_frozen_only": int((fails_a & ~fails_b).sum()),
        "failed_local_only": int((fails_b & ~fails_a).sum()),
    }


def run_cli(device, mode, checkpoint, wav, root):
    if device == "cuda":
        cli(checkpoint, wav, root, mode, profile="fft64")
    else:
        args = [
            "separate",
            str(wav),
            "--checkpoint",
            str(checkpoint),
            "--device",
            "cpu",
            "--output",
            str(root / mode),
        ]
        if mode == "precision":
            args.append("--five-stem-cpu-precision")
        cpu_cli(args)


def compare_case(device, checkpoint, audio, key, frozen, local, *, stream=None):
    frames = audio.shape[1]
    for stem in STEMS:
        check_pcm(local[stem], frames)
        check_pcm(frozen[stem], frames)
        if stream is not None:
            stream.write(local[stem].tobytes())
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav = root / "input.wav"
        sf.write(wav, audio.numpy().T, CONFIG.sample_rate, subtype="FLOAT")
        if pcm_hash(read_audio(wav, CONFIG.sample_rate).numpy()) != key:
            raise ValueError("CLI input changed on WAV round trip")
        for mode in MODES if device == "cuda" else CPU_MODES:
            run_cli(device, mode, checkpoint, wav, root)
            outputs = read_outputs(root, mode, frames)
            results[mode] = {s: paired(frozen[s], local[s], outputs[s].numpy()) for s in STEMS}
            if stream is not None:
                for stem in STEMS:
                    stream.write(outputs[stem].numpy().tobytes())
    return {
        "input_pcm_sha256": key,
        "local_sha256": {s: pcm_hash(local[s]) for s in STEMS},
        "reference_drift": {s: score(frozen[s], local[s])[0] for s in STEMS},
        "modes": results,
    }


def summarize(calibration, spec, device):
    rows = [(name, case, s) for name, case in calibration.items() for s in STEMS]
    result = {
        "waveforms": len(rows),
        "reference_hash_matches": sum(
            case["local_sha256"][s] == spec["cases"][name]["reference_sha256"][s]
            for name, case, s in rows
        ),
        "reference_waveforms_in_tolerance": sum(
            case["reference_drift"][s]["strict_failed_samples"] == 0 for _, case, s in rows
        ),
        "modes": {},
    }
    for mode in MODES if device == "cuda" else CPU_MODES:
        pairs = [case["modes"][mode][s] for _, case, s in rows]
        counts = {
            side: [p[side]["strict_failed_samples"] for p in pairs] for side in ("frozen", "local")
        }
        result["modes"][mode] = {
            "passed_frozen": counts["frozen"].count(0),
            "passed_local": counts["local"].count(0),
            "changed_verdicts": sum(
                (f == 0) != (l == 0) for f, l in zip(counts["frozen"], counts["local"])
            ),
            **{
                key: sum(p[key] for p in pairs)
                for key in ("failed_both", "failed_frozen_only", "failed_local_only")
            },
        }
    return result


def run(args):
    spec, tf_hashes = checked_manifest()
    capture = args.action in ("freeze", "fingerprint")
    if args.reference and args.reference.resolve().is_relative_to(ROOT):
        raise ValueError("Keep calibration PCM outside the repository")
    if os.getenv("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Set TF_ENABLE_ONEDNN_OPTS=0 before starting Python")
    if (
        os.getenv("ONEDNN_MAX_CPU_ISA")
        != (spec["capture"]["ONEDNN_MAX_CPU_ISA"] if capture else None)
        or os.getenv("DNNL_MAX_CPU_ISA") is not None
    ):
        raise ValueError(
            "Set ONEDNN_MAX_CPU_ISA=AVX2 only for freeze/fingerprint and unset DNNL_MAX_CPU_ISA"
        )
    if not capture:
        with args.reference.open("rb") as stream:
            frozen = unpack(stream.read(spec["bytes"] + 1), spec)
    source, checkpoint, prefix = check_sources(
        args.upstream_root, args.weights, spec["source"], tf_hashes
    )

    from study_audio_cross import environment
    from verify_audio_parity import OfficialGraph, audio_cases, tf

    if tf.__version__ != spec["capture"]["tensorflow"]:
        raise ValueError("Unexpected TensorFlow version")
    tf.config.set_visible_devices([], "GPU")
    torch.set_num_threads(2)
    cases = audio_cases(read_audio(source, CONFIG.sample_rate), CONFIG, True)
    if set(cases) != set(spec["cases"]):
        raise ValueError("Calibration cases changed")
    for name, audio in cases.items():
        case = spec["cases"][name]
        check_pcm(audio.numpy(), case["samples"])
        if pcm_hash(audio.numpy()) != case["input_pcm_sha256"]:
            raise ValueError(f"Calibration PCM changed: {name}")
    private = getattr(args, "private_pcm", None)
    if private and (capture or private.resolve().is_relative_to(ROOT)):
        raise ValueError("Use a private output outside the checkout for scoring only")
    with (
        closing(OfficialGraph(prefix, STEMS, args.upstream_root)) as oracle,
        os.fdopen(os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")
        if private
        else nullcontext() as stream,
    ):
        if args.action == "fingerprint":
            info = fingerprint(spec, reference_bytes(spec, cases, oracle))
            info.update(cpu_model=environment()["cpu_model"], tensorflow=tf.__version__)
            print(json.dumps(info))
            return
        if capture:
            freeze(args.reference, spec, cases, oracle)
            return
        env = environment()
        report = {
            "study": "five-stem-frozen-reference-v1",
            "release_eligible": False,
            "source_commit": git(ROOT, "rev-parse", "HEAD"),
            "working_tree_modified": bool(git(ROOT, "status", "--porcelain")),
            "script_sha256": digest(Path(__file__)),
            "manifest_sha256": digest(MANIFEST),
            "frozen_sha256": spec["sha256"],
            "source": spec["source"],
            "tf_checkpoint_files": tf_hashes,
            "environment": {
                k: env[k]
                for k in (
                    "cpu_model",
                    "tensorflow",
                    "torch",
                    "numpy",
                    "python",
                    "libsndfile",
                    "torch_threads",
                )
            },
            "tf_enable_onednn_opts": os.getenv("TF_ENABLE_ONEDNN_OPTS"),
            "local_onednn_max_cpu_isa": os.getenv("ONEDNN_MAX_CPU_ISA"),
            "device": args.action,
            "gpu": torch.cuda.get_device_name() if args.action == "cuda" else None,
            "cli_profile": "fft64"
            if args.action == "cuda"
            else "full-track default and CPU precision",
            "thresholds": {"atol": ATOL, "rtol": RTOL},
            "calibration": {},
        }
        if private:
            report["environment"].update(
                thread_settings=env["environment_variables"],
                tf_session_threads=env["tf_session_threads"],
                cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if args.action == "cuda" else None,
                cpu_capability=env["torch_cpu_capability"],
            )
        for name in spec["case_order"]:
            audio = cases[name]
            report["calibration"][name] = compare_case(
                args.action,
                checkpoint,
                audio,
                spec["cases"][name]["input_pcm_sha256"],
                frozen[name],
                oracle.separate(audio),
                stream=stream,
            )
    if private:
        if private.stat().st_size != spec["bytes"] * 3:
            raise ValueError("Incomplete private PCM")
        report["private_pcm"] = {
            "bytes": private.stat().st_size,
            "sha256": digest(private),
            "layout": "case/stream/stem/channel/frame:<f4",
            "streams": ["local", *(MODES if args.action == "cuda" else CPU_MODES)],
        }
    report["summary"] = summarize(report["calibration"], spec, args.action)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fingerprint", "freeze", "cpu", "cuda"))
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--private-pcm", type=Path)
    options = parser.parse_args()
    if (options.action == "fingerprint") != (options.reference is None):
        parser.error("--reference is required except in fingerprint mode")
    if (options.action in ("cpu", "cuda")) != (options.output is not None):
        parser.error("only cpu and cuda comparisons require --output")
    run(options)
