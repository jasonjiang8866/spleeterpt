"""Replay the drum branch of decoder block 6 on identical native inputs in every window."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from diagnose_numerics import nchw, nhwc
from parity_metrics import ATOL, RTOL
from study_bass_window import ROOT, WINDOW, load_calibration, score, window_pass
from study_bn_order import decoder_controls
from study_native_drum_tail import precision
from study_network_halves import graph_boundary
from verify_audio_parity import OfficialGraph
from verify_cuda_cli import pcm_hash

from spleeterpt import audio
from spleeterpt.cli import _cuda_precision
from spleeterpt.convert import layer_name
from spleeterpt.pretrained import digest

sys.path.insert(0, str(ROOT / "runpod"))
from drum_block6_result import ARMS, BANDS, failure_patterns
from native_drum_tail_result import TRACK, frozen_points


def band_values(array, first, last, offset, bins):
    """Select inclusive global frames from a [time, frequency, channel] model window."""
    if not 0 <= first - offset <= last - offset < array.shape[0] or not 0 < bins <= array.shape[1]:
        raise ValueError("Requested frames or bins outside the model window")
    return array[first - offset : last - offset + 1, :bins, :]


def stage_errors(observed, reference, config):
    result = {}
    for name, (first, last) in BANDS.items():
        result[name] = {}
        for stage, value in observed.items():
            args = (first, last, WINDOW * config.segment_frames, config.frequency_bins)
            ref = band_values(reference[stage], *args)
            out = band_values(value, *args)
            if ref.shape != out.shape or not (np.isfinite(ref).all() and np.isfinite(out).all()):
                raise ValueError("Invalid stage observation")
            delta = out.astype(np.float64) - ref
            result[name][stage] = {
                "bins": delta.size,
                "changed": int(np.count_nonzero(delta)),
                "rms": float(np.sqrt(np.mean(delta**2))),
                "max_abs": float(np.max(np.abs(delta))),
            }
    return result


def waveform_counts(ref, out, baseline, config):
    _, masks = score(ref, out, [], None)
    paired = {}
    for stem, mask in masks.items():
        prev = mask if baseline is None else baseline[stem]
        paired[stem] = {
            "failed": int(mask.sum()),
            "fixed": int((prev & ~mask).sum()),
            "introduced": int((mask & ~prev).sum()),
        }
    probes = {}
    flags = {}
    for name, (stem, coords) in frozen_points().items():
        groups = {name: coords}
        if name == "bass_guard":
            for band in ("bass_control", "bass_regression"):
                first, last = BANDS[band]
                groups[band] = [
                    (c, s)
                    for c, s in coords
                    if first <= s // config.hop_length + 1
                    and (s + config.n_fft - 1) // config.hop_length <= last
                ]
        for key, group in groups.items():
            c, s = np.asarray(group, dtype=int).T
            official = ref[stem][c, s].astype(np.float64)
            ratio = np.abs(out[stem][c, s] - official) / (ATOL + RTOL * np.abs(official))
            if key != "bass_guard":
                flags[key] = masks[stem][c, s].tolist()
            probes[key] = {
                "count": len(group),
                "failed": int(masks[stem][c, s].sum()),
                "max_ratio": float(ratio.max()),
            }
    return {"stems": paired, "probes": probes}, masks, flags


def tail_tensors(oracle, model):
    index = model.config.instruments.index("drums")
    _, source, conv = decoder_controls(model, oracle, block=5)[index]
    base = "pretrained/" + layer_name("batch_normalization", index * 12 + 11)
    norm = oracle.graph.get_tensor_by_name(base + "/cond/Merge:0")
    activation = oracle.graph.get_tensor_by_name(base + "/cond/FusedBatchNorm_1:0").op.inputs[0]
    while activation.op.type in ("Switch", "Identity"):
        activation = activation.op.inputs[0]
    _, head = graph_boundary(oracle.graph, index)
    return source, {"conv": conv, "activation": activation, "norm": norm, "head": head}


def run_arm(arm, oracle, model, waveform, tensors, cache):
    source, nodes = tensors
    net = model.unets["drums"]
    current = -1
    magnitude = None
    stages, logits = {}, {}

    def enter(module, args):
        nonlocal current, magnitude
        current += 1
        magnitude = nhwc(args[0].cpu())

    def freeze(module, args):
        x = nhwc(args[0].cpu())
        identity = (pcm_hash(x), pcm_hash(magnitude))
        if arm == "fp32":
            values = oracle.session.run(
                nodes, {source: x, oracle.builder.spectrogram_feature: magnitude}
            )
            cache.append({"identity": identity, "values": values})
        elif cache[current]["identity"] != identity:
            raise ValueError("Drum block input or magnitude changed across arms")

    def boundary(stage):
        def hook(module, args, out):
            effective = out
            if arm == "tf_" + stage:
                effective = torch.empty_like(out).copy_(nchw(cache[current]["values"][stage]))
            if current == WINDOW:
                stages[stage] = nhwc(effective.cpu())[0]
                if stage == "norm":
                    stages["activation"] = nhwc(args[0].cpu())[0]
            return effective

        return hook

    def observe(stage, stem, value):
        if stage == "logits":
            logits[stem] = nhwc(value.unsqueeze(0).cpu())[0]
        elif stage == "ratio_mask" and stem in ("drums", "bass"):
            stages[stem + "_mask"] = nhwc(value.unsqueeze(0).cpu())[0]

    with ExitStack() as stack:
        stack.enter_context(precision(model, "drum_block6" if arm == "fp64" else "early_only"))
        stack.callback(model.register_forward_pre_hook(enter).remove)
        stack.callback(net.decoder[-1].register_forward_pre_hook(freeze).remove)
        for stage, layer in (
            ("conv", net.decoder[-1]),
            ("norm", net.decoder_norm[-1]),
            ("head", net.output),
        ):
            stack.callback(layer.register_forward_hook(boundary(stage)).remove)
        out = window_pass(model, waveform, observe=observe)
    if current + 1 != len(cache) or set(logits) != set(model.config.instruments):
        raise ValueError("Incomplete fixed-input replay")
    if not np.array_equal(logits["drums"], stages["head"]):
        raise ValueError("Observed drum logits differ from the effective head")
    return out, stages, logits


@torch.inference_mode()
def measure(oracle, model, waveform, device):
    config = model.config
    first = WINDOW * config.segment_frames
    ref = oracle.separate(waveform)
    carrier = audio.stft(waveform.to(device), config, inference=True, wide_fft=True)
    chunk = carrier[:, first : first + config.segment_frames]
    if chunk.shape[1] != config.segment_frames:
        raise ValueError("Expected a complete target window")
    cache, arms = [], {}
    baseline = None
    wave_hashes = {}
    flags = {}
    tensors = tail_tensors(oracle, model)
    for arm in ARMS:
        out, seen, logits = run_arm(arm, oracle, model, waveform, tensors, cache)
        wave_hashes[arm] = {s: pcm_hash(v) for s, v in out.items()}
        if arm in ("fp32", "fp64"):
            with precision(model, "early_only" if arm == "fp32" else "drum_block6"):
                direct = audio.separate(model, waveform, wide_fft=True)
            if wave_hashes[arm] != {s: pcm_hash(v.numpy()) for s, v in direct.items()}:
                raise ValueError("Tracing changed the native waveform")
        other = {s: pcm_hash(v) for s, v in logits.items() if s != "drums"}
        if arm == "fp32":
            fixed_logits = other
            values = cache[WINDOW]["values"]
            official = {k: v[0] for k, v in values.items()}
            # Preserve all four native non-drum logits and the actual FFT64 carrier.
            mixed = {**logits, "drums": official["head"]}
            mag = chunk.abs()[..., : config.frequency_bins]
            feature = nhwc(mag.unsqueeze(0).cpu())
            if pcm_hash(feature) != cache[WINDOW]["identity"][1]:
                raise ValueError("Reference magnitude differs from the observed model input")
            feed = {
                oracle.graph.get_tensor_by_name("pretrained/stack:0"): np.stack(
                    [mixed[s] for s in config.instruments], axis=-1
                )[None],
                oracle.builder.spectrogram_feature: feature,
                oracle.builder.stft_feature: chunk.cpu().numpy().transpose(1, 2, 0),
            }
            masks = oracle.session.run(oracle.builder.masks, feed)
            for s in ("drums", "bass"):
                official[s + "_mask"] = masks[s]
        elif fixed_logits != other:
            raise ValueError("Non-drum logits changed in the observed window")
        row, mask, flags[arm] = waveform_counts(ref, out, baseline, config)
        if arm == "fp32":
            baseline = mask
        row["stages"] = stage_errors(seen, official, config)
        if arm.startswith("tf_") and any(
            group[arm.removeprefix("tf_")]["changed"] for group in row["stages"].values()
        ):
            raise ValueError("TF intervention failed its exact stage restoration control")
        arms[arm] = row
    return {
        "arms": arms,
        "probe_failure_patterns": failure_patterns(flags),
        "model_windows": len(cache),
        "native_controls_match_uninstrumented": True,
        "norm_head_pcm_match": {
            s: wave_hashes["tf_norm"][s] == wave_hashes["tf_head"][s] for s in config.instruments
        },
        "reference_sha256": {s: pcm_hash(v) for s, v in ref.items()},
        "input_pcm_sha256": pcm_hash(waveform.numpy()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    for name in ("weights", "upstream-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Disable oneDNN for the TensorFlow CPU reference")
    archive, _, model, cases, prefix, upstream = load_calibration(
        args.weights, args.upstream_root, args.device
    )
    oracle = OfficialGraph(prefix, model.config.instruments, args.upstream_root)
    try:
        with _cuda_precision() if args.device == "cuda" else nullcontext():
            report = measure(oracle, model, cases[TRACK], args.device)
    finally:
        oracle.close()
    report.update(
        study_kind="drum-block6-boundaries",
        device=args.device,
        gpu_name=torch.cuda.get_device_name() if args.device == "cuda" else None,
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        script_sha256=digest(Path(__file__)),
        checkpoint_sha256=archive["checkpoint_sha256"],
        upstream_commit=upstream,
        torch_version=str(torch.__version__),
        tensorflow_version=tf.__version__,
        frames=BANDS,
        track=TRACK,
        window=WINDOW,
        atol=ATOL,
        rtol=RTOL,
        release_eligible=False,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
