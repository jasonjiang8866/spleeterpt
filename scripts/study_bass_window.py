"""Attribute the frozen five-stem bass burst with full-context, single-window substitutions."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf
import torch
from diagnose_numerics import nchw, nhwc
from parity_metrics import ATOL, RTOL
from study_audio_cross import reconstruct, tf_layout
from study_network_halves import graph_boundary
from verify_audio_parity import OfficialGraph, audio_cases
from verify_cuda_cli import pcm_hash

from spleeterpt import audio
from spleeterpt.checkpoint import load_model
from spleeterpt.cli import _cuda_precision
from spleeterpt.convert import layer_name
from spleeterpt.pretrained import digest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/results/cuda-multiwindow-20261129/cuda-cli.json.gz"
RAW_SHA = "0d12e2af3535734e80fffa7eddd0cf0bdbae0e325047147db8c70c495f120c5e"
WINDOW = 1  # zero-based


def frozen_case():
    raw = gzip.decompress(EVIDENCE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != RAW_SHA:
        raise ValueError("Frozen location evidence changed")
    archive = json.loads(raw)
    case = archive["calibration"]["music_multiwindow"]
    row = case["failure_locations"]["stems"]["bass"]["full"][0]
    indices = np.array([p for p in row["sample_indices"] if 1012857 <= p <= 1013686])
    if row["omitted"] or len(np.unique(indices)) != 199:
        raise ValueError("Incomplete frozen left-bass sample set")
    return archive, case, indices


def score(reference, output, targets, previous):
    """Use the same TF denominator for every arm. Count transitions over the whole waveform."""
    rows, masks = {}, {}
    for stem, ref in reference.items():
        value = np.asarray(output[stem])
        if value.shape != ref.shape or not np.isfinite(value).all() or not np.isfinite(ref).all():
            raise ValueError("Invalid intervention waveform")
        ref64 = ref.astype(np.float64)
        delta = (value - ref64) / (ATOL + RTOL * np.abs(ref64))
        mask = np.abs(delta) > 1
        masks[stem] = mask
        row = {"failed": int(mask.sum()), "max_tolerance_ratio": float(np.abs(delta).max())}
        if previous is not None:
            row["fixed_vs_previous"] = int((previous[stem] & ~mask).sum())
            row["introduced_vs_previous"] = int((mask & ~previous[stem]).sum())
        if stem == "bass":
            row["target_failed"] = int(mask[0, targets].sum())
            row["target_signed_error_over_tolerance"] = delta[0, targets].tolist()
        rows[stem] = row
    return rows, masks


def window_pass(
    model,
    waveform,
    *,
    capture=None,
    stage=None,
    values=None,
    masks=None,
    spectra=None,
    observe=None,
):
    """Run the production FFT64 full-file path. Hooks replace only window 2."""
    index = -1

    def enter(module, args):
        nonlocal index
        index += 1
        if capture is not None and index == WINDOW:
            capture["magnitude"] = nhwc(args[0].cpu())

    def collect(dest):
        def hook(module, args, out):
            if index == WINDOW:
                dest.append(nhwc(out.cpu()))

        return hook

    def substitute(value):
        def hook(module, args, out):
            if index == WINDOW:
                return torch.empty_like(out).copy_(nchw(value))

        return hook

    def head_hook(stem):
        def hook(module, args, out):
            if index == WINDOW:
                observe("logits", stem, out[0])

        return hook

    native_softmax = torch.Tensor.softmax

    def softmax(x, *args, **kwargs):
        result = native_softmax(x, *args, **kwargs)
        if index == WINDOW:
            for i, stem in enumerate(model.config.instruments):
                observe("softmax", stem, result[0, i])
        return result

    ratio_masks, istft = audio.ratio_masks, audio.istft

    def ratio(estimates, config):
        result = ratio_masks(estimates, config)
        if index == WINDOW:
            if masks is not None:
                result = torch.empty_like(result).copy_(masks)
            if observe is not None:
                for i, stem in enumerate(config.instruments):
                    observe("ratio_mask", stem, result[0, i])
        return result

    def inverse(spec, config, length):
        spectra.append(spec.detach().cpu())
        return istft(spec, config, length)

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(enter).remove)
        for stem, net in model.unets.items():
            if capture is not None:
                raw = capture[stem] = []
                for layer in net.encoder:
                    stack.callback(layer.register_forward_hook(collect(raw)).remove)
            if stage is not None and stem in values:
                layer = net.output if stage == "logits" else net.decoder_norm[stage]
                stack.callback(layer.register_forward_hook(substitute(values[stem])).remove)
            if observe is not None:
                stack.callback(net.output.register_forward_hook(head_hook(stem)).remove)
        if observe is not None:
            stack.enter_context(patch.object(torch.Tensor, "softmax", softmax))
        if masks is not None or observe is not None:
            stack.enter_context(patch.object(audio, "ratio_masks", ratio))
        if spectra is not None:
            stack.enter_context(patch.object(audio, "istft", inverse))
        out = audio.separate(model, waveform, wide_fft=True)
    if index < WINDOW:
        raise ValueError("Target model window was never reached")
    return {stem: value.numpy() for stem, value in out.items()}


def decoder_states(oracle, config, captures):
    """Run TF's six decoder blocks and head on the identical native encoder skips."""
    states = [{} for _ in range(6)]
    logits = {}
    for i, stem in enumerate(config.instruments):
        skips, head = graph_boundary(oracle.graph, i)
        raw = captures[stem]
        if len(raw) != len(skips):
            raise ValueError("Incomplete encoder capture")
        feed = {oracle.builder.spectrogram_feature: captures["magnitude"], **dict(zip(skips, raw))}
        nodes = [
            oracle.graph.get_tensor_by_name(
                "pretrained/" + layer_name("batch_normalization", i * 12 + 6 + k) + "/cond/Merge:0"
            )
            for k in range(6)
        ]
        *outputs, logits[stem] = oracle.session.run([*nodes, head], feed)
        for stage, node, value in zip(states, nodes, outputs):
            if not np.array_equal(oracle.session.run(head, {**feed, node: value}), logits[stem]):
                raise ValueError("Official decoder self-refeed failed")
            stage[stem] = value
    return states, logits


@torch.inference_mode()
def study(oracle, model, waveform, case, targets, device):
    config = model.config
    stems = config.instruments
    reference = oracle.separate(waveform)
    hashes = {s: pcm_hash(reference[s]) for s in stems}
    capture = {}
    baseline = window_pass(model, waveform, capture=capture)
    baseline_hashes = {s: pcm_hash(baseline[s]) for s in stems}
    matches = {
        "reference": hashes == case["reference_sha256"],
        "full_cli": baseline_hashes == case["output_pcm_sha256"]["full"],
    }
    if device == "cuda" and not all(matches.values()):
        raise ValueError("CUDA baseline or TF reference differs from the measured FFT64 CLI")
    rows, previous = score(reference, baseline, targets, None)
    arms = {"native": rows}
    if device == "cuda" and rows["bass"]["target_failed"] != len(targets):
        raise ValueError("CUDA baseline lost frozen failures")

    def record(name, out):
        nonlocal previous
        arms[name], previous = score(reference, out, targets, previous)

    states, logits = decoder_states(oracle, config, capture)
    for k, values in enumerate(states):
        record(f"tf_through_decoder_{k + 1}", window_pass(model, waveform, stage=k, values=values))
    record("tf_through_logits", window_pass(model, waveform, stage="logits", values=logits))

    # Use the native magnitude and actual FFT64 carrier from the full waveform on the same grid.
    lo, hi = WINDOW * config.segment_frames, (WINDOW + 1) * config.segment_frames
    first_frame = int(targets.min()) // config.hop_length + 1
    last_frame = (int(targets.max()) + config.n_fft) // config.hop_length
    if not lo <= first_frame <= last_frame < hi:
        raise ValueError("Selected samples depend on frames outside the target window")
    carrier = audio.stft(waveform.to(device), config, inference=True, wide_fft=True)
    feed = {
        oracle.builder.spectrogram_feature: capture["magnitude"],
        oracle.graph.get_tensor_by_name("pretrained/stack:0"): np.stack(
            [logits[s] for s in stems], -1
        ),
        oracle.builder.stft_feature: carrier[:, lo:hi].cpu().numpy().transpose(1, 2, 0),
    }
    ratios = tf_layout(oracle.session.run(oracle.builder.masks, feed), stems).unsqueeze(0)
    spectra = []
    record("tf_through_masks", window_pass(model, waveform, masks=ratios, spectra=spectra))
    masked = spectra.pop()
    record("tf_inverse", reconstruct(oracle, config, waveform, masked, "tf"))

    # Positive control: restore official spectra only in window 2. All contributing frames
    # for the 199 anchors are inside it. Surrounding windows keep the preceding arm's values.
    official = oracle.session.run(
        oracle.builder.masked_stfts, {oracle.waveform: waveform.numpy().T}
    )
    masked[:, :, lo:hi] = tf_layout(official, stems)[:, :, lo:hi]
    restored = reconstruct(oracle, config, waveform, masked, "tf")
    if pcm_hash(restored["bass"][0, targets]) != pcm_hash(reference["bass"][0, targets]):
        raise ValueError("Official target-window reconstruction did not restore reference samples")
    record("official_target_window", restored)
    return {
        "matches_historical_pcm": matches,
        "reference_sha256": hashes,
        "native_full_sha256": baseline_hashes,
        "contributing_stft_frames": [first_frame, last_frame],
        "arms": arms,
    }


def load_calibration(weights, upstream_root, device):
    archive, _, targets = frozen_case()
    pins = json.loads((ROOT / "scripts/five_stem_source.json").read_text())
    tf_files = json.loads(
        (ROOT / "docs/results/five-stem-20261102/5stems-strict-final.json").read_text()
    )["tf_checkpoint_files"]
    checkpoint = weights / "5stems.pt"
    prefix = weights / "5stems/model"
    source = upstream_root / "audio_example.mp3"
    upstream = subprocess.check_output(
        ["git", "-C", upstream_root, "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        digest(checkpoint) != archive["checkpoint_sha256"]
        or upstream != pins["upstream_commit"]
        or digest(source) != pins["audio_sha256"]
        or any(digest(Path(str(prefix) + suffix)) != h for suffix, h in tf_files.items())
    ):
        raise ValueError("Frozen source or checkpoint changed")
    model = load_model(checkpoint, device)
    if device == "cpu":
        torch.set_num_threads(2)
    cases = audio_cases(audio.read_audio(source, model.config.sample_rate), model.config, True)
    if set(cases) != set(archive["calibration"]) or any(
        pcm_hash(w.numpy()) != archive["calibration"][name]["input_pcm_sha256"]
        for name, w in cases.items()
    ):
        raise ValueError("Decoded fixture changed")
    return archive, targets, model, cases, prefix, upstream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Disable oneDNN before starting the TF CPU reference")
    archive, targets, model, cases, prefix, upstream = load_calibration(
        args.weights, args.upstream_root, args.device
    )
    waveform = cases["music_multiwindow"]
    case = archive["calibration"]["music_multiwindow"]
    oracle = OfficialGraph(prefix, model.config.instruments, args.upstream_root)
    try:
        with _cuda_precision() if args.device == "cuda" else nullcontext():
            result = study(oracle, model, waveform, case, targets, args.device)
    finally:
        oracle.close()
    result.update(
        device=args.device,
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        baseline_run=46253940046,
        evidence_sha256=RAW_SHA,
        input_pcm_sha256=case["input_pcm_sha256"],
        checkpoint_sha256=archive["checkpoint_sha256"],
        target_left_bass_samples=targets.tolist(),
        sample_rate=model.config.sample_rate,
        window_index=WINDOW,
        torch_version=str(torch.__version__),
        tensorflow_version=tf.__version__,
        gpu_name=torch.cuda.get_device_name() if args.device == "cuda" else None,
    )
    result.update(
        release_eligible=False,
        arm_order=list(result["arms"]),
        matches_historical_cuda_baseline=args.device == "cuda"
        and all(result["matches_historical_pcm"].values()),
        study_script_sha256=digest(Path(__file__)),
        upstream_commit=upstream,
        atol=ATOL,
        rtol=RTOL,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
