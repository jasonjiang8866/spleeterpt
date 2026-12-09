"""Cross TF drum and non-drum logits on the frozen encoder outputs of window two."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from parity_metrics import ATOL, RTOL
from study_audio_cross import tf_layout
from study_bass_window import ROOT, WINDOW, graph_boundary, load_calibration, score, window_pass
from study_early_decoder import widen
from verify_audio_parity import OfficialGraph
from verify_cuda_cli import pcm_hash

from spleeterpt import audio
from spleeterpt.cli import _cuda_precision
from spleeterpt.pretrained import digest

sys.path.insert(0, str(ROOT / "runpod"))
from drum_logits_result import ARM_NAMES, FRAMES, historical_case, target_indices


@torch.inference_mode()
def measure(oracle, model, waveform, device):
    config = model.config
    stems = config.instruments
    history = historical_case("cuda")
    samples = target_indices(history)
    reference = oracle.separate(waveform)
    reference_hash = {s: pcm_hash(reference[s]) for s in stems}
    lo = WINDOW * config.segment_frames
    hi = lo + config.segment_frames
    start = lo * config.hop_length - config.n_fft
    end = (hi - 1) * config.hop_length
    seen, capture, arms = {}, {}, {}

    def observe(stage, stem, value):
        frames = value[0, FRAMES[0] - lo : FRAMES[-1] - lo + 1]
        seen[stage, stem] = frames.detach().cpu().numpy().copy()

    def run(**kwargs):
        seen.clear()
        return window_pass(model, waveform, observe=observe, **kwargs)

    def record(output, baseline, baseline_stages, failures):
        rows, current = score(reference, output, [], failures)
        for row in rows.values():
            row.pop("target_failed", None)
            row.pop("target_signed_error_over_tolerance", None)
        ref = reference["drums"][0, samples].astype(np.float64)
        points = output["drums"][0, samples].astype(np.float64)
        for s in stems:
            if not (
                np.array_equal(output[s][:, :start], baseline[s][:, :start])
                and np.array_equal(output[s][:, end:], baseline[s][:, end:])
            ):
                raise ValueError("Waveform changed outside the selected window support")
        stages = {}
        for stage in ("logits", "softmax", "ratio_mask"):
            stages[stage] = {}
            for s in stems:
                value = seen[stage, s]
                if not np.isfinite(value).all():
                    raise ValueError("Invalid observed stage")
                delta = value.astype(np.float64) - baseline_stages[stage, s]
                stages[stage][s] = {
                    "sha256": pcm_hash(value),
                    "changed_bins": int(np.count_nonzero(delta)),
                    "max_abs_delta": float(np.abs(delta).max()),
                }
        return {
            "stems": rows,
            "pcm_sha256": {s: pcm_hash(output[s]) for s in stems},
            "target_output": points.tolist(),
            "target_signed_ratio": ((points - ref) / (ATOL + RTOL * abs(ref))).tolist(),
            "outside_window_identical": True,
            "left_frame_bins_vs_candidate": stages,
        }, current

    with widen(model, (0, 1)):
        baseline = run(capture=capture)
        base_stages = seen.copy()
        arms["candidate"], failures = record(baseline, baseline, base_stages, None)
        historical = historical_case(device)
        matches = (
            historical["reference_sha256"] == reference_hash
            and historical["modes"]["full"]["arms"]["all_stems"]["pcm_sha256"]
            == arms["candidate"]["pcm_sha256"]
        )
        if device == "cuda" and not matches:
            raise ValueError("Blackwell candidate or TF reference failed to replay")
        logits = {}
        for i, s in enumerate(stems):
            skips, head = graph_boundary(oracle.graph, i)
            feed = dict(zip(skips, capture[s], strict=True))
            feed[oracle.builder.spectrogram_feature] = capture["magnitude"]
            logits[s] = oracle.session.run(head, feed)
        carrier = audio.stft(waveform.to(device), config, inference=True, wide_fft=True)
        feed = {
            oracle.builder.spectrogram_feature: capture["magnitude"],
            oracle.graph.get_tensor_by_name("pretrained/stack:0"): np.stack(
                [logits[s] for s in stems], -1
            ),
            oracle.builder.stft_feature: carrier[:, lo:hi].cpu().numpy().transpose(1, 2, 0),
        }
        tf_masks = tf_layout(oracle.session.run(oracle.builder.masks, feed), stems).unsqueeze(0)
        for name, scope in (
            ("tf_drums", {"drums"}),
            ("tf_non_drums", set(stems) - {"drums"}),
            ("tf_all", stems),
            ("tf_all_masks", stems),
        ):
            output = run(
                stage="logits",
                values={s: logits[s] for s in scope},
                masks=tf_masks if name == "tf_all_masks" else None,
            )
            for s in stems:
                expected = (
                    logits[s][0, FRAMES[0] - lo : FRAMES[-1] - lo + 1, :, 0]
                    if s in scope
                    else base_stages["logits", s]
                )
                if not np.array_equal(seen["logits", s], expected):
                    raise ValueError("Observed effective logits disagree with the requested scope")
            arms[name], _ = record(output, baseline, base_stages, failures)
    if tuple(arms) != ARM_NAMES:
        raise ValueError("Incomplete intervention set")
    return {
        "target_samples": samples,
        "target_reference": reference["drums"][0, samples].tolist(),
        "reference_sha256": reference_hash,
        "input_pcm_sha256": pcm_hash(waveform.numpy()),
        "historical_pcm_match": matches,
        "arms": arms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--frame-scope",
        action="store_true",
        help="Partition the drum-only intervention by synthesis frame",
    )
    args = parser.parse_args()
    study_fn = measure
    if args.frame_scope:
        from study_drum_frames import measure as measure_frames

        study_fn = measure_frames
    if os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Disable oneDNN for the TF reference")
    archive, _, model, cases, prefix, upstream = load_calibration(
        args.weights, args.upstream_root, args.device
    )
    oracle = OfficialGraph(prefix, model.config.instruments, args.upstream_root)
    try:
        with _cuda_precision() if args.device == "cuda" else nullcontext():
            result = study_fn(oracle, model, cases["music_multiwindow"], args.device)
    finally:
        oracle.close()
    result.update(
        study_kind="drum-frame-scope" if args.frame_scope else "drum-logits",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        script_sha256=digest(Path(__file__)),
        device=args.device,
        gpu_name=torch.cuda.get_device_name() if args.device == "cuda" else None,
        torch_version=str(torch.__version__),
        tensorflow_version=tf.__version__,
        checkpoint_sha256=archive["checkpoint_sha256"],
        upstream_commit=upstream,
        reference_run=47676446695 if args.frame_scope else 47673290313,
        frames=list(FRAMES),
        window=WINDOW,
        channel=0,
        atol=ATOL,
        rtol=RTOL,
        release_eligible=False,
    )
    if args.frame_scope:
        result["frame_script_sha256"] = digest(Path(__file__).with_name("study_drum_frames.py"))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
