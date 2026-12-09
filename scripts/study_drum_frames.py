"""Partition one official drum-logit substitution by time frame in the frozen repeated mix."""

import numpy as np
import torch
from diagnose_numerics import nhwc
from drum_frames_result import FRAMES, NAMES, control, support
from parity_metrics import ATOL, RTOL
from study_bass_window import WINDOW, graph_boundary, window_pass
from study_early_decoder import widen
from verify_cuda_cli import pcm_hash


def split_logits(native, official, window_start):
    if native.shape != official.shape or native.ndim != 4:
        raise ValueError("Mismatched drum logit tensors")
    lo, hi = FRAMES[0] - window_start, FRAMES[-1] + 1 - window_start
    if not 0 <= lo < hi <= native.shape[1]:
        raise ValueError("Target frames outside decoder window")
    four, rest = native.copy(), official.copy()
    four[:, lo:hi] = official[:, lo:hi]
    rest[:, lo:hi] = native[:, lo:hi]
    return four, rest


@torch.inference_mode()
def measure(oracle, model, waveform, device):
    config = model.config
    history = control(device)
    targets = history["target_samples"]
    reference = oracle.separate(waveform)
    hashes = {s: pcm_hash(v) for s, v in reference.items()}
    capture, native, outputs = {}, {}, {}

    def observe(stage, stem, value):
        if (stage, stem) == ("logits", "drums"):
            native["logits"] = nhwc(value.unsqueeze(0).cpu()).copy()

    with widen(model, (0, 1)):
        outputs["candidate"] = window_pass(model, waveform, capture=capture, observe=observe)
        skips, head = graph_boundary(oracle.graph, config.instruments.index("drums"))
        feed = dict(zip(skips, capture["drums"], strict=True))
        feed[oracle.builder.spectrogram_feature] = capture["magnitude"]
        official = oracle.session.run(head, feed)
        four, rest = split_logits(native["logits"], official, WINDOW * config.segment_frames)
        for name, value in zip(NAMES[1:], (official, four, rest), strict=True):
            outputs[name] = window_pass(model, waveform, stage="logits", values={"drums": value})
    union, interior = support(config.hop_length, config.n_fft)
    arms = {
        n: {"pcm_sha256": {}, "failed": {}, "target_output": v["drums"][0, targets].tolist()}
        for n, v in outputs.items()
    }
    trace = {}
    for stem, ref in reference.items():
        if not np.isfinite(ref).all():
            raise ValueError("Non-finite reference")
        values = [outputs[n][stem] for n in NAMES]
        base, whole, four, rest = values
        for zone, a, b in (
            (slice(0, union[0]), four, base),
            (slice(union[1], None), four, base),
            (slice(0, union[0]), rest, whole),
            (slice(union[1], None), rest, whole),
            (slice(*interior), four, whole),
            (slice(*interior), rest, base),
        ):
            if not np.array_equal(a[:, zone], b[:, zone]):
                raise ValueError(f"Nonlocal {stem} waveform change")
        ref64 = ref.astype(np.float64)
        threshold = ATOL + RTOL * np.abs(ref64)
        any_failed = np.zeros(ref.shape, dtype=bool)
        for n, value in zip(NAMES, values, strict=True):
            if value.shape != ref.shape or not np.isfinite(value).all():
                raise ValueError("Invalid intervention waveform")
            failed = np.abs(value - ref64) > threshold
            any_failed |= failed
            arms[n]["failed"][stem] = int(failed.sum())
            arms[n]["pcm_sha256"][stem] = pcm_hash(value)
        channel, sample = np.nonzero(any_failed)
        trace[stem] = {
            "channel": channel.tolist(),
            "sample": sample.tolist(),
            "reference": ref[channel, sample].tolist(),
            "output": {n: outputs[n][stem][channel, sample].tolist() for n in NAMES},
        }
    replay = hashes == history["reference_sha256"] and all(
        arms[n]["pcm_sha256"] == history["arms"][old]["pcm_sha256"]
        for n, old in (("candidate", "candidate"), ("whole", "tf_drums"))
    )
    if device == "cuda" and not replay:
        raise ValueError("Blackwell whole-window controls differ")
    return {
        "arms": arms,
        "reference_sha256": hashes,
        "input_pcm_sha256": pcm_hash(waveform.numpy()),
        "verified_support": [list(union), list(interior)],
        "target_samples": targets,
        "target_reference": reference["drums"][0, targets].tolist(),
        "trace": trace,
        "historical_pcm_match": replay,
    }
