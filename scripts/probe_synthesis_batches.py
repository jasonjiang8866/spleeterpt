"""Isolate inverse FFT batch size and overlap-add using seeded synthetic spectra.

No model, audio files or provider access. This diagnostic holds the full input and
output in memory. It does not measure streaming memory or model accuracy.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from five_stem_precision import boundaries
from torch.nn import functional as F

from spleeterpt.audio import istft
from spleeterpt.config import ModelConfig
from spleeterpt.streaming import _fold, _synthesize

CONFIG = ModelConfig.preset(5)
SEED = 20261229


def digest(tensor):
    return hashlib.sha256(memoryview(tensor.contiguous().cpu().numpy()).cast("B")).hexdigest()


def spectrum(count, portable):
    """Use exactly representable integer multiples for the portable dual-GPU fixture."""
    generator = torch.Generator().manual_seed(SEED)
    shape = (len(CONFIG.instruments), 2, count, CONFIG.n_fft // 2 + 1)
    if portable:
        pair = torch.randint(-(2**23), 2**23, (*shape, 2), generator=generator, dtype=torch.int32)
        spec = torch.view_as_complex(pair.float().mul_(2**-23))
    else:
        spec = torch.randn(shape, generator=generator, dtype=torch.complex64)
    spec.imag[..., 0] = 0
    spec.imag[..., -1] = 0
    return spec


def changes(a, b, intervals=()):
    """Count FP32 bit differences after the same crop, including signed zero."""
    if a.shape != b.shape or a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("Require paired FP32 tensors")
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Nonfinite synthesis")
    diff = a.view(torch.int32) != b.view(torch.int32)
    inside = sum(int(diff[..., i:j].sum()) for i, j in intervals)
    return {"at_joins": inside, "elsewhere": int(diff.sum()) - inside}


def block_inverse(spec, block_size, *, pad):
    """Repartition identical complex spectra. No padding can reach overlap-add."""
    parts = []
    for part in spec.split(block_size, dim=-2):
        length = part.shape[-2]
        if pad and length < block_size:
            part = F.pad(part, (0, 0, 0, block_size - length))
        frames = torch.fft.irfft(part.contiguous(), n=CONFIG.n_fft)
        parts.append(frames[..., :length, :])
    return torch.cat(parts, dim=-2)


def synthesize(windowed, samples, mode):
    width, hop, size = CONFIG.n_fft, CONFIG.hop_length, CONFIG.segment_frames
    parts = windowed.flatten(0, 1).transpose(1, 2).split(size, dim=-1)
    carry, emitted = None, []
    for i, frames in enumerate(parts):
        block, carry = _synthesize(frames, hop, carry, mode, last=i == len(parts) - 1)
        emitted.append(block[:, : frames.shape[-1] * hop])
    return torch.cat(emitted, dim=1)[:, width : width + samples] * (2.0 / 3.0)


@torch.inference_mode()
def run(samples, device, *, portable=False):
    if samples <= 0:
        raise ValueError("Require positive length")
    width, hop, size = CONFIG.n_fft, CONFIG.hop_length, CONFIG.segment_frames
    count = math.ceil((samples + width) / hop)
    # Generate once on CPU, with real DC and Nyquist, then move to the test device.
    spec = spectrum(count, portable)
    input_sha256 = digest(spec)
    spec = spec.to(device)
    full = torch.fft.irfft(spec, n=width)
    window = torch.hann_window(width, dtype=full.dtype, device=device)

    def fold_all(windowed):
        audio = _fold(windowed.flatten(0, 1).transpose(1, 2), hop)
        return audio[:, width : width + samples] * (2.0 / 3.0)

    full_windowed = full * window
    reference = fold_all(full_windowed)
    # Ensure the full control itself reproduces the production synthesis.
    if changes(reference, istft(spec, CONFIG, samples).flatten(0, 1))["elsewhere"]:
        raise ValueError("Full synthesis did not reproduce")
    intervals = boundaries(samples)
    results = {}
    for label in ("fixed", "native", "pad_last"):
        frames = full if label == "fixed" else block_inverse(spec, size, pad=label == "pad_last")
        before = [
            changes(a, b)["elsewhere"]
            for a, b in zip(full.split(size, dim=-2), frames.split(size, dim=-2), strict=True)
        ]
        windowed = full_windowed if label == "fixed" else frames * window
        own = reference if label == "fixed" else fold_all(windowed)
        results[label] = {
            "inverse_changes": sum(before),
            "inverse_by_block": before,
            "windowed_by_block": [
                changes(a, b)["elsewhere"]
                for a, b in zip(
                    full_windowed.split(size, dim=-2), windowed.split(size, dim=-2), strict=True
                )
            ],
            "refold": changes(reference, own, intervals),
        }
        for mode in ("tail", "frames"):
            output = synthesize(windowed, samples, mode)
            results[label][mode] = changes(reference, output, intervals)
            results[label][mode + "_vs_refold"] = changes(own, output, intervals)
        del windowed, frames
    if digest(spec) != input_sha256:
        raise ValueError("Spectrum changed during synthesis")
    return {
        "fixture": "uniform-q23" if portable else "gaussian",
        "input_sha256": input_sha256,
        "inverse_sha256": digest(full),
        "window_sha256": digest(window),
        "output_sha256": digest(reference),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "device": str(device),
        "seed": SEED,
        "samples": samples,
        "blocks": [min(size, count - start) for start in range(0, count, size)],
        "joins": intervals,
        "output_scalars": reference.numel(),
        "inverse_scalars": full.numel(),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--portable", action="store_true", help="Use the cross-host Q23 fixture")
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads(Path(__file__).with_name("five_stem_reference.json").read_text())
    length = manifest["cases"]["music_multiwindow"]["samples"]
    print(json.dumps(run(length, args.device, portable=args.portable), indent=2, allow_nan=False))
