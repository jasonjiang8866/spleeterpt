"""Isolate inverse FFT batch size and overlap-add using seeded synthetic spectra.

No model, audio files or provider access. This diagnostic holds the full input and
output in memory. It does not measure streaming memory or model accuracy.
"""

import argparse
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
def run(samples, device):
    if samples <= 0:
        raise ValueError("Require positive length")
    width, hop, size = CONFIG.n_fft, CONFIG.hop_length, CONFIG.segment_frames
    count = math.ceil((samples + width) / hop)
    # Generate once on CPU, with real DC and Nyquist, then move to the test device.
    spec = torch.randn(
        (len(CONFIG.instruments), 2, count, width // 2 + 1),
        generator=torch.Generator().manual_seed(SEED),
        dtype=torch.complex64,
    )
    spec.imag[..., 0] = 0
    spec.imag[..., -1] = 0
    spec = spec.to(device)
    full = torch.fft.irfft(spec, n=width)
    window = torch.hann_window(width, dtype=full.dtype, device=device)
    reference = _fold((full * window).flatten(0, 1).transpose(1, 2), hop)
    reference = reference[:, width : width + samples] * (2.0 / 3.0)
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
        windowed = frames * window
        results[label] = {
            "inverse_changes": sum(before),
            "inverse_by_block": before,
            **{
                mode: changes(reference, synthesize(windowed, samples, mode), intervals)
                for mode in ("tail", "frames")
            },
        }
        del windowed, frames
    return {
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
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads(Path(__file__).with_name("five_stem_reference.json").read_text())
    length = manifest["cases"]["music_multiwindow"]["samples"]
    print(json.dumps(run(length, args.device), indent=2, allow_nan=False))
