"""Isolate overlap-add rounding on seeded FP32 noise. No model, file or GPU access."""

import json

import torch
import torch.nn.functional as F

from spleeterpt.config import ModelConfig
from spleeterpt.streaming import _synthesize

CONFIG = ModelConfig.preset(5)
CHANNELS = 2 * len(CONFIG.instruments)
WIDTH, HOP, STEP = CONFIG.n_fft, CONFIG.hop_length, CONFIG.segment_frames
SEED = 20261228


def noise(count):
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    x = torch.randn(CHANNELS, count, WIDTH, generator=rng, dtype=torch.float32)
    return x.mul_(torch.hann_window(WIDTH)).transpose(1, 2)


def compare(count):
    """Compare every emitted scalar before trimming/gain, including both stereo channels."""
    frames = noise(count)
    target = F.fold(
        frames,
        output_size=(1, (count - 1) * HOP + WIDTH),
        kernel_size=(1, WIDTH),
        stride=(1, HOP),
    ).flatten(1)
    row = {"columns": count, "scalars": CHANNELS * count * HOP}
    for mode in ("tail", "frames"):
        carry = None
        changed = 0
        for start in range(0, count, STEP):
            chunk = frames[..., start : start + STEP]
            size = chunk.shape[-1] * HOP
            last = start + chunk.shape[-1] == count
            block, carry = _synthesize(chunk, HOP, carry, mode, last=last)
            expected = target[:, start * HOP : start * HOP + size]
            diff = block[:, :size].view(torch.int32) != expected.view(torch.int32)
            if diff[:, WIDTH - HOP if start else 0 :].any():
                raise RuntimeError("Differences outside a join")
            changed += int(diff.sum())
            del block
        row[mode] = changed
    if row["frames"]:
        raise RuntimeError("Frame replay departed from the single CPU fold")
    return row


def retained_storage(blocks):
    """Repeat one block, discard outputs and record only the live carry storage."""
    chunk = noise(STEP)
    row = {"blocks": blocks}
    for mode in ("tail", "frames"):
        carry = None
        sizes = set()
        for i in range(blocks):
            block, carry = _synthesize(chunk, HOP, carry, mode, last=i == blocks - 1)
            del block
            if carry is not None:
                sizes.add(carry.untyped_storage().nbytes())
        if carry is not None or len(sizes) != 1:
            raise RuntimeError("Unexpected carry lifetime or allocation")
        row[mode] = sizes.pop()
    return row


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    counts = [STEP, STEP + 1, STEP + 2, STEP + 3, STEP + 28, 2 * STEP, 3 * STEP + 1]
    report = {
        "input": "synthetic Hann-windowed FP32 noise",
        "seed": SEED,
        "torch": str(torch.__version__),
        "columns_per_block": STEP,
        "channels": CHANNELS,
        "width": WIDTH,
        "hop": HOP,
        "changed_scalars": [compare(n) for n in counts],
        "carry_bytes": [retained_storage(n) for n in (2, 6, 51)],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
