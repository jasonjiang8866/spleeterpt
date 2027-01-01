"""Diagnostic precision arms for the five-stem calibration, outside the production CLI."""

from copy import deepcopy

import torch
from torch import nn

from spleeterpt.config import ModelConfig

POLICIES = ("fft64", "d6_piano_drums", "all_tail")
STUDY = "five-stem-cuda-precision-v3"
# Hold analysis and model context fixed while crossing synthesis batch and overlap order.
OVERLAP_ADD = {
    "bounded": "tail",
    "bounded_frames": "frames",
    "padded": "tail",
    "padded_frames": "frames",
}
SYNTHESIS_FFT_BATCH_POLICY = {
    "bounded": "native",
    "bounded_frames": "native",
    "padded": "pad-long-tail",
    "padded_frames": "pad-long-tail",
}
MODES = ("full", *OVERLAP_ADD)


def boundaries(length):
    """Half-open overlap intervals in the unpadded five-stem output."""
    config = ModelConfig.preset(5)
    hop, width = config.hop_length, config.n_fft
    stride = config.segment_frames * hop
    return [
        (origin - width, min(origin - hop, length))
        for origin in range(stride, length + width, stride)
    ]


def _widen(_module, args, kwargs):
    return args, {**kwargs, "wide": True}


class FiveStemPrecision(nn.Module):
    """Use the native U-Nets and masks with a fixed precision choice on every frame.

    Pass this probe to separate or separate_file with wide_fft=True, inside
    cli._cuda_precision() for CUDA. The analysis FFT happens outside the model.
    """

    def __init__(self, model, policy):
        super().__init__()
        if policy not in POLICIES:
            raise ValueError(f"Unknown five-stem precision policy: {policy}")
        self.config = model.config
        if (
            self.config.instruments != ModelConfig.preset(5).instruments
            or self.config.mask_activation != "softmax"
        ):
            raise ValueError("Expected the five-stem softmax network")
        if any(p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("Expected FP32 parameters")

        # Share checkpoint tensors, but isolate per-arm hooks and evaluation state.
        # The original network can still be used for the baseline after a failed run.
        self.model = deepcopy(model, {id(p): p for p in model.parameters()})
        self.eval()
        self._all_tail = policy == "all_tail"
        if policy == "d6_piano_drums":
            for stem, net in self.model.unets.items():
                net.decoder[-1].register_forward_pre_hook(_widen, with_kwargs=True)
                if stem in ("piano", "drums"):
                    net.output.register_forward_pre_hook(_widen, with_kwargs=True)

    @torch.inference_mode()
    def forward(self, magnitude):
        if self.training:
            raise RuntimeError("Five-stem precision probes are inference-only")
        if self._all_tail:
            return self.model(magnitude, wide=True)
        return self.model(magnitude)
