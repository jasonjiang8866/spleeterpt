"""CPU-only replay of all Hann contributions to the five-frame intervention region."""

import torch
from study_frame_logits import CONFIG, FIRST, FRAMES, LAST, PAIR, STEMS, SUPPORT, audio, identical


class LocalSynthesis:
    """Keep 12 synthesis frames, including every neighbor of the five targeted rows.

    The inclusive left edge starts with a Hann zero. Check that sample directly.
    Samples outside the window are preserved by construction. The same output
    buffers are reused across calls, so score them before the next invocation.
    """

    def __init__(self, replay):
        hop, fft = CONFIG.hop_length, CONFIG.n_fft
        if fft % hop or replay.native.device.type != "cpu":
            raise ValueError("Expected CPU and an integral overlap")
        self.start = FIRST - fft // hop
        stop = LAST + fft // hop
        self.offset = self.start * hop
        self.length = LAST * hop - self.offset
        if (self.offset + 1, self.offset + self.length) != SUPPORT:
            raise ValueError("Unexpected analysis alignment")
        self.area = slice(self.offset, self.offset + self.length)
        self.spectrum = replay.spectrum[:, :, self.start : stop].contiguous()
        self.native = replay.native[:, :, :, FRAMES].contiguous()
        self.magnitude = replay.magnitude[:, :, FRAMES]
        self.chunk = replay.chunk[:, FRAMES]
        self.output = {s: replay.base[s].clone() for s in STEMS}
        self.original = torch.stack([replay.base[s][:, self.area] for s in STEMS])
        self.target = slice(FIRST - self.start, LAST - self.start + 1)
        if not identical(self.synthesize(self.spectrum).numpy(), self.original.numpy()):
            raise ValueError("Windowed synthesis differs from full synthesis")
        spec = self.edit({s: self.native[:, STEMS.index(s)] for s in PAIR})
        if not identical(
            torch.view_as_real(spec).numpy(), torch.view_as_real(self.spectrum).numpy()
        ):
            raise ValueError("Local masks changed the baseline")

    def synthesize(self, spectrum):
        return audio.istft(spectrum, CONFIG, self.length)

    def edit(self, changes):
        if not changes or not set(changes) <= set(PAIR):
            raise ValueError("Expected drum or bass edits")
        logits = self.native.clone()
        for s, v in changes.items():
            target = logits[:, STEMS.index(s)]
            if v.shape != target.shape or v.dtype != target.dtype or not torch.isfinite(v).all():
                raise ValueError("Invalid localized donor")
            target.copy_(v)
        estimates = logits.softmax(1) * self.magnitude.unsqueeze(1)
        spec = self.spectrum.clone()
        spec[:, :, self.target] = audio.ratio_masks(estimates, CONFIG)[0] * self.chunk.unsqueeze(0)
        return spec

    def render(self, changes):
        wave = self.synthesize(self.edit(changes))
        if not identical(wave[:, :, 0].numpy(), self.original[:, :, 0].numpy()):
            raise ValueError("Changed sample at zero of Hann window")
        for k, s in enumerate(STEMS):
            self.output[s][:, self.area].copy_(wave[k])
        return self.output
