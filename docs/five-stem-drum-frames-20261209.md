# Which frames produce the drum correction and the bass regressions?

In the [Blackwell whole-window study](five-stem-drum-logits-20261207.md#blackwell-mig-24-gb), substituting the official drum logits corrected 52 drum samples and introduced 221 bass failures. This experiment partitions that same substitution into frames 562–565 and the other 508 frames in model window 1. Both channels and every frequency bin of the drum head participate. All indices are zero-based. The four runs share the widened decoder, frozen native encoder outputs, official weights, FFT64 input and repeated-mix waveform.

The four frames can affect samples 571393–578559 inclusive under the production Hann overlap-add. Samples 574464–575488 depend exclusively on these four frames. This interval contains all 52 targets. For each stem the worker checks exact waveform equality outside the first range and inside the second. It retains every stereo coordinate that fails in any arm, including its reference and four outputs. The recovery audit uses the original sample tolerance to reconstruct failure sets and attribute every newly failing whole-window coordinate to one or both partitions, or to their combined effect.

## AMD CPU

| TF drum logits replaced | Target failures / 52 | Peak target error / tolerance | Drum failures | Bass failures | Piano failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0 | 0.5933 | 981 | 419 | 0 |
| Whole window | 0 | 0.1798 | 903 | 364 | 1 |
| Frames 562–565 | 0 | 0.1798 | 981 | 419 | 0 |
| Other 508 frames | 0 | 0.5933 | 903 | 364 | 1 |

On the AMD EPYC 9V74, the 52 coordinates already pass before substitution. The four-frame arm reproduces the whole-window output at every anchor. The complementary arm reproduces the widened baseline there. The complementary arm alone accounts for the whole-window reduction of 55 bass failures. Vocals and other pass throughout. Two fresh processes reproduced all five reference hashes, every arm's output hashes, and all paired sample values.

[Raw CPU trace](results/drum-frames-20261209/amd-cpu.json.gz) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/fffaa98fba7d720b96878f8e634f4151c516b288)

## Reproduction

Use the pinned weights and upstream checkout from the [previous study](five-stem-drum-logits-20261207.md#reproduction).

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_drum_logits.py --frame-scope --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output drum-frames.json
```

The manual Blackwell workflow uses CLI acceptance, FFT study, and the profile `fft64-drum-frames`. Recovery checks the candidate and whole-window hashes against the archived Blackwell experiment and the reference against the current production CLI. The public five-stem release continues to use the full calibration and holdout gates.
