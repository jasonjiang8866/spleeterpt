# Drum logits in the second five-stem model window

The Blackwell experiment follows 52 left-channel samples in the repeated music fixture. All 52 failed when the first two decoder convolutions were widened in every U-Net. They share synthesis frames 562–565. The AMD CPU replays the same five widened output waveforms as its previous run, but all 52 coordinates already pass on AMD. [Frozen coordinates and previous experiment](five-stem-drum-scope-20261207.md).

Each arm runs the full repeated mix with the widened decoder. In window index 1, the official TensorFlow decoder receives the six native encoder tensors for each stem and the same input magnitude. The experiment replaces selected U-Net outputs just before the five-stem softmax. It observes the actual logits, softmax probabilities and final ratio masks in the four left-channel frames, scores every sample of all five waveforms against the official graph, and verifies bitwise identity outside the window's synthesis support. A fifth arm uses the official graph's masks on the same five substituted logits, magnitude and FFT64 carrier.

## AMD EPYC 9V74

| Window intervention | Target failures / 52 | Peak target error / tolerance | Entire mix drum failures | Bass failures | Piano failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Widened candidate | 0 | 0.5933 | 981 | 419 | 0 |
| TF drum logits | 0 | 0.1798 | 903 | 364 | 1 |
| TF other four logits | 0 | 0.7462 | 1,022 | 823 | 14 |
| TF all five logits | 0 | 0.3246 | 903 | 364 | 0 |
| TF all five logits and ratio masks | 0 | 0.3248 | 903 | 364 | 0 |

Vocals and other passed throughout. Replacing only the other four logits left the drum logits bit-identical while changing the drum softmax by up to 4.35e-5 and the final drum ratio mask by up to 4.94e-5. The two CPU processes agreed on every waveform hash, signed target ratio, threshold transition and stage measurement. These are full-file calibration interventions. The published CPU CLI has a separate precision profile.

[Raw AMD CPU result](results/drum-logits-20261207/amd-cpu.json.gz) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/7449ae619d76823349af0fbb32810e8395943d1c)

## Reproduction

Prepare the pinned weights and upstream checkout as in the [early decoder protocol](five-stem-native-early-decoder-20261203.md#reproduction-and-evidence). Run from the repository root.

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_drum_logits.py --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output drum-logits.json
```

On the manual five-stem workflow, select FFT study, CLI acceptance and profile `fft64-drum-logits`. This requests the same FFT64 CLI validation and one additional Blackwell-only experiment. The recovery audit compares the candidate against the archived Blackwell waveforms and the 52 paired reference and output samples, then checks intervention scope and recomputes the signed errors.
