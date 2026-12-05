# Native five-stem early decoder precision on Intel

On an Intel Xeon Platinum 8573C, computing the first two transposed convolutions together in FP64 brought the repeated mix's piano stem inside the official TensorFlow waveform tolerance. Five stem/fixture comparisons still failed. A subsequent [Blackwell MIG run](five-stem-native-early-decoder-blackwell-20261205.md) verified all four variants on the GPU where the original bass discrepancy was observed.

## Four variants on five calibration inputs

All variants use the same converted official weights and FP64 analysis FFT. The baseline uses the usual FP32 network. Each intervention calls the existing FP64 transposed convolution in block 1, block 2 or both, in every window of all five U-Nets. The kernel takes FP64 inputs, weights and bias, then crops and converts its output to contiguous FP32. Batch normalization, activations, skips, output convolution and synthesis follow the baseline path. This screen uses the native full-file and bounded inference functions. The public CPU precision CLI has a different configuration and its previously measured 25/25 result is documented separately.

The five inputs were the original mix, repeated multi-window mix, short mix, silence and boundary impulses. Each stem was compared with the pinned official TensorFlow CPU graph on the same host. A comparison passed only when every channel sample met the existing tolerance of `1e-5 + 1e-4 * abs(reference)`. The table gives counts **per inference mode**. Full-file and bounded had identical counts throughout. Their PCM hashes differed on the repeated mix.

| FP64 decoder convolutions | Passed / 25 | Failed channel samples | Original mix | Repeated mix | Failed / 199 frozen bass positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 19 | 3,314 | 1,520 | 1,794 | 0 |
| Block 1 | 19 | 3,045 | 1,499 | 1,546 | 125 |
| Block 2 | 19 | 3,259 | 1,432 | 1,827 | 119 |
| Both | 20 | 2,821 | 1,424 | 1,397 | 0 |

The other three inputs passed every comparison across all variants. Widening both blocks removed 569 failures present in the Intel baseline and introduced 76 elsewhere across the two music inputs, a net reduction of 493 channel samples. On the repeated mix alone, it fixed 459 and introduced 62. Its 1,397 remaining failures were in drums (741) and bass (656). On the original mix, piano (11), drums (664) and bass (749) still failed.

## What the frozen locations tell us

The 199 left-bass coordinates were frozen from the previous Blackwell FFT64 CLI run. All 199 passed on this Intel baseline and when widening both blocks. Widening either block alone caused 125 or 119 to cross the threshold. An Intel improvement in the five-input score cannot establish that widening both will fix Blackwell's existing failures. The GPU screen therefore retains all four variants, checks its original full-file and bounded PCM hashes and compares gains and regressions both inside and outside those coordinates.

The Blackwell run reproduced its 23/25 baseline and all 199 original failures. Five-stem release and the CUDA holdout remain gated on calibration.

## Reproduction and evidence

The measured source was `abdc99bb78db9e519d7e11f1c0cdf87c7092418f`, using PyTorch 2.8.0+cpu, TensorFlow 2.18.1 and two PyTorch CPU threads. Across two fresh processes on the same host, all input, reference and candidate PCM hashes, all signed target errors and all threshold transitions reproduced exactly. The script verifies the source audio, TensorFlow checkpoint files, converted checkpoint and decoded PCM for every input.

```bash
uv sync --locked --group dev --group release
git clone https://github.com/deezer/spleeter.git /tmp/upstream
git -C /tmp/upstream checkout c8854001ac8acad34a9bc2bd15f28475541828b1
uv run --no-sync python scripts/prepare_five_stem.py --work /tmp/weights
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_early_decoder.py --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output intel.json
```

[Raw Intel results with per-stem hashes, signed errors and paired transitions](results/native-early-decoder-20261203/intel.json.gz) ·
[Frozen Blackwell CLI and sample locations](five-stem-cuda-multiwindow-20261129.md) ·
[Blackwell TensorFlow substitution study](https://github.com/jasonjiang8866/spleeterpt/pull/67) ·
[Public CPU precision CLI results](five-stem-native-cpu-20261119.md)
