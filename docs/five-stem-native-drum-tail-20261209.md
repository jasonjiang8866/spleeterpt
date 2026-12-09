# Can native drum decoder precision reproduce the four-frame correction?

The [four-frame Blackwell intervention](five-stem-drum-frames-20261209.md#blackwell-mig-24-gb) corrected 52 drum coordinates by substituting official TensorFlow logits. This experiment uses native PyTorch throughout inference. In every model window, all five stems use FP64 transpose convolutions in decoder blocks 1 and 2. Two additional independent switches widen the drum branch's block 6 transpose convolution and its output convolution. Each widened operation returns FP32 before the following operation. All arms use FFT64.

The score covers every stereo sample in five calibration inputs, five stems, and both full-file and bounded execution. Each output passes when all samples meet `abs(candidate - reference) <= 1e-5 + 1e-4 * abs(reference)`. Fixed and introduced counts compare exactly matched stem, channel and sample coordinates to the early-only arm. The worker verifies per-stem PCM hashes and every failed coordinate locally. It also compares paired reference/output values at 52 drum targets, 20 other drum failures and 221 bass regression coordinates frozen from the earlier Blackwell experiment. Those coordinates only enter scoring. The exported report contains aggregate counts, peak ratios and a reference digest. The independent production CLI measurement controls access to the TRIOS holdout.

## AMD CPU

Both execution modes produced the counts below. Two separate processes reproduced all case records, including hashes, sample coordinates and probe values. Reference and early-only waveform hashes also matched the previously archived AMD controls for all five inputs.

| Additional drum operation in FP64 | Passing outputs / 25 | Failed stereo samples | Fixed | Introduced | Failed drum targets / 52 | Failed bass probes / 221 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 20 | 2,900 | 0 | 0 | 0 | 0 |
| Block 6 | 19 | 1,529 | 2,155 | 784 | 0 | 0 |
| Output convolution | 20 | 2,783 | 694 | 577 | 0 | 110 |
| Both | 19 | 794 | 2,590 | 484 | 0 | 0 |

With both operations widened, total failed coordinates fell by 2,106 while the repeated mix acquired a piano failure. The 52 drum targets passed under every CPU arm, so this CPU run cannot establish a repair of the previously failing Blackwell drums. These four experimental arms have a different decoder configuration from the public CLI.

[CPU aggregate metrics](results/native-drum-tail-20261209/amd-cpu-summary.json) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/bde7178a858094e650a061e3223932aa5ea00bc1)

## Reproduction

Use the pinned [weights and upstream checkout](five-stem-drum-logits-20261207.md#reproduction). For the paid manual workflow select FFT study, CLI acceptance and `fft64-drum-tail`. The native screen requires a Blackwell MIG 24 GB.

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_native_drum_tail.py --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output native-drum-tail.json

python -m unittest discover -s runpod -p 'test_native_drum_tail_result.py'
```
