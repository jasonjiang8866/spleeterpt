# Which layers change synthesis frame 200?

> [Follow-up with the original MP3 and frozen reference](five-stem-original-20261227.md). Both proxy choices regressed on the verified recording. This page preserves the earlier selection.

[Interactive Chinese report](results/frame-logits-20261227/spleeterpt-frame-grid-198-202.html) ·
[Measured aggregate data](results/frame-logits-20261227/grid.json.gz) ·
[Earlier intervention study](five-stem-frame-logits-20261227.md)

Two of the 15 all-frame policies met the unchanged waveform tolerance in
all eight related proxy scores. The smaller candidate uses FP64 in **four D6
transposed convolutions** (vocals, piano, drums, bass) and **one output
convolution** (piano), then returns to FP32. Its largest error-to-tolerance
ratio was 0.98486. Widening D6 in the remaining stem also passed, peaking at
0.99125. Retain the four-D6 option for the next exact-input replay and the
five-D6 option as a control. These are exploratory candidates with limited
headroom. The calibration recording and CUDA path still need verification.

## What was measured

This CPU experiment follows [PR 87](https://github.com/jasonjiang8866/spleeterpt/pull/87) at
`e7fbb3efaa15d7b55bd2b79564a73f978dcdaa4b`. All results below use **proxy inputs**.
We verified all 25 reference stems and the complete 61,713,720-byte frozen PCM from
[the paired run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/50434612841).
The five estimates from the first case were summed in FP64 and cast once to FP32.
The same excerpt was repeated and trimmed for the second case. These two fixtures
share their prefix. The separator only models 1,024 of 2,049 frequency bins.
Both input hashes differ from those in the frozen calibration. We recomputed
the TensorFlow reference from each proxy under each CPU setting.

The source manifest, frozen manifest and 2 November measurement agree on the historical
MP3 SHA-256. The original file was unavailable. Its digest was not recomputed here.
The exact-input mode checks the original MP3 bytes before decoding and checks both
decoded input hashes. It scores against the frozen TF outputs as well as the two
local references. It remains unmeasured.

The excerpt originates from Steven M Bryant's “Slow Motion Dream”, featuring CSoul,
Alex Beroza and Robert Siekawitch. See the
[upstream credit](https://github.com/deezer/spleeter/blob/c8854001ac8acad34a9bc2bd15f28475541828b1/README.md#note)
and [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The private calibration
processed the excerpt through decoding, repetition, separation and summation.
Only numerical summaries and fingerprints are included here.

### Frame × layer × stem

For each input and CPU setting we held the Torch FFT64 frontend and all unedited
logits fixed. Every donor sees the same native input at its intervention point.
We replaced just the requested **logits** of drums, bass or both in the first model
window, then recomputed the shared five-way softmax, ratio masks and Hann synthesis.
Each arm replaces both channels across all 1,024 learned bins. Explicitly count
unchanged donors. No waveform was spliced into an estimate.

- E1 to E6 replace one TF encoder block, including the raw skip and the forward
  activation where present. D1 to D6 replace one TF decoder block.
- D6_conv, D6_elu and D6_bn use the TF operator on the same unmodified Torch
  predecessor, followed by the native downstream computation. They isolate
  one operation at a time. Their effects cannot be summed to estimate D6.
- The TF output layer, decoder plus output layer, and complete stem network
  are context controls. The three native variants use FP64 in the last transposed
  convolution, the output convolution or both. Each result is cast back to FP32.
- Apply each of the 21 sources to one of five individual frames or all five.
  Across three arms, two input lengths and two prediction settings this yields
  1,512 measured configurations. Each output was scored twice, fixing the
  prediction while changing the reference. The two CPU settings are the AVX2
  oneDNN ISA ceiling and the default on the same host. TF oneDNN was off in both.

### Interpreting the counts

The two-hop core is [201728, 203776), or 4.5743–4.6208 seconds. Frame f can
affect [1024f − 4095, 1024f), using 0-based sample and frame numbers. The
five-frame support is [198657, 206848). The squared periodic Hann weights
summed over the core give shares of 1.89%, 25.02%, 46.22%, 24.98% and 1.89%
for frames 198 through 202. This geometry favors frame 200. These shares do
not measure error, and the full support provides a second view of each edit.

A violation is a channel sample satisfying
`abs(output - reference) > 1e-5 + 1e-4 * abs(reference)`. Divide absolute error
by that sample's tolerance to obtain a ratio. The peak is the largest such ratio.
RMS weights all five stems and all stereo samples equally. Counts sum violations
across stems. The optional pair union counts the same channel sample only once.
The reference is another implementation of the model. This study supplies no
perceptual or held-out quality claim.

## Results

### Frame 200 and both native convolutions

Use logits from the native D6 and output convolutions computed in FP64. Inject only frame 200. Cells show the peak ratio over five stems in the core. Both input lengths gave identical local statistics, so each row appears once.

| Prediction | TF | Native | Drums | Bass | Both | RMS before → both |
|---|---|---:|---:|---:|---:|---:|
| AVX2 | AVX2 | 1.0183 | 0.3767 | 0.9554 | 0.3766 | 0.2116 → 0.0789 |
| AVX2 | Default | 1.0571 | 0.3973 | 0.9941 | 0.3162 | 0.2141 → 0.0750 |
| Default | AVX2 | 0.5706 | 0.4751 | 0.7087 | 0.3372 | 0.1408 → 0.0827 |
| Default | Default | 0.6094 | 0.5394 | 0.7475 | 0.3646 | 0.1470 → 0.0874 |

For each prediction and reference pair, the frame-200 joint edit gave the lowest five-stem RMS of all five single-frame edits for the two native sources involving D6. The same ranking held over the whole support. With the default predictor and AVX2 TF reference, the support peak remained at 0.6167 despite the RMS improvement. Within the core, a bass-only edit made both default-prediction peaks worse. The shared masks make single and joint edits non-additive.

Replacing just the bass D6 BatchNorm with TF at frame 200 turned two AVX2 local drum violations into eight, adding six and fixing none. Drums alone or both branches removed both earlier failures. Replacing just the drum ELU gave identical logits on this frame. Removing a failure under one intervention does not establish a unique faulty layer.

### Full-clip controls

The first six rows widen operations on drums, bass and piano (three), or every stem (five). The next six complete the eight output-head subsets with D6 widened on drums, bass and piano. The final three expand the piano-only output option, additionally widening D6 for vocals, other or both. This was an exploratory follow-up to the first twelve controls. Cells report violations against AVX2 TF / default TF in that order. A pass requires every stereo sample on every stem within tolerance. The eight related scores combine two CPU settings, two lengths and two references. No holdout was used to choose or evaluate the options.

| Wider precision | AVX2 single | AVX2 repeated | Default single | Default repeated | Passes | Worst peak |
|---|---:|---:|---:|---:|---:|---:|
| FFT64 baseline | 426 / 326 | 688 / 615 | 1725 / 1756 | 910 / 1251 | 0/8 | 1.90819 |
| Three / D6 | 0 / 0 | 0 / 1 | 0 / 0 | 1 / 0 | 6/8 | 1.02416 |
| Three / output | 502 / 498 | 350 / 434 | 919 / 944 | 357 / 292 | 0/8 | 1.67706 |
| Three / both | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 1 | 6/8 | 1.02907 |
| Five / D6 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 | 7/8 | 1.02358 |
| Five / output | 505 / 498 | 351 / 436 | 918 / 943 | 359 / 292 | 0/8 | 1.67996 |
| Five / both | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 6/8 | 1.01840 |
| Three D6 + drums output | 2 / 0 | 50 / 22 | 0 / 0 | 28 / 21 | 3/8 | 1.24673 |
| Three D6 + bass output | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 2 | 6/8 | 1.01843 |
| Three D6 + piano output | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 7/8 | 1.01289 |
| Three D6 + drums, bass outputs | 2 / 0 | 20 / 20 | 0 / 0 | 19 / 18 | 3/8 | 1.22230 |
| Three D6 + drums, piano outputs | 0 / 0 | 21 / 1 | 0 / 0 | 8 / 1 | 4/8 | 1.10977 |
| Three D6 + bass, piano outputs | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 3 | 6/8 | 1.03677 |
| Three + vocals D6, piano output | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 8/8 | 0.98486 |
| Three + other D6, piano output | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 7/8 | 1.02021 |
| Five D6 + piano output | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 8/8 | 0.99125 |

### Why include vocals?

Widening D6 across all stems left a single piano violation on the AVX2
repeated prediction against default TF, at sample 533,639 (left). With D6
widened on drums, bass and piano plus only the piano output convolution, the
lone remaining failure moved to drums at sample 769,895 (left) on the default
prediction against AVX2 TF. Holding the latter setup fixed and adding vocals
D6 reduced that five-stem peak from 1.01289 to 0.98486. Adding the other
accompaniment stem alone raised the peak to 1.02021. Adding both passed at
0.99125. All four runs retain full five-track normalization. The cross-stem
effect depends on the precision configuration. No conclusion about a buggy
vocal branch follows.

### Replay controls

We [re-executed both candidates](results/frame-logits-20261227/candidate-replay.json)
using per-module forward bindings instead of grid hooks. The same implementation
of each convolution is shared. All 40 proxy output hashes matched (two candidates,
two lengths, two settings and five stems). The two non-musical calibration inputs
were also checked using their exact input hashes and the original frozen TF
references. All 40 stem comparisons passed across both CPU settings and both
policies. Silence was exact and the worst impulse ratio was 0.002278. These
short inputs never reach frame 198. They check the global precision policies.
The original, repeated and short music cases remain unverified for the candidates.

Run the candidate verification on a matching host with the archived proxy grid.

```bash
uv run --no-sync python scripts/verify_frame_candidates.py \
  "$weights" "$upstream" "$work/frozen.pcm" \
  docs/results/frame-logits-20261227/grid.json.gz --output "$work/checks.json"
```

For the next evaluation, freeze both candidate policies and the FFT64 and
all-stem two-layer controls before using the original input. Check all five
calibration cases, the local TF and frozen references, then both CLI modes
on each GPU. In particular, retain the piano and drum positions above as
diagnostic guards and report newly introduced violations anywhere in all
five outputs. No frame-dependent correction is proposed.

## Reproducing and auditing the measurements

Use the environment and private inputs of the
[original CPU study](five-stem-frame-logits-20261227.md#offline-reproduction).
The public runner uses no network or cloud credentials.

```bash
uv run --no-sync python scripts/study_frame_grid.py \
  "$weights" "$upstream" "$work/frozen.pcm" --proxy --output "$work/grid.json.gz"
uv run --no-sync pytest -q tests/test_frame_grid.py tests/test_frame_logits.py
```

The driver creates both reference sets in separate child processes, then one
prediction process per CPU setting. Temporary arrays are removed on exit.
Do not publish any private PCM, model, intermediate array or credential.
Use `--full-synthesis` for a slower replay of every inverse transform. To use
a privately supplied original recording, replace `--proxy` with
`--audio "$original"` and use a fresh output filename. The original recording
is never inferred from an output estimate.

The local renderer synthesizes frames 194 through 205, retaining every overlap
that contributes to the editable interval. It checks the unmodified spectrum
and reconstructed interval bitwise, including the zero at the left edge. Each
single-frame result must preserve all samples outside its own support. The
fast path preserves the exterior of the five-frame union by construction.
For each fixture and setting, nine edits were compared against full synthesis
on all tracks. Two joint edits were also compared with direct inference using
network hooks. The old 63 same-reference cells per fixture and setting must
match the previous report exactly. The full synthesis replay on AVX2 matched
all 756 local cells, including both reference scores, and the original six
all-frame controls per fixture. The six mixed-head controls and three additional D6 stem sets
used independent full-file inference with input, TF reference and native
fingerprints rechecked. Each reported precision policy is the same for every
frame. The code does not branch on a sample number.

The measured host used two threads on AMD EPYC 9V74, Python 3.12, PyTorch
2.8.0+cpu, TensorFlow 2.18.1 and NumPy 2.0.2. No speed or memory improvement
was measured. The offline MP3 check was exercised with an encoded synthetic
impulse. It rejects mismatched bytes and a mismatched repeated-input PCM.

This is diagnostic code only. Five-stem release eligibility stays false.
No new CUDA run, holdout evaluation, inference-mode change or tolerance
adjustment is part of this study.
