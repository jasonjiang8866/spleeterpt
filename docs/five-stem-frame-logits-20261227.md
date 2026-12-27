# Five-stem logit interventions on synthesis frames 198–202

[Interactive Chinese report](results/frame-logits-20261227/spleeterpt-frames-198-202.html) ·
[AVX2 ceiling](results/frame-logits-20261227/proxy.json.gz) ·
[Default CPU](results/frame-logits-20261227/default.json.gz) ·
[Historical bounds](results/frame-logits-20261227/gpu-bounds.json)

[Continue to the per-frame layer grid](five-stem-frame-grid-20261227.md) · [Compare five outputs interactively](results/frame-logits-20261227/spleeterpt-frame-grid-198-202.html)

On 27 December 2026 we tested the drum and bass branches separately and together
on a **CPU proxy** built from the saved TF stems. The original mix was unavailable.
Only the support bounds below use the actual archived GPU waveforms.
**The next candidate to verify on the exact calibration input is FP64 accumulation
in the final transposed convolution and output convolution of drums, bass and piano.**
The three-stem selection was a follow-up after observing piano regressions.
Keep the existing all-stem precision path as the control. Neither the production
entry point nor the five-stem release status has changed.

## What happened at 4.5743–4.6208 seconds

Both inputs gave the same local measurements within each CPU setting.
With `ONEDNN_MAX_CPU_ISA=AVX2`, the baseline had two failures on left drums,
a peak tolerance ratio of 1.0183 and a normalized RMS of 0.2116 over all five stems.
Each cell below gives five-stem failures and the peak tolerance ratio.

| Source of the substituted logits | Drums only | Bass only | Both |
|---|---:|---:|---:|
| TF encoder block 1 | 0 / 0.756 | 0 / 0.850 | 0 / 0.586 |
| TF encoder block 5 | 2 / 1.022 | 6 / 1.034 | 7 / 1.038 |
| TF decoder block 6 | 0 / 0.724 | 0 / 0.805 | 0 / 0.744 |
| TF output head only | 0 / 0.844 | 7 / 1.042 | 0 / 0.868 |
| Entire TF decoder and head | 0 / 0.703 | 0 / 0.602 | 0 / 0.690 |
| Entire TF stem network | 0 / 0.589 | 0 / 0.989 | 0 / 0.388 |
| TF network, frame 199 only | 2 / 1.007 | 9 / 1.052 | 7 / 1.040 |
| TF network, frame 200 only | 0 / 0.532 | 0 / 0.972 | 0 / 0.376 |
| TF network, frame 201 only | 2 / 1.013 | 1 / 1.002 | 0 / 0.996 |
| PyTorch widened final convolution pair | 0 / 0.408 | 0 / 0.948 | 0 / 0.376 |

Bass-only substitution of the output head introduced five failures. All five were
on left drums. The bass-only frame-199 swap introduced seven, also on left drums.
The joint frame-200 substitution alone lowered normalized RMS to 0.0865, compared
with 0.1056 for the joint five-frame TF substitution. Changing one input to the
shared masks can change a different output. Several cuts removed the same two
failures, so a unique faulty layer cannot be inferred. The local interventions
left all exterior samples unchanged, including the 18 piano failures in the
multiwindow guard at 17.45 seconds.

## How much can any five-frame intervention fix on the archived GPUs?

We reverified the [December pair](https://github.com/jasonjiang8866/spleeterpt/actions/runs/50434612841)
and reproduced the 1,144 stable left-channel locations in the #87 core. There
are 1,167 such locations in the entire synthesis support per qualifying input.
These counts are the drum/bass union under six comparisons. For the following
bound we count individual stem samples against just the shared frozen reference.

| GPU | Original failures | Inside support | Outside support | Best possible passed waveforms |
|---|---:|---:|---:|---:|
| RTX 4090 | 18,190 | 3,352 | 14,838 | 19 / 25 |
| Blackwell MIG 24 GB | 674 | 0 | 674 | 22 / 25 |

The two CLI modes have identical counts and are reported once. All currently
failing waveforms have violations outside the editable support. Even perfect
repair of every affected sample cannot change those waveform verdicts. These
bounds apply to strictly local logit edits and do not constrain a model-wide fix.

## Two CPU settings changed both sides of the comparison

We varied only the oneDNN ISA ceiling between fresh processes on the same host.
Both runs kept TF_ENABLE_ONEDNN_OPTS at 0. The proxy input fingerprints matched.
The local TF fingerprints and the PyTorch fingerprints changed. Consequently the
within-setting scores alone cannot attribute drift to PyTorch.

Under the default setting, the core started with zero violations and a peak ratio
of 0.6094. All 63 local arms remained within tolerance. For the head-only swap
no donor bin changed in either stem. Under the AVX2 ceiling, the head-only swap
changed 7,029 drum and 7,672 bass logits out of 10,240 each. In the default run,
the joint TF swap of frame 200 reduced the peak ratio to 0.4945 and the normalized
RMS from 0.1470 to 0.1260. Swapping that entire five-frame span reduced RMS to
0.1436 but raised the peak to 0.6372. Frame 200 deserves a matched-input replay.
There is no evidence here for hard-coding that frame into inference.

### Full-file failures against the local TF reference

| Widened stems | AVX2 single | AVX2 repeated | Default single | Default repeated |
|---|---:|---:|---:|---:|
| None, FFT64 baseline | 426 | 688 | 1,756 | 1,251 |
| Drums | 193 | 507 | 510 | 94 |
| Bass | 53 | 224 | 79 | 100 |
| Drums + bass | 0 | 75 | 0 | 1 |
| Drums + bass + piano | 0 | 0 | 0 | 1 |
| All five | 0 | 0 | 0 | 1 |

On the AVX2 repeated input, widening drums and bass repaired 646 failures and
introduced 33. All 75 remaining failures were piano. Adding piano removed every
failure in this configuration. The three-stem and all-stem peak ratios on the
repeated proxy were 0.9714 and 0.9612 under the AVX2 ceiling, and 1.0028 and
1.0033 under default settings. We measured neither throughput nor memory savings.
The choice of three stems is exploratory, with no claim of minimality.

### Keep predictions fixed to test the reference

[Cross-scoring data](results/frame-logits-20261227/cross.json) covers the unchanged
baseline, joint precision, three-stem precision and the all-stem precision control.
For each replay the source, TF and unmodified native fingerprints matched the
corresponding observation above. All recorded local failure counts matched.

| Multiwindow prediction | AVX2 TF failures | Default TF failures |
|---|---:|---:|
| AVX2 baseline | 688 | 615 |
| AVX2 drums + bass | 75 | 94 |
| AVX2 drums + bass + piano | 0 | 0 |
| AVX2 all | 0 | 0 |
| Default baseline | 910 | 1,251 |
| Default drums + bass | 8 | 1 |
| Default drums + bass + piano | 2 | 1 |
| Default all | 1 | 1 |

With the **same default three-stem prediction**, local TF finds one left piano
violation at 533,639 (12.1007 s, ratio 1.002804). AVX2 TF finds two drum
violations and no piano violation. Even the default all-stem control, at one
failure against each reference, fails at different locations. The AVX2 TF score
flags left drums at 769,895 (17.4579 s) and default TF flags left piano at 533,639.
Failure totals alone hide this change. In contrast, AVX2 three-stem precision
passes against both references, with its worst peak ratio at 0.9840.

Next, verify the full-input baseline on the exact mix. Retain two independently
pinned TF references and score identical predictions against each. Compare the
three-stem precision arm to all-stem precision across the five calibration cases.
Watch synthesis frames 522–525 and 752–755 for cross-stem migration in addition
to the selected frame 200. These new locations are proxy diagnostics only.
Do not relax the tolerance or open the holdout on this evidence.

## Scope of the inference

The [paired GPU replay](five-stem-paired-20261219.md) supplied locations and final waveforms.
It did not capture logits or the original mixture. For this *proxy* experiment, sum the
five saved TF outputs of the original case in float64, round once to float32, then use
`audio_cases` to repeat that mixture to 1,048,713 samples. The separator only models
the first 1,024 of 2,049 frequency bins. The resulting mixture has a different PCM hash.
Both inputs have fresh, local TF references. They share their first excerpt and do not
constitute two independent recordings. No proxy output is scored against the old PCM.
This experiment says nothing about audible quality or held-out separation.

Full-context PyTorch uses the existing FFT64 analysis with FP32 networks and native
postprocessing. Each donor runs on the *same Torch magnitude*. E1–E5 exchange the
raw encoder skip and activated forward output together. E6 exchanges the unactivated
bottleneck. D1–D6 each exchange one transposed convolution, activation and normalization.
The remaining blocks use Torch. Other controls exchange the head alone, the decoder
and head on all six native encoder outputs, or the entire stem network. No TF
waveform is spliced into the native prediction.

Copy only the selected drum, bass, or both logits into the first window **before**
softmax and ratio normalization. Both stereo channels and all learned bins are
included. Each per-frame control uses a single row from the complete TF network
on Torch magnitude. The native precision arm instead widens D6 convolution and the
head in PyTorch. This gives 21 donors × 3 interventions × 2 inputs per CPU setting.
Five separate full-file controls use the same widening throughout each selected
stem, including one using the built-in all-stem CPU precision mode. The three-stem case
was added after the first four results. To extend the measurements we verified every
input, reference and native output digest again before scoring that additional arm.

Compare each candidate to the unchanged baseline at each stem, channel and sample.
A failure means `abs(prediction - reference) > 1e-5 + 1e-4 * abs(reference)`.
Report fixes and new failures separately. The peak is the largest absolute error
divided by that sample's tolerance. RMS uses those normalized signed errors and
equal weight per sample. Count a simultaneous drum and bass failure twice in the
five-stem total, once in the pair union. All intervals are zero-based and half-open
except for the inclusive frame labels.

- The #87 core is [201728, 203776), two hops.
- A synthesis frame f can change [f × 1024 − 4096 + 1, f × 1024) after the leading
  crop and the first zero Hann coefficient. The union for frames 198–202 is
  [198657, 206848). We compare the entire exterior bitwise for each local arm.
- Control regions are [322560, 324608) and [769593, 770210) when present.
- Compare untouched inference, captured inference and identity replay byte for byte.
  Also compare the full-network joint intervention to a second direct end-to-end
  inference using U-Net output hooks. All five tracks must agree.

## Offline reproduction

Use a checkout containing [PR #87](https://github.com/jasonjiang8866/spleeterpt/pull/87).
Keep the previously verified weights and private calibration files outside the checkout.
The graph builder requires the pinned upstream source files listed in
[scripts/frame_tf_sources.json](../scripts/frame_tf_sources.json). The CPU replay uses
Python 3.12, PyTorch 2.8.0+cpu, NumPy 2.0.2 and TensorFlow CPU 2.18.1 on AMD EPYC 9V74.
No network operation, secret or GPU is needed by the measurement scripts.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 TF_ENABLE_ONEDNN_OPTS=0
unset DNNL_MAX_CPU_ISA ONEDNN_MAX_CPU_ISA
uv run --no-sync python scripts/study_frame_bounds.py \
  "$work/frozen.pcm" "$work/paired-4090" "$work/paired-blackwell" \
  --output "$work/gpu-bounds.json"
ONEDNN_MAX_CPU_ISA=AVX2 uv run --no-sync python scripts/study_frame_logits.py \
  "$weights" "$upstream" "$work/frozen.pcm" --proxy --output "$work/proxy.json"
uv run --no-sync python scripts/study_frame_logits.py \
  "$weights" "$upstream" "$work/frozen.pcm" --proxy --output "$work/default.json"
uv run --no-sync python scripts/cross_frame_references.py \
  "$weights" "$upstream" "$work/frozen.pcm" --output "$work/cross.json"
uv run --no-sync pytest -q tests/test_frame_logits.py tests/test_paired_errors.py \
  tests/test_five_stem_reference.py
```

The cross-check starts isolated CPU processes and writes private arrays only
inside a temporary directory. It requires about 600 MiB of temporary space.
It checks recorded digests and local counts before reporting aggregate cross-scores.
It intentionally stops on a non-reproducing host. Keep the temporary directory
outside the checkout and do not upload any private inputs or intermediate arrays.

See the [private replay instructions](five-stem-private-pair.md#offline-verification)
for the input layout. To run a new measurement on the exact mixture, replace
`--proxy` with `--audio "$original"` and choose an unused output filename. The encoded MP3 and both
decoded PCM hashes must match the frozen manifest. This path scores against both
frozen and local TF. It has not been measured here. Before attributing any changes
to a particular GPU, confirm its unedited prediction hashes and the #87 masks.
