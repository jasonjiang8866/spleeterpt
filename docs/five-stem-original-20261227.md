# Five-stem calibration on the original mix, frames 198–202

[Interactive report in Chinese](results/frame-original-20261227/spleeterpt-frame-original-198-202.html) ·
[Frame grid](results/frame-original-20261227/grid.json.gz) ·
[Five-case replay](results/frame-original-20261227/replay.json) ·
[Earlier proxy study](five-stem-frame-grid-20261227.md)

**Frame 200 is the strongest local intervention in this CPU D6 comparison.**
The two policies picked on the proxy both regress on the original input.
Retain the existing all-stem CPU precision control. There is no change to the CLI,
release thresholds or weights. No new GPU job ran. The holdout remains sealed.

## Inputs and scoring

The private MP3 matches SHA-256
`4b431d535d235bd81b62f816f08c3f1afb6679d2706d84b3b75903b7df909507`.
We checked the MP3 before decoding and verified all five input PCM hashes,
the frozen PCM and its 25 stem hashes against the [manifest](../scripts/five_stem_reference.json).
All positions are zero-based at 44.1 kHz. The 479,832-sample original, its
1,048,713-sample repeated variant and the first 2,000 samples all come from
one recording. The other inputs are silence and boundary impulses.
The CPU is an AMD EPYC 9V74 with two threads, either capped to AVX2 for
oneDNN or using default dispatch. TensorFlow oneDNN optimizations were disabled.

The primary reference is the verified frozen TF file from the
[paired experiment](five-stem-paired-20261219.md).
Each waveform must satisfy `abs(prediction - reference) <= 1e-5 + 1e-4 * abs(reference)`
at every channel sample. Count one violation per stem, channel and sample.
One waveform passes only if both channels have zero violations. Peaks are
maximum absolute errors divided pointwise by tolerance. All scoring uses
float64 without shifting, trimming or gain changes. These measure implementation
agreement. They do not establish separation quality or audibility.

## Which substitution mattered?

The [grid runner](../scripts/study_frame_grid.py) starts with the FFT64 frontend.
It changes only the selected pre-softmax logits, then computes the shared masks
and waveforms of all five stems. We use the first model window for both long inputs.
There are 21 sources, each of five individual frames and the entire five-frame
interval, and three stem choices. Two lengths and two CPU settings give 1,512
interventions. Each prediction was scored against the frozen file and each of the
two local TF references. This is a crossed diagnostic on one recording.

For each arm below, only the final transposed convolution (D6) was widened to
FP64 for donor generation, then cast back. Only frame 200 was substituted.
Rows show the original input against the frozen reference. The core is
[201728, 203776), covering about 4.5743–4.6208 seconds.

| Prediction | Baseline | Drums | Bass | Both | Peak before → both | Full-file violations after both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX2 | 346 | 0 | 314 | 0 | 1.50397 → 0.39337 | 824 |
| Default | 324 | 0 | 133 | 0 | 1.52036 → 0.53001 | 1,279 |

The AVX2 baseline had 331 drum and 15 bass violations. The default baseline
had 324 drum violations. All were on the left. The bass-only arm left
only drum violations. The joint intervention at frames 198, 199, 200, 201
and 202, taken one at a time, left 337, 341, 0, 320 and 365 on AVX2.
The corresponding default counts were 319, 311, 0, 313 and 353.
The whole five-frame substitution also cleared the core.

A separate TF substitution of the D6 transposed convolution at frame 200
left 0 / 499 / 0 violations in the three arms on AVX2 and 0 / 181 / 0 on default.
Joint TF substitution of just the activation left 346 and 324. Substituting
just BatchNorm left 345 and 368. Widening only the output convolution left
23 and 161. This isolates a sensitive operation without asserting a unique
implementation fault. The full grid reports unchanged logits explicitly.

The same pattern held in the repeated excerpt. For the widened D6 frame-200
edit, drums alone and the joint arm each cleared all 12 related scores
(two CPU settings, two lengths and three references), both inside the core
and over the full support [198657, 206848). Bass alone cleared none.
None of the 1,512 edits caused vocals, piano or other to exceed tolerance
in the support under any of the three references. These stems can still move
because all five masks share a denominator. On the repeated clip the joint
edit left 984 and 1,484 frozen violations elsewhere on AVX2 and default.

The local renderer includes frames 194–205 and preserves the exterior by
construction. Every single-frame edit checked its own narrower boundary.
For each profile and input we verified nine edits against full synthesis and
two joint edits against direct model inference. These 36 and 8 consistency
checks sample the grid. The other local cells used the checked fast path.

## Do the two proxy choices survive all five fixtures?

The two fixed policies widen D6 in either four stems (vocals, piano, drums,
bass) or five, and widen only the piano output convolution. The existing
CPU precision control widens both convolutions in all five stems.
Each cell below gives passing stereo waveforms out of 25 and the count of
individual violations. Local TF uses the same CPU setting as the predictor.

| Policy | AVX2 frozen | AVX2 local | Default frozen | Default local |
| --- | ---: | ---: | ---: | ---: |
| FFT64 | 20 / 2,500 | 20 / 2,375 | 20 / 3,411 | 19 / 3,842 |
| Four D6 + piano output | 24 / 1 | 25 / 0 | 23 / 3 | 25 / 0 |
| Five D6 + piano output | 24 / 1 | 25 / 0 | 23 / 3 | 25 / 0 |
| Five D6 + five outputs | 25 / 0 | 25 / 0 | 25 / 0 | 25 / 0 |

Both proxy choices introduced a new left drum failure in the repeated fixture
at 684,081 (15.5120 s) on both settings. On default dispatch, the original
also acquired failures at 291,384 and 291,388 (6.6073–6.6074 s). All three
positions passed on FFT64. All lie outside the editable region. Keeping only
the local reference would have missed every one of these regressions.
The all-stem control peaked at 0.93070 against frozen TF and 0.95234 against
the corresponding local TF, on repeated piano.

The [replay](../scripts/verify_original_candidates.py) uses per-module
forward bindings for the two candidates, independently of the grid's pre-hooks.
The convolution implementation is shared. The archive tests compare 80
prediction fingerprints (four policies, two settings, two lengths and five
stems), all applicable reference hashes and the full-file metrics.

## Additional checks on the same calibration

The [D6-only controls](results/frame-original-20261227/guards.json)
repeat the drum, bass and joint choices for **all** frames, with no output
convolution changes. Frozen-reference violations across all stems follow.

| Input and CPU setting | FFT64 | Drums | Bass | Both |
| --- | ---: | ---: | ---: | ---: |
| Original AVX2 | 1,170 | 138 | 358 | 0 |
| Repeated AVX2 | 1,330 | 190 | 672 | 1 |
| Original default | 1,603 | 1,091 | 238 | 0 |
| Repeated default | 1,808 | 200 | 775 | 6 |

The joint policy cleared both the core and [322560, 324608) in each case,
and [769593, 770210) on the repeated mix. Its remaining violations were
new drum failures elsewhere. The two prior proxy watchpoints (left piano
533,639 and left drums 769,895) also passed the two preselected policies.
Passing these intervals alone is insufficient.

### Which output convolution removes the three regressions?

The [post-hoc factorial](results/frame-original-20261227/heads.json)
kept all five D6 convolutions and the piano output wide. We varied drum
and bass output precision independently over **every** frame. The three
observed coordinates were used only for reporting. New and fixed counts
in this file are relative to the piano-only output setting, unlike the
FFT64 baseline in the main grid.

| Additional FP64 output | Frozen AVX2 | Frozen default | Worst frozen ratio | Worst matching local ratio |
| --- | ---: | ---: | ---: | ---: |
| None | 24/25 | 23/25 | 1.03917 | 0.99293 |
| Drums | 25/25 | 25/25 | 0.93701 | 0.95449 |
| Bass | 24/25 | 24/25 | 1.05081 | 0.96064 |
| Drums and bass | 25/25 | 25/25 | 0.93202 | 0.95172 |
| All remaining outputs | 25/25 | 25/25 | 0.93070 | 0.95234 |

Each row passed 25/25 against each matching local TF. Adding drums alone
reduced the AVX2 left drum ratio at 684,081 from 1.03917 to 0.88766.
At the same point, adding bass alone raised it to 1.05081. On default
dispatch, adding bass cleared that point but left both original failures.
The five-D6 policy with piano and drum outputs is worth independent
validation alongside the existing all-stem precision control. No speed
advantage or global minimality is established.

The original grid separately crossed both local references with each
prediction on the two long fixtures. The two proxy choices each passed
5 of 8 such comparisons, including all four with matching CPU settings,
and only 1 of 4 frozen comparisons. Three of 15 exploratory controls
passed all 12 comparisons. These were the existing all-stem two-layer
mode, both layers on drums/bass/piano, and D6 on drums/bass/piano plus
piano and drum outputs. The last option uses three wide D6s. It differs
from the five-D6 follow-up above, which was checked only against frozen
and matching local TF. These counts describe correlated comparisons of
the same excerpt. A post-hoc pass here cannot qualify a model for release.

### How much of the archived GPU discrepancy is represented?

The [overlap check](results/frame-original-20261227/overlap.json)
reverified the two original device receipts, predictions, paired comparison
and CPU baseline hashes. For each stem, require 4090 failure and Blackwell
success across both modes and three references. Only then form the union
across drum and bass at each channel and sample. The archived core contains
1,144 such positions per input.

On both lengths, all 331 AVX2 drum and 15 AVX2 bass failures matched
that same stem and channel in this set. All 324 default drum failures
matched too. The CPU baselines therefore cover 346/1,144 (30.2%) and
324/1,144 (28.3%) of the historical positions. There are 798 and 820
positions respectively that this CPU success cannot explain.

Outside that interval, two of the new drum regressions in the CPU policies
match two of the [seven Blackwell original failures](results/paired-20261219/spleeterpt-50434612841.html).
In the archive, 291,384 and 291,388 scored 1.02613 and 1.02473 against
the frozen reference on Blackwell, but 0.48199 and 0.48625 against that
host's TF. The 4090 passed both. Both devices passed at 684,081 in the
repeated input. The verdicts were identical for full-file and bounded
modes. Shared positions alone do not identify a common mechanism.

The next experiment should compare the fixed five-D6, piano-plus-drum
output policy with FFT64 and the all-stem two-layer control on actual
CUDA hardware. Preserve both modes, all five stems, both reference scores,
new violations anywhere in the file and the three regression coordinates.
The existing CPU-only precision option does not itself enable this CUDA run.

## Reproducibility

Use a checkout of [PR 87](https://github.com/jasonjiang8866/spleeterpt/pull/87)
at `e7fbb3efaa15d7b55bd2b79564a73f978dcdaa4b` plus this study. The
[offline prerequisites](five-stem-frame-logits-20261227.md#offline-reproduction)
specify the CPU environment, weights and upstream files. Supply the exact
original recording privately. Place verified historical inputs as described
in [offline verification](five-stem-private-pair.md#offline-verification)
including the archived comparison.json beside frozen.pcm for the overlap study.
The other three replays and grid need only the frozen PCM, model files and MP3.
Use fresh output paths outside the checkout.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 TF_ENABLE_ONEDNN_OPTS=0
unset DNNL_MAX_CPU_ISA ONEDNN_MAX_CPU_ISA
run_study() {
  uv run --no-sync python "scripts/$1.py" "$weights" "$upstream" "$work/frozen.pcm" \
    --audio "$original" --output "$work/$2"
}
run_study study_frame_grid grid.json.gz
run_study verify_original_candidates replay.json
run_study study_original_guards guards.json
run_study study_output_heads heads.json
run_study study_original_overlap overlap.json
uv run --no-sync pytest -q tests/test_frame_original.py tests/test_frame_grid.py
```

The tests audit the checked-in measurements without any private assets.
To audit a new run, place its aggregate files under
`docs/results/frame-original-20261227` in a disposable checkout. Fresh
CPU dispatch or a different host may change the values. Rerunning the grid
with `--full-synthesis` recomputes every inverse transform. The experiment
does not measure latency or memory savings.

The input excerpt is Steven M Bryant's “Slow Motion Dream” featuring CSoul,
Alex Beroza and Robert Siekawitch. See the [upstream attribution](https://github.com/deezer/spleeter/blob/c8854001ac8acad34a9bc2bd15f28475541828b1/README.md#note)
and [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
Processing included decoding, cropping, repetition and separation.
This study distributes measurements and fingerprints only.
