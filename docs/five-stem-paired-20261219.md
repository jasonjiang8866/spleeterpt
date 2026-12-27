# Five-stem FFT64 on a shared TensorFlow reference

On [19 December 2026](https://github.com/jasonjiang8866/spleeterpt/actions/runs/50434612841),
changing the reference narrowed the difference between devices from four
waveforms to three. On Blackwell, seven left-channel samples at 6.6073–6.6146 s
moved the original drum track outside tolerance. On RTX 4090 every waveform
kept its verdict. Both modes gave the counts below.

[Interactive report in Chinese](results/paired-20261219/spleeterpt-50434612841.html) ·
[Aggregate measurements](results/paired-20261219/error-localization.json) ·
[Private replay protocol](five-stem-private-pair.md)

Download the HTML file and open it locally. Choose a mode and reference to
rescore the same predictions. The CSV export includes all 300 combinations
of device, mode, input, stem and reference. The lower panel compares two
passages across the original and repeated inputs.

## What changed with the reference

Each row uses 25 stereo waveforms per device, five inputs times five stems.
Every channel sample must meet `abs(output - ref) <= 1e-5 + 1e-4 * abs(ref)`.
The full-file and bounded modes each cover 15,428,430 channel samples.
Neither the repeated mix nor the other mode is an independent replication.

| TensorFlow reference | 4090 passed | Blackwell passed | 4090 failures in samples | Blackwell failures in samples |
| --- | ---: | ---: | ---: | ---: |
| Each host's own | 19 | 23 | 18,067 | 270 |
| Same frozen file | 19 | 22 | 18,190 | 674 |
| 4090 host for both | 19 | 22 | 18,067 | 613 |
| Blackwell host for both | 19 | 23 | 18,090 | 270 |

With the frozen reference both devices missed original drums, repeated drums
and repeated bass. The 4090 also missed original piano, original bass and
repeated piano. Exactly 88 coordinates failed on both devices, 18,102 only
on the 4090 and 586 only on Blackwell. Coordinates here include the stem.
The peak absolute difference between the two predictions was 2.90 × 10⁻⁵.

The [measurement revision](https://github.com/jasonjiang8866/spleeterpt/commit/599c391fad000ead21d935b9f0cd505663ba248d)
used the same weights, inputs, image, driver, PyTorch and CUDA versions.
Host CPUs differed. Each device ran once. These observations cannot isolate
GPU architecture or establish an audible difference. CUDA TRIOS stayed
sealed and five-stem weights remain research-only.

## Where to probe next

The 20 December CPU replay looked for **the same stem, channel and sample**
failing on the 4090 and passing on Blackwell under all six combinations of
three references and two modes. Intersect first within each stem, then take
the union across drums and bass. This leaves 5,664 positions on the original
and 7,135 on the repeated mix. Counting a shared position once avoids
double-counting a simultaneous drum and bass error.

For each input, slide a 2,048-sample interval by one 1,024-sample hop.
Select the complete interval with the most such positions, breaking ties by
earliest start. Compare the same source samples in both fixtures and again
479,832 samples later in the repeated mix. These are exploratory selections.

| Source interval at 44.1 kHz, stop excluded | Synthesis frames, inclusive | Original | Repeated, first copy | Repeated, second copy |
| --- | --- | ---: | ---: | ---: |
| 4.5743–4.6208 s [201728, 203776) | 198–202 | 1,144 | 1,144 | 0 |
| 7.3143–7.3607 s [322560, 324608) | 316–320 | 1,575 | 1 | 0 |

**Start with frames 198–202 of the first model window.** All 1,144 positions
are on the left channel. Drums contribute 826 and bass 787, with 469 shared.
Both per-stem masks match exactly across the original and first copy. Keep
the full inputs. Moving to the second copy changes both the surrounding
music and the offset within a hop by 600 samples.

Use frames 316–320 as a context-sensitive comparison. The repeated input
extends the original mix. The first potentially different analysis frame is
469. In the [six-level U-Net](../src/spleeterpt/model.py), a stride-two
encoder reads frames 2j−1 through 2j+3. The transpose convolutions crop one
frame on the left, skip paths take the earlier dependency, and the dilated
head reaches three frames forward. This gives synthesis frame 254. After the
4,096-sample crop and the zero first Hann coefficient, the earliest possible
effect is sample 256,001 (5.8050 s, zero-based).

This bound describes the model in exact arithmetic. In that shared prefix
the frozen drum and bass references matched exactly. GPU outputs did show
small within-device changes between input lengths, at most 1.34 × 10⁻⁶ on
4090 and 5.85 × 10⁻⁶ on Blackwell. Neither device changed a single drum or
bass verdict in the prefix. A shorter clip can change execution shapes as
well as musical context.

## Why watch the other stems

For this check use the 4090 **frozen** score alone. A position identifies one
fixture, channel and time. Count it once if drums or bass fail. Both modes
failed at exactly the same positions for each stem. None fell in the two
model-window overlap regions of the repeated mix.

| Input | Drum or bass failed | Both failed | Errors of opposite sign | Both passed | Opposite signs among passes, full / bounded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 6,362 | 1,309 | 6,362 | 953,302 | 663,529 / 663,529 |
| Repeated | 8,931 | 1,140 | 8,783 | 2,088,495 | 1,444,755 / 1,444,717 |

The product of the two signed errors (prediction minus reference) was negative
at 15,145 of 15,293 selected positions (99.03%), compared with 69.31% where
both passed. Zeros remain in the denominator. At the 148 same-sign exceptions
the piano error opposed the drum error. All 148 lie in the repeated input at
samples [769593, 770210), around 17.45 s.

This is consistent with redistribution between stems. The measured signs
cannot identify the responsible operation. For a future intervention,
hold the magnitude and other logits fixed and compare drum logits, bass
logits and both together before [mask normalization](../src/spleeterpt/audio.py).
Track fixes and regressions across all five stems, including the piano
interval above. The earlier [block 6 experiment](five-stem-drum-block6-20261210.md#fixed-input-replay)
used a different early-decoder baseline, so its counts cannot be combined
with the public CLI scores here.

## Reproduce on CPU

From a checkout containing this report, follow the
[offline verification instructions](five-stem-private-pair.md#offline-verification)
for the measured run. Keep decrypted files outside the checkout. The script
revalidates the reference, device receipts, predictions, dual scores and
pairing before emitting aggregate counts. The encrypted inputs and operator
identity are required for a full replay. The tests run without those inputs.

```bash
uv run --no-sync python scripts/localize_paired_errors.py \
  "$work/frozen.pcm" "$work/paired-4090" "$work/paired-blackwell" \
  --output "$work/error-localization.json"
diff -u docs/results/paired-20261219/error-localization.json "$work/error-localization.json"
uv run --no-sync pytest -q tests/test_paired_errors.py tests/test_five_stem_reference.py
```
