# Where does the drum decoder diverge on identical block 6 inputs?

On Intel Xeon Platinum 8573C, the first measured difference from official TensorFlow already appears at the output of the sixth drum transpose convolution. Feeding the official convolution output into the native activation restores exact agreement through activation in all three monitored frame groups. Differences then reappear at batch normalization. Feeding the official normalization output into the native output convolution produces the same five whole-track waveforms as feeding the official drum logits directly.

This single-fixture experiment follows the [Blackwell native decoder study](five-stem-native-drum-tail-20261209.md#blackwell-mig-24-gb). On that GPU, widening block 6 repaired 49 of 52 target drum samples and introduced 103 bass failures. On this Intel host the 52 target drum coordinates and all 221 frozen bass coordinates already pass under FP32. The Intel measurements locate differences between operators. The Blackwell mechanism still needs a matched GPU replay.

## Same-input experiment

All arms widen the first two decoder blocks in all five stems and use the same FFT64 analysis. The worker captures the native magnitude and the actual input to drum block 6 in each of the repeated mix's three model windows. It runs the restored official TensorFlow CPU graph from each captured input and verifies input digests across arms. Each intervention applies to every frame of every window. For both native controls the worker checks all five output waveforms against an independent run without hooks.

Stage observations cover all 1,024 learned frequency bins and every channel in the selected global frames of window 2 (zero-based index 1). The TF mask reference uses the official drum logits from that frozen input, the other four native logits, and the same native magnitude and complex carrier. Whole-waveform errors instead use the unmodified official end-to-end TF output and the existing sample tolerance. Only aggregate statistics, control outcomes and digests are exported.

The report also counts how many frozen stereo coordinates fail each exact combination of arms. Bits run left to right in the order FP32, FP64, TF convolution, TF normalization, TF head. For example, `01100` counts points that failed FP64 and TF convolution, then passed after restoring normalization. Separate counts cover the 52 target and 20 other drum points, 76 bass control points, and 145 bass regression points. Within the last group the second bit identifies the reproduced FP64 failures, so another arm can repair one point and introduce a different one even when its total is unchanged. No per-sample values are needed for this comparison.

## Intel CPU results

| Drum branch intervention | Drum waveform failures | Bass waveform failures | Failed drum targets / 52 | Failed bass guards / 221 |
| --- | ---: | ---: | ---: | ---: |
| Native block 6 FP32 | 741 | 656 | 0 | 0 |
| Native block 6 FP64 | 54 | 105 | 0 | 0 |
| Restore TF convolution output | 73 | 141 | 0 | 0 |
| Restore TF normalization output | 72 | 191 | 0 | 0 |
| Restore TF drum logits | 72 | 191 | 0 | 0 |

Vocals, piano and other passed in every arm. Widening block 6 fixed 734 drum and 615 bass coordinates relative to FP32, while introducing 47 drum and 64 bass failures. The 105 residual bass failures in this arm all lie outside the frozen bass guard coordinates.

With the TF convolution restored, activation matched exactly in each frame group. The table shows where differences reappeared. The first two data columns count differing stage entries across all learned bins. The last two give the RMS difference of the two stem masks against the fixed-input TF mask reference.

| Global frames | Normalized values differing | Drum logits differing | Drum mask RMS | Bass mask RMS |
| --- | ---: | ---: | ---: | ---: |
| 562–565, drum targets | 311 / 4,096 | 1,194 / 8,192 | 5.53e-7 | 2.84e-7 |
| 882–886, bass control | 429 / 5,120 | 2,306 / 10,240 | 4.35e-7 | 3.59e-7 |
| 990–994, bass regression | 496 / 5,120 | 2,430 / 10,240 | 6.89e-7 | 4.82e-7 |

Restoring the normalization output brought the native drum head into exact agreement in each monitored band. The downstream mask computations still differed slightly, with bass mask RMS 3.65e-9 at frames 990–994. Whole-track strict bass failures increased from 141 to 191 between the TF convolution and TF normalization arms. Closer agreement inside this branch does not guarantee closer agreement with the end-to-end reference.

[Aggregate Intel measurements](results/drum-block6-20261210/intel-cpu.json) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/385d645ca6cd40838f642edf7ecf5640633cf373)

## AMD CPU paired replay

On the AMD EPYC 9V74, two separate processes agreed on every arm, stage metric, waveform equality check and paired probe count. The same normalization pattern appeared on this second CPU: after restoring the TF convolution, activation matched exactly and normalization differed at 311, 429 and 496 entries in the respective frame groups. Restoring normalization or restoring the head produced identical complete PCM waveforms for all five stems.

| Drum branch intervention | Drum waveform failures | Bass waveform failures | Piano waveform failures |
| --- | ---: | ---: | ---: |
| Native block 6 FP32 | 981 | 419 | 0 |
| Native block 6 FP64 | 274 | 133 | 1 |
| Restore TF convolution output | 77 | 150 | 0 |
| Restore TF normalization output | 74 | 181 | 0 |
| Restore TF drum logits | 74 | 181 | 0 |

Every one of the 293 frozen drum and bass coordinates passed in every arm. The FP64 arm introduced one piano failure elsewhere on the track, as in the earlier AMD calibration. The AMD and Intel experiments both leave the Blackwell-specific bass regression unresolved.

[AMD aggregate and paired counts](results/drum-block6-20261210/amd-cpu-paired.json) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/7dcd5843e8e268681d78f05bdac22d8baba42ebf)

## Reproduction

Prepare the pinned checkout and weights using the [early decoder protocol](five-stem-native-early-decoder-20261203.md#reproduction-and-evidence). Two separate CPU processes reproduced all aggregate metrics, reference hashes and waveform equality checks with PyTorch 2.8.0+cpu and TensorFlow 2.18.1.

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_drum_block6.py --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output drum-block6.json

python -m unittest discover -s runpod -p 'test_drum_block6_result.py'
```

The manual five-stem workflow accepts `fft64-drum-block6` with FFT study and CLI acceptance enabled on the Blackwell MIG. Recovery verifies the previous FP32 and FP64 control counts and probe peaks, exact TF restoration, paired waveform counts and current production reference hashes. The next Blackwell comparison tests whether normalization restores the drum head there and how each boundary changes the 97 previously regressed bass probes at frames 990–994. The strict CUDA release calibration remains at 23/25 in both modes from the last measured run.
