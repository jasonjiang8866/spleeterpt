# Where does the drum decoder diverge on identical block 6 inputs?

On [RTX 4090](#rtx-4090), the native output convolution still differed from TensorFlow after restoring the exact normalization output. Both [Intel](#intel-cpu-results) and [AMD](#amd-cpu-paired-replay) had produced identical waveforms in the normalization and head interventions. The 4090 run also used a different end-to-end TensorFlow reference from the earlier Blackwell run.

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

## RTX 4090

### Public CLI calibration

The [December 12 run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48930258694) completed the measurements. The public FFT64 CLI passed **19 of 25** comparisons in each mode against this host's official TensorFlow CPU graph. GitHub Actions recorded a numerical rejection and CUDA TRIOS stayed sealed. All three CUDA regression tests and all 15 edge cases passed.

Each table entry counts stereo channel samples outside the existing tolerance of `1e-5 + 1e-4 * abs(reference)`. The counts were identical in full-file and bounded modes. Vocals and other passed on every input. Short music, silence and boundary impulses passed on every stem.

| Calibration input | Piano | Drums | Bass | Total per mode |
| --- | ---: | ---: | ---: | ---: |
| Original music | 7 | 4,052 | 3,605 | 7,664 |
| Repeated mix | 426 | 4,167 | 5,810 | 10,403 |

The modes produced identical PCM hashes for 20/25 outputs. The five differing outputs all belonged to the repeated mix. The intersection of the two failure masks still contained all 10,403 failures, with zero in overlap regions. Full-file and bounded output differed by at most 2.98e-8 on the three long-file checks. At 600 seconds the respective peak allocations were 17,420 and 572 MiB.

The [Blackwell CLI archive](results/drum-frames-20261209/cuda-cli.json.gz) uses the same converted checkpoint and five input PCM hashes. Only silence matched across hosts for the TensorFlow reference (5/25 hashes) and CUDA output (10/50 hashes). Both used TensorFlow CPU 2.18.1 with oneDNN disabled. The 19/25 versus 23/25 gap cannot isolate GPU architecture. A hash mismatch gives no error magnitude. The archive retains at most 512 failing positions per channel, so it cannot establish the complete cross-host overlap for drums or bass.

### Fixed-input replay

This diagnostic measures the repeated mix with early decoder blocks 1 and 2 widened in every stem. Its FP32 arm is a separate baseline from the public CLI. Vocal and other failures were zero throughout.

| Drum block 6 intervention | Piano | Drums | Bass | Total | Failed bass control / 76 | Failed bass regression / 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native FP32 | 437 | 4,146 | 5,857 | 10,440 | 76 | 26 |
| Native FP64 | 168 | 351 | 1,848 | 2,367 | 18 | 26 |
| Restore TF convolution | 65 | 353 | 2,516 | 2,934 | 70 | 26 |
| Restore TF normalization | 28 | 344 | 2,876 | 3,248 | 72 | 18 |
| Restore TF drum logits | 30 | 358 | 3,107 | 3,495 | 75 | 0 |

FP64 fixed 9,259 failures and introduced 1,186, a **77.3% net reduction**. All 52 Blackwell drum targets already passed under FP32 and stayed within tolerance in every arm. At frames 990–994, the same 26 bass probes failed under both native precisions. Widening block 6 introduced zero failures in this group on the 4090 and 97 on Blackwell.

Restoring TF normalization fixed 8 of the 26 relative to FP64. Restoring TF logits fixed all 26 but introduced 57 failures in the separate 76-point control group relative to FP64. Whole-track bass failures rose from 1,848 to 3,107. Optimizing the 145-point group alone would select a worse result for bass overall.

| Frames | Activation differences after TF convolution | Normalization differences after TF convolution | Logit differences after TF normalization |
| --- | ---: | ---: | ---: |
| 562–565 | 1 / 4,096 | 3,631 / 4,096 | 5,461 / 8,192 |
| 882–886 | 0 / 5,120 | 4,607 / 5,120 | 7,373 / 10,240 |
| 990–994 | 0 / 5,120 | 4,552 / 5,120 | 7,298 / 10,240 |

The TF normalization and TF head interventions produced different PCM hashes in every stem on the 4090. The next comparison should score both devices against one frozen TF output, keep a second score against each host's local reference and record the host CPU model. This would separate reference drift from changes in CUDA output. The same-device Blackwell replay remains open.

### Verification and cost

One RTX 4090 at US$0.89/hour used 399.06 controller seconds, an estimated US$0.0987 in compute before storage and request charges. The worker used PyTorch 2.8.0+cu128. Independent inventory found zero project Pods before and after, with the same Global Volume. A local process verified the artifact digest, every bundle member, device identity and paired counts, and reproduced the Actions recovery result.

[Inventory before](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48930187713) · [Capacity](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48930190004) · [Worker](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48930608851) · [Inventory after](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48930955283) · [CLI summary](results/drum-block6-20261210/rtx4090-cli-summary.json) · [Paired results](results/drum-block6-20261210/rtx4090.json) · [Provenance](results/drum-block6-20261210/rtx4090-provenance.json)

To verify the archived aggregates without GPU access, run this from the repository root at the results revision.

```bash
PYTHONPATH=runpod python - <<'PY'
import hashlib, json
from pathlib import Path
from drum_block6_result import audit
from gpu_profile import ADA

root = Path("docs/results/drum-block6-20261210")
p = json.loads((root / "rtx4090-provenance.json").read_bytes())
def checked(name, key):
    raw = (root / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == p[key]
    return json.loads(raw)

study = checked("rtx4090.json", "summary_sha256")
cli = checked("rtx4090-cli-summary.json", "cli_summary_sha256")
assert p["gpu"] == ADA and cli["source_commit"] == p["source_commit"]
scores = audit(study, cli, p["source_commit"], expected_gpu=ADA)
for mode in ("full", "bounded"):
    rows = [r for c in cli["calibration"].values() for r in c[mode].values()]
    assert len(rows) == 25 and sum(r["strict_failed_samples"] == 0 for r in rows) == 19
    assert sum(r["strict_failed_samples"] for r in rows) == 18067
print({arm: sum(v["failed"] for v in stems.values()) for arm, stems in scores.items()})
PY
```

## Reproduction

Prepare the pinned checkout and weights using the [early decoder protocol](five-stem-native-early-decoder-20261203.md#reproduction-and-evidence). Two separate CPU processes reproduced all aggregate metrics, reference hashes and waveform equality checks with PyTorch 2.8.0+cpu and TensorFlow 2.18.1.

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_drum_block6.py --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output drum-block6.json

python -m unittest discover -s runpod -p 'test_drum_block6_result.py'
```

For an authorized GPU run, enable FFT study and CLI acceptance in the manual five-stem workflow. Leave fallback and the other studies off. Select `fft64-drum-block6` for the Blackwell MIG or `fft64-drum-block6-4090` for RTX 4090 only. Recovery verifies the selected GPU, exact TF restoration, paired waveform counts and current production reference hashes. Blackwell also requires matching historical FP32 and FP64 control counts and probe peaks.
