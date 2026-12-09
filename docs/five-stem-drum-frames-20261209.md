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

## Blackwell MIG 24 GB

All 221 bass regressions from the previous whole-window intervention came from the other 508 frames. Substituting only frames 562–565 fixed all 52 target drum samples and introduced zero failing samples in any stem of the repeated mix. The experiment reproduced the reference, baseline and whole-window waveforms from the previous Blackwell run by hash.

| TF drum logits replaced | Target failures / 52 | Peak target error / tolerance | Entire mix drum failures | Entire mix bass failures |
| --- | ---: | ---: | ---: | ---: |
| None | 52 | 1.3247 | 72 | 0 |
| Whole window | 0 | 0.4101 | 46 | 221 |
| Frames 562–565 | **0** | 0.4101 | **20** | **0** |
| Other 508 frames | 52 | 1.3247 | 98 | 221 |

Vocals, piano and other passed in every arm. After the four-frame substitution, the remaining 20 drum failures were in the first model window, comprising 14 left-channel samples supported by frames 414–417 and six right-channel samples supported by frames 285–288.

The complement reproduced the exact coordinates of all 26 newly failing drum samples and all 221 newly failing bass samples. All were outside the sample range that frames 562–565 can affect. The table gives the first and last contributing synthesis frames for each group.

| Channel | Contributing frames | New bass failures | New drum failures |
| --- | --- | ---: | ---: |
| Right | 669–672 | 0 | 3 |
| Left | 882–885 | 67 | 23 |
| Left | 883–886 | 9 | 0 |
| Left | 990–993 | 119 | 0 |
| Right | 991–994 | 26 | 0 |

Comparing stereo coordinates against the public FFT64 CLI, 119 of those 221 bass failures also failed in the public CLI. The other 102 coordinates passed there. The frame intervention uses official TensorFlow logits at known calibration coordinates. A native candidate still needs a rule that works across inputs and preserves bass. A subsequent decoder comparison can use frames 562–565 as a drum correction control and frames 882–886 and 990–994 as bass regression controls.

The separate production CLI evaluation passed 23/25 in both full-file and bounded modes, and the CUDA TRIOS gate stayed closed. The paid workflow records a numerical rejection for the CLI. The four-arm experiment and its post-deletion recovery completed. One Blackwell MIG at US$0.69/hour used 483.97 controller seconds, an estimated US$0.0928 in compute. Independent inventory confirmed zero project Pods and the same Global Volume.

[Paid run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48283695669) · [Post-run inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48285207048) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/3b1563c7c1b3c95b0af133039a7d98baa37dfdd7) · [Raw paired Blackwell samples](results/drum-frames-20261209/blackwell.json.gz) · [Production CLI results](results/drum-frames-20261209/cuda-cli.json.gz) · [Hashes, frame groups and cost](results/drum-frames-20261209/blackwell-provenance.json)

The paired counts can be reproduced from the two committed archives.

```bash
PYTHONPATH=runpod python - <<'PY'
import gzip, json
from pathlib import Path
from drum_frames_result import audit

root = Path("docs/results/drum-frames-20261209")
study, cli = [json.loads(gzip.decompress((root / filename).read_bytes()))
              for filename in ("blackwell.json.gz", "cuda-cli.json.gz")]
print(json.dumps(audit(study, cli, cli["source_commit"]), indent=2))
PY
```
