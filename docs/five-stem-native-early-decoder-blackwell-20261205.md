# Native five-stem decoder precision on Blackwell

Widening the first two decoder convolutions together brought the entire repeated-mix bass waveform inside the official TensorFlow tolerance. It also caused two drum samples on the original mix to cross that tolerance. Both the baseline and this variant passed **23 of 25** stem/fixture comparisons per inference mode. The five-stem CUDA release gate remains closed.

## Four variants on the same GPU

One RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb ran all four variants on the five frozen calibration inputs in full-file and bounded modes. PyTorch 2.8.0+cu128 used the existing FFT64 analysis path. The selected transposed convolutions used FP64 in every window of all five U-Nets and returned FP32 to the next operation. The official TensorFlow 2.18.1 CPU reference was computed on the GPU host. Each channel sample had to satisfy `abs(output - reference) <= 1e-5 + 1e-4 * abs(reference)`.

The table shows counts per mode. Both modes gave the same counts. The short mix, silence and boundary impulses passed every stem in every variant. Across all five inputs, the decoded inputs, reference waveforms and baseline outputs in both modes reproduced the archived Blackwell CLI PCM hashes.

| FP64 decoder convolutions | Passed / 25 | Failed channel samples | Original mix, drums | Repeated mix, drums | Repeated mix, bass | Failed / 199 frozen bass points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 23 | 270 | 0 | 56 | 214 | 199 |
| Block 1 | 22 | 134 | 3 | 51 | 80 | 60 |
| Block 2 | 22 | 72 | 14 | 40 | 18 | 0 |
| Both | 23 | 74 | 2 | 72 | 0 | 0 |

**Block 2 alone** fixed all 199 frozen left-bass failures. Another 18 bass samples on the repeated mix exceeded tolerance, and the original mix acquired 14 drum failures. **Both blocks together** passed all five bass waveforms. On the repeated mix this fixed 199 target failures and 42 other failures, while introducing 43 failures outside the targets. The worst drum error on that mix grew from 1.187 to 1.325 times the tolerance. The remaining 74 failures across the calibration set were all drums.

On the [Intel comparison](five-stem-native-early-decoder-20261203.md), both blocks gained a piano waveform and improved the pass count from 19/25 to 20/25. On Blackwell they exchanged a bass failure for a drum failure. The candidates remain experimental. The next diagnostic is to trace the drum errors on both mixes while checking whether the bass improvement survives. The five-stem mask calculation normalizes across instruments, so any stem-specific intervention still requires a full five-stem replay.

## Evidence and reproduction

The [GPU run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/47496854318) used source `f6e23e67422145552382724df3967333e32d5607`. The worker completed the four-arm screen, and the workflow recorded the public CLI calibration rejection. The CUDA TRIOS holdout remained unopened. The downloaded ZIP matched GitHub's SHA-256. The repository's verifier reopened the tar archive after Pod deletion, validated every member and reproduced the same summary locally and in GitHub Actions.

The controller measured 1,419.23 seconds including startup and cleanup. At US$0.69/hour the estimated compute cost was US$0.2720. The [post-run inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/47498975128) found zero owned Pods and the same existing Global Volume. The estimate excludes persistent storage and request charges.

[Native waveforms' metrics, hashes and paired transitions](results/native-early-decoder-20261205/native-early-decoder.json.gz) · [Public CLI metrics](results/native-early-decoder-20261205/cuda-cli.json.gz) · [Run identity, recovery and checksums](results/native-early-decoder-20261205/provenance.json)

To verify the archived counts from the repository root with Python's standard library, run the following command.

```bash
PYTHONPATH=runpod python - <<'PY'
import gzip, json
from pathlib import Path
from early_decoder_result import audit

root = Path("docs/results/native-early-decoder-20261205")
with gzip.open(root / "native-early-decoder.json.gz", "rt") as f:
    study = json.load(f)
with gzip.open(root / "cuda-cli.json.gz", "rt") as f:
    cli = json.load(f)
print(audit(study, cli, device="cuda", commit="f6e23e67422145552382724df3967333e32d5607"))
PY
```
