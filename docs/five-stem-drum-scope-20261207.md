# Five-stem decoder precision by instrument

Changing only the four non-drum U-Nets moved drum samples across the official TensorFlow tolerance on an AMD EPYC 9V74. Across the calibration suite, 131 previous drum failures passed and 98 previously passing drum samples failed. The direction depended on the input. The original mix gained 32 drum failures (15 fixed, 47 new), while the repeated mix lost 65 (116 fixed, 51 new). Five-stem softmax and ratio-mask normalization use the other instruments' estimates when computing each separated waveform.

## AMD CPU measurements

Each variant used the same converted weights, FP64 analysis FFT and TensorFlow 2.18.1 CPU reference. A selected U-Net computed the transposed convolutions of decoder blocks 1 and 2 in FP64 in every model window. Each convolution returned FP32 to the rest of the network. The denominator and the threshold used the original per-sample tolerance of `1e-5 + 1e-4 * abs(reference)`.

| U-Nets widened | Passed stem waveforms / 25 | Failed channel samples, all stems | Original drums | Repeated drums | Drum points fixed / newly failing vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 19 | 3,842 | 938 | 1,054 | 0 / 0 |
| Drums only | 19 | 3,189 | 887 | 1,030 | 95 / 20 |
| Other four | 19 | 3,534 | 970 | 989 | 131 / 98 |
| All five | 20 | 2,900 | 922 | 981 | 205 / 116 |

All counts are per inference mode. Full-file and bounded modes gave the same table. Widening all five brought the repeated mix's piano waveform inside tolerance. Short music, silence and boundary impulses passed all five stems in all four variants. These CPU research configurations use the FFT64 baseline. The separately validated public CPU precision option also widens later operations and has its own [25/25 CPU result](five-stem-native-cpu-20261119.md).

For each fixture and mode, the trace retains every stereo coordinate where at least one arm fails. It includes the reference and all four output samples, their signed errors divided by the tolerance, and the inclusive ranges of contributing synthesis frames and model windows. All indices are zero-based. Samples on an overlap retain both contributing windows. The trace contains 996 distinct channel/sample pairs on the original mix and 1,129 on the repeated mix, per mode. Both independent processes on this host reproduced every input, reference and output PCM hash, every trace and every paired count with PyTorch 2.8.0+cpu and two PyTorch threads.

[Raw CPU report](results/drum-scope-20261207/amd-cpu.json.gz) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/5728ff93d079ce8994db90e3d13016069182d997) · [Previous Blackwell four-arm result](five-stem-native-early-decoder-blackwell-20261205.md)

## Reproduce and audit

Prepare the pinned checkpoint and upstream checkout as in the [early decoder protocol](five-stem-native-early-decoder-20261203.md#reproduction-and-evidence). Run the following commands from the repository root.

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_early_decoder.py --drum-scope --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output drum-scope.json

PYTHONPATH=runpod python - <<'PY'
import gzip, hashlib, json
from pathlib import Path
from early_decoder_result import audit

root = Path("docs/results")
raw = gzip.decompress((root / "drum-scope-20261207/amd-cpu.json.gz").read_bytes())
assert hashlib.sha256(raw).hexdigest() == "6713a3fdb26a9f176d078e843e8d09e9b062a76990c92716c0980411c172bd1b"
with gzip.open(root / "native-early-decoder-20261205/cuda-cli.json.gz") as f:
    cli = json.load(f)
print(audit(json.loads(raw), cli, device="cpu",
            commit="5728ff93d079ce8994db90e3d13016069182d997", drum_scope=True))
PY
```

## Blackwell comparison

One RTX PRO 6000 Blackwell MIG 24 GB completed all four variants. Recovery reproduced the December 5 baseline and all-stems controls, including each stem's output hashes. Full-file and bounded modes agreed on all counts below, and their drum traces matched point for point.

| U-Nets widened | Passed / 25 | Failed channel samples | Original drums | Repeated drums | Repeated bass | Drum points fixed / newly failing vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 23 | 270 | 0 | 56 | 214 | 0 / 0 |
| Drums only | 22 | 142 | 6 | 80 | 56 | 25 / 55 |
| Other four | 23 | 259 | 0 | 42 | 217 | 26 / 12 |
| All five | 23 | 74 | 2 | 72 | 0 | 27 / 45 |

The other-four variant gave the fewest drum failures (42) and left 217 bass samples outside tolerance. Widening all five brought bass inside tolerance on every input. Of the 74 remaining drum failures, 29 had already failed at baseline and 45 were newly failing relative to baseline. Vocals, piano and other passed across all four variants.

### Where the 74 drum samples occur

Frame, window and sample indices are zero-based. A range includes both ends and can contain passing samples.

| Input, channel | Model window | Sample span | Contributing frames | Failed samples | Worst error / tolerance |
| --- | ---: | --- | --- | ---: | ---: |
| Original, right | 0 | 323606–323607 | 317–320 | 2 | 1.023 |
| Repeated, right | 0 | 291402–291411 | 285–288 | 6 | 1.180 |
| Repeated, left | 0 | 423256–423269 | 414–417 | 14 | 1.216 |
| Repeated, left | 1 | 574773–574827 | 562–565 | 52 | 1.325 |

All 52 failures in the last row draw on the same four synthesis frames. Of those, 26 passed with native precision, drums widened alone, and the other four widened alone. They crossed the threshold only when both groups were widened. The two original-mix failures also occurred with drums widened alone.

The signed errors allow a second check before attributing the 26 crossings to a nonlinear interaction. At each of the 52 locations, predict the all-stems signed error ratio by adding the drums-only and other-four ratios and subtracting the native ratio. This additive prediction exceeds tolerance at all 52, including all 26 joint-only crossings. Its largest absolute difference from the observed all-stems ratio is 0.0071 tolerance units across the 52 points (median 0.0010). The two groups' small shifts therefore suffice to predict the threshold crossings at these locations. The trace does not isolate the operation that produced each shift.

A targeted next experiment can hold the encoder and spectrum fixed in window 1, substitute the official drum and non-drum logits separately before softmax, and compare the resulting masks and signed errors at those 52 coordinates. Recheck the entire bass waveform and all five stems with each intervention.

The public FFT64 CLI remained at 23/25 per mode. CUDA TRIOS stayed unopened and five-stem weights remain research-only. The controller recorded 399.19 seconds at US$0.69/hour, approximately US$0.0765 in compute. The estimate excludes storage and request charges. The post-run inventory found zero project Pods and the same existing Global Volume.

[GPU run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/47673290313) · [Post-run inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/47674110315) · [Four-arm GPU trace](results/drum-scope-20261207/blackwell.json.gz) · [CLI calibration](results/drum-scope-20261207/cuda-cli.json.gz) · [Run identity, checksums and independent recovery](results/drum-scope-20261207/blackwell-provenance.json)

To replay the GPU evidence from the repository root with Python's standard library, run the following command.

```bash
PYTHONPATH=runpod python - <<'PY'
import gzip, hashlib, json
from pathlib import Path
from early_decoder_result import audit
root = Path("docs/results/drum-scope-20261207")
p = json.loads((root / "blackwell-provenance.json").read_text())
def load(name):
    raw = gzip.decompress((root / name).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == p["sha256_uncompressed"][name]
    return json.loads(raw)
summary = audit(load("blackwell.json.gz"), load("cuda-cli.json.gz"),
                device="cuda", commit=p["source_commit"], drum_scope=True)
assert summary == p["summary"]
print(summary)
PY
```
