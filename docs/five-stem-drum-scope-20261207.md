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

The manual five-stem workflow accepts `cuda_drum_scope=true` with `cli_acceptance=true`, `cuda_cli_profile=fft64`, `fft_batch_study=true` and the existing paid confirmation. The comparison requires the same Blackwell MIG 24 GB class and excludes the 4090 fallback. Recovery verifies both controls against the December 5 archive, including all five stem waveforms' hashes in both inference modes. The baseline must also reproduce the archived multi-window drum coordinates. On that GPU the all-stems control had **2 original and 72 repeated** drum failures. The AMD measurements above cannot determine which U-Net changes account for those specific GPU errors.

The screen leaves the release decision with the public CLI protocol. A candidate must pass 25/25 in both modes, long-file waveform and memory checks, then the frozen CUDA TRIOS holdout.
