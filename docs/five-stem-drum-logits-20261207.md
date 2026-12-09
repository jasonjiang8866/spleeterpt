# Drum logits in the second five-stem model window

The Blackwell experiment follows 52 left-channel samples in the repeated music fixture. All 52 failed when the first two decoder convolutions were widened in every U-Net. They share synthesis frames 562–565. The AMD CPU replays the same five widened output waveforms as its previous run, but all 52 coordinates already pass on AMD. [Frozen coordinates and previous experiment](five-stem-drum-scope-20261207.md).

Each arm runs the full repeated mix with the widened decoder. In window index 1, the official TensorFlow decoder receives the six native encoder tensors for each stem and the same input magnitude. The experiment replaces selected U-Net outputs just before the five-stem softmax. It observes the actual logits, softmax probabilities and final ratio masks in the four left-channel frames, scores every sample of all five waveforms against the official graph, and verifies bitwise identity outside the window's synthesis support. A fifth arm uses the official graph's masks on the same five substituted logits, magnitude and FFT64 carrier.

## AMD EPYC 9V74

| Window intervention | Target failures / 52 | Peak target error / tolerance | Entire mix drum failures | Bass failures | Piano failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Widened candidate | 0 | 0.5933 | 981 | 419 | 0 |
| TF drum logits | 0 | 0.1798 | 903 | 364 | 1 |
| TF other four logits | 0 | 0.7462 | 1,022 | 823 | 14 |
| TF all five logits | 0 | 0.3246 | 903 | 364 | 0 |
| TF all five logits and ratio masks | 0 | 0.3248 | 903 | 364 | 0 |

Vocals and other passed throughout. Replacing only the other four logits left the drum logits bit-identical while changing the drum softmax by up to 4.35e-5 and the final drum ratio mask by up to 4.94e-5. The two CPU processes agreed on every waveform hash, signed target ratio, threshold transition and stage measurement. These are full-file calibration interventions. The published CPU CLI has a separate precision profile.

[Raw AMD CPU result](results/drum-logits-20261207/amd-cpu.json.gz) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/7449ae619d76823349af0fbb32810e8395943d1c)

## Reproduction

Prepare the pinned weights and upstream checkout as in the [early decoder protocol](five-stem-native-early-decoder-20261203.md#reproduction-and-evidence). Run from the repository root.

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_drum_logits.py --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output drum-logits.json
```

On the manual five-stem workflow, select FFT study, CLI acceptance and profile `fft64-drum-logits`. This requests the same FFT64 CLI validation and one additional Blackwell-only experiment. The recovery audit compares the candidate against the archived Blackwell waveforms and the 52 paired reference and output samples, then checks intervention scope and recomputes the signed errors.

## Blackwell MIG 24 GB

On the same Blackwell MIG model, the widened candidate reproduced all five archived reference and candidate PCM hashes and all 52 signed drum errors. Substituting only the official drum logits cleared all 52 frozen failures. The other four logits alone cleared four. Substitution covered the entire second model window. Stage observations below cover its four contributing frames on the left channel.

| Window intervention | Target failures / 52 | Peak target error / tolerance | Entire mix drum failures | Drum samples fixed / introduced | Entire mix bass failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Widened candidate | 52 | 1.3247 | 72 | — | 0 |
| TF drum logits | 0 | 0.4101 | 46 | 52 / 26 | 221 |
| TF other four logits | 48 | 1.2859 | 71 | 4 / 3 | 0 |
| TF all five logits | 0 | 0.3699 | 41 | 52 / 21 | 110 |
| TF all five logits and ratio masks | 0 | 0.3701 | 41 | 52 / 21 | 110 |

Vocals, piano and other passed for the whole repeated mix in every arm. The 20 pre-existing drum failures outside the second window remained bit-identical. They comprise 14 left-channel samples supported by frames 414–417 and six right-channel samples supported by frames 285–288. The 41 failures with all logits substituted comprise those 20 and 21 newly failing drum samples inside the window.

Replacing only the other four logits kept every observed drum logit identical. It changed 3,307 drum softmax values in the four left-channel frames (maximum absolute change 3.24e-5) and 2,471 final drum ratio-mask values (5.65e-5). Given identical substituted logits for all stems, switching the ratio-mask path to TensorFlow changed the signed waveform errors at the 52 anchors by at most 0.00291 tolerance units. The two mask paths gave the same failure counts. The largest absolute residual between the observed all-logit target response and the sum of the two single-group changes was 0.00870 tolerance units.

The public FFT64 CLI separately passed 23/25 calibration comparisons in both full-file and bounded modes. The repeated mix had 56 drum and 214 bass failures in both modes. Calibration kept the CUDA TRIOS holdout closed. The experimental window substitutions were run on the full-file repeated mix only. Five-stem weight publication remains gated.

The next discriminating control is to substitute drum logits only in frames 562–565 and, separately, in the complementary part of the same window. Count which intervention restores the 52 anchors and where the 221 bass failures appear. This can distinguish local cross-stem competition from changes elsewhere in the window before selecting a native decoder operation to test.

One GPU was rented for 377.91 controller seconds at US$0.69/hour, an estimated US$0.0724 of compute. Actions and a fresh local recovery both verified the bundle. A separate inventory found zero project Pods and the same Global Volume after cleanup.

[Paid run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/47676446695) · [Post-run inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/47677208235) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/d3d29fb3ade80ce7627fd2b62912e62e0af6e878) · [Raw Blackwell interventions](results/drum-logits-20261207/blackwell.json.gz) · [Production CLI measurements](results/drum-logits-20261207/cuda-cli.json.gz) · [Run identity and costs](results/drum-logits-20261207/blackwell-provenance.json)

Recompute the arm table from the checked-in reports:

```bash
PYTHONPATH=runpod python - <<'PY'
import gzip, json
from pathlib import Path
from drum_logits_result import audit

root = Path("docs/results/drum-logits-20261207")
study = json.loads(gzip.decompress((root / "blackwell.json.gz").read_bytes()))
cli = json.loads(gzip.decompress((root / "cuda-cli.json.gz").read_bytes()))
print(json.dumps(audit(study, cli, cli["source_commit"]), indent=2))
PY
```
