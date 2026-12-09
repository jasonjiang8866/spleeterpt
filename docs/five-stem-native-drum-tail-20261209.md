# Can native drum decoder precision reproduce the four-frame correction?

The [four-frame Blackwell intervention](five-stem-drum-frames-20261209.md#blackwell-mig-24-gb) corrected 52 drum coordinates by substituting official TensorFlow logits. This experiment uses native PyTorch throughout inference. In every model window, all five stems use FP64 transpose convolutions in decoder blocks 1 and 2. Two additional independent switches widen the drum branch's block 6 transpose convolution and its output convolution. Each widened operation returns FP32 before the following operation. All arms use FFT64.

The score covers every stereo sample in five calibration inputs, five stems, and both full-file and bounded execution. Each output passes when all samples meet `abs(candidate - reference) <= 1e-5 + 1e-4 * abs(reference)`. Fixed and introduced counts compare exactly matched stem, channel and sample coordinates to the early-only arm. The worker verifies per-stem PCM hashes and every failed coordinate locally. It also compares paired reference/output values at 52 drum targets, 20 other drum failures and 221 bass regression coordinates frozen from the earlier Blackwell experiment. Those coordinates only enter scoring. The exported report contains aggregate counts, peak ratios and a reference digest. The independent production CLI measurement controls access to the TRIOS holdout.

## AMD CPU

Both execution modes produced the counts below. Two separate processes reproduced all case records, including hashes, sample coordinates and probe values. Reference and early-only waveform hashes also matched the previously archived AMD controls for all five inputs.

| Additional drum operation in FP64 | Passing outputs / 25 | Failed stereo samples | Fixed | Introduced | Failed drum targets / 52 | Failed bass probes / 221 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 20 | 2,900 | 0 | 0 | 0 | 0 |
| Block 6 | 19 | 1,529 | 2,155 | 784 | 0 | 0 |
| Output convolution | 20 | 2,783 | 694 | 577 | 0 | 110 |
| Both | 19 | 794 | 2,590 | 484 | 0 | 0 |

With both operations widened, total failed coordinates fell by 2,106 while the repeated mix acquired a piano failure. The 52 drum targets passed under every CPU arm, so this CPU run cannot establish a repair of the previously failing Blackwell drums. These four experimental arms have a different decoder configuration from the public CLI.

[CPU aggregate metrics](results/native-drum-tail-20261209/amd-cpu-summary.json) · [Measured source](https://github.com/jasonjiang8866/spleeterpt/commit/bde7178a858094e650a061e3223932aa5ea00bc1)

## Reproduction

Use the pinned [weights and upstream checkout](five-stem-drum-logits-20261207.md#reproduction). For the paid manual workflow select FFT study, CLI acceptance and `fft64-drum-tail`. The native screen requires a Blackwell MIG 24 GB.

```bash
TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  uv run --no-sync python scripts/study_native_drum_tail.py --device cpu \
    --weights /tmp/weights --upstream-root /tmp/upstream --output native-drum-tail.json

python -m unittest discover -s runpod -p 'test_native_drum_tail_result.py'
```

## Blackwell MIG 24 GB

Widening the sixth drum transpose convolution recovered 49 of the 52 target drum coordinates on the repeated mix. The remaining three reached 1.053 times the allowed error. All five stems on the original mix then passed, including the two drum coordinates that failed under the early-only arm. The same operation introduced 103 bass failures on the repeated mix. Across the five calibration inputs it still passed 23/25 outputs. Full-file and bounded execution agreed on every aggregate in the table.

| Additional drum operation in FP64 | Passed / 25 | All failed samples | Fixed / introduced vs early-only | Original drum failures | Repeated drum failures | Repeated bass failures | Target drum failures / 52 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 23 | 74 | 0 / 0 | 2 | 72 | 0 | 52 |
| Block 6 | 23 | 172 | 59 / 157 | 0 | 69 | 103 | 3 |
| Output convolution | 22 | 137 | 6 / 69 | 13 | 88 | 36 | 52 |
| Both | 23 | 538 | 11 / 475 | 0 | 168 | 370 | 49 |

The block-6 arm fixed eight of the other 20 previously failing repeated-mix drum coordinates. Its 69 remaining drum failures comprise 15 earlier failures and 54 newly failing coordinates. Of the 103 new bass failures, 97 were at previously identified coordinates supported by frames 990–994. The other six were outside the 221 frozen bass coordinates. All 76 monitored bass coordinates supported by frames 882–886 passed across the four arms. Vocals, piano, other and all five stems of the three shorter or synthetic controls passed throughout.

Widening the output convolution along with block 6 left 49 of the 52 targets over tolerance. It also produced 370 repeated-mix bass failures, the largest count in this comparison. A follow-up can freeze the input to drum block 6 and compare its native FP32 and FP64 outputs against the official TF operation on that same input. Measuring the error before activation, after normalization and at the ratio masks in the 562–565 and 990–994 frame groups would test where the drum improvement and bass regression first diverge. A release candidate still needs the full calibration and independent holdout.

The [fixed-input Intel follow-up](five-stem-drum-block6-20261210.md) measures this boundary and reports drum and bass mask errors in all three frame groups.

### Production status and recovery

The separately measured public FFT64 CUDA CLI passed 23/25 outputs in each mode. Its five input hashes, 25 TF reference hashes and 50 output hashes matched the previous Blackwell CLI archive. CUDA TRIOS stayed sealed. GitHub Actions recorded a numerical rejection for production acceptance. The worker completed the four native arms, deleted the Pod, and recovered the exported metrics. A second process verified the download digest, all bundle members and the aggregate accounting against the production references.

One MIG at US$0.69/hour used 348.98 controller seconds, an estimated US$0.0669 in compute. Independent inventory found zero project Pods before the run and after cleanup, with the same Global Volume.

[Paid run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48289274369) · [Running worker](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48289545536) · [Post-run inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/48290431336) · [Blackwell aggregate metrics](results/native-drum-tail-20261209/blackwell-summary.json) · [Provenance and costs](results/native-drum-tail-20261209/blackwell-provenance.json)

To check the exported counts after the Actions artifact expires, use the archived production references with the same hashes.

```bash
PYTHONPATH=runpod python - <<'PY'
import gzip, hashlib, json
from pathlib import Path
from native_drum_tail_result import audit

root = Path("docs/results")
data = root / "native-drum-tail-20261209"
provenance = json.loads((data / "blackwell-provenance.json").read_bytes())
raw = (data / "blackwell-summary.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == provenance["summary_sha256"]
cli = json.loads(gzip.decompress((root / "drum-frames-20261209/cuda-cli.json.gz").read_bytes()))
scores = audit(json.loads(raw), cli, provenance["source_commit"])
assert scores["full"] == scores["bounded"]
print({arm: (v["passed"], v["failed_samples"]) for arm, v in scores["full"].items()})
PY
```
