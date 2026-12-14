# Five-stem calibration with a frozen TensorFlow reference

Two Intel hosts independently generated the same 61,713,720-byte TensorFlow
reference. The opt-in CPU CLI passed **25/25** waveforms against both the
frozen and host-local TensorFlow outputs on each host. Default CPU inference
passed **19/25** in all four comparisons. Changing only the reference changed
the verdict at 2,319 channel samples on the 8573C and 1,913 on the 6973P-C.
The same six waveforms failed. An AMD EPYC 9V45 failed to regenerate the
pinned bytes and produced **no paired scores**.

The [previous CUDA runs](five-stem-drum-block6-20261210.md#rtx-4090) scored RTX 4090
and Blackwell MIG against different local TF outputs. Their archives lack the
complete calibration PCM needed for a new score. The CPU results below measure
sensitivity to the reference on two CPU hosts. They cannot explain the GPU gap.

## Paired measurements on Intel Xeon Platinum 8573C

Each input passes through each CLI mode once. The scorer reads the resulting
stereo float WAV once and scores that exact array twice. Both scores use the
existing pointwise rule `abs(output - reference) <= 1e-5 + 1e-4 * abs(reference)`
with each reference's own amplitude. A waveform passes when every channel
sample passes. The ratio below divides each absolute error by its own tolerance.

| Full-track CPU mode | Passed vs frozen | Passed vs local | Peak ratio vs frozen | Peak ratio vs local | Failed both | Frozen only | Local only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 19/25 | 19/25 | 2.0951 | 2.0692 | 2,666 | 1,073 | 1,246 |
| `--five-stem-cpu-precision` | 25/25 | 25/25 | 0.8933 | 0.9216 | 0 | 0 | 0 |

The table below counts failed channel samples in the default run. All
other case and stem combinations passed. The repeated mix reuses the
original recording, so these counts describe calibration coverage.

| Input | Stem | Frozen | Local | Both | Frozen only | Local only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Piano | 2 | 5 | 1 | 1 | 4 |
| Original | Drums | 699 | 813 | 651 | 48 | 162 |
| Original | Bass | 1,350 | 1,601 | 1,121 | 229 | 480 |
| Repeated | Piano | 20 | 22 | 19 | 1 | 3 |
| Repeated | Drums | 637 | 717 | 480 | 157 | 237 |
| Repeated | Bass | 1,031 | 754 | 394 | 637 | 360 |

Only the five silence hashes matched between references. Peak absolute
reference drift was 7.093e-6 on drums, or 0.5680 of the frozen tolerance
at the worst coordinate. The largest precision-mode ratio under either
reference occurred on the repeated piano.

[Measured code](https://github.com/jasonjiang8866/spleeterpt/commit/e8bc5aad1c6117947e22220a86bef2c697fd5715) ·
[Per-stem metrics and hashes](results/frozen-reference-20261215/intel-cpu.json) ·
[Reference manifest](../scripts/five_stem_reference.json)

## Independent CPU replay

The [GitHub runner](https://github.com/jasonjiang8866/spleeterpt/actions/runs/49340893368)
reported Intel Xeon 6973P-C. Its 25 host-local TF hashes also matched those of
the 8573C. Across the two CLI modes only the ten silent PyTorch output hashes
matched across CPUs. The default CLI failed on piano, drums and bass in the two
music cases on both hosts. The CPU precision option passed every check despite
the differences in output bytes.

| 6973P-C CPU mode | Passed vs frozen | Passed vs local | Peak ratio vs frozen | Peak ratio vs local | Failed both | Frozen only | Local only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 19/25 | 19/25 | 2.0732 | 2.0473 | 2,672 | 714 | 1,199 |
| Precision | 25/25 | 25/25 | 0.9158 | 0.9441 | 0 | 0 | 0 |

[6973P-C measurements](results/frozen-reference-20261215/intel-6973p-c.json)
were extracted unchanged from artifact `16785415552` after verifying ZIP SHA-256
`f3ac5974612a1c806a3966f069140f9b71fff02d86d34a10e27932eced746063`.

With AVX2 capped, a [four-setting probe](https://github.com/jasonjiang8866/spleeterpt/commit/23aa2a94d0bbdea3298281f459bb5cbf6717824b)
compared one and two intra-op threads with the TensorFlow oneDNN graph
optimizations off and on. Each table entry is the first 12 hex digits of
the complete PCM digest. Only the original two-thread, optimizations-off
capture is used for scoring.

| TF_ENABLE_ONEDNN_OPTS | Intra-op threads | 8573C | 6973P-C |
| ---: | ---: | --- | --- |
| 0 | 2 | `d4c50ed8848f` | `d4c50ed8848f` |
| 0 | 1 | `60d1f0311311` | `60d1f0311311` |
| 1 | 2 | `c27ee0213641` | `3190cadf3008` |
| 1 | 1 | `c27ee0213641` | `aa90bf89dacc` |

The [AMD 9V45 run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/49340190381)
stopped at the original two-thread reference check. The other three settings
were measured on the two Intel hosts only. Regeneration is host-dependent.
No conclusion about AMD inference accuracy follows from that failure.

## How the reference is fixed

Both processes use the same pinned upstream graph, official checkpoint,
decoded inputs and TensorFlow CPU 2.18.1 with `TF_ENABLE_ONEDNN_OPTS=0`.
Only the capture process sets `ONEDNN_MAX_CPU_ISA=AVX2`. This gives a
common instruction-set target for the experiment. The local TF process
and the CLI keep their usual instruction sets. On this Intel host, separate
verbose TF runs reported AVX2 for capture and AVX-512 for the local run,
with oneDNN GEMM calls in both. The flag alone cannot guarantee reproducibility.

The manifest pins the 61,713,720 bytes of planar little-endian float32 PCM,
the five input hashes, and each case and stem hash. The file follows the
manifest's case order, then instrument order, then left and right channels.
Capture rejects different bytes before writing a file. Replay verifies the
entire file again before inference. Keep the file private outside the
repository. A host that cannot regenerate it needs an authorized private
copy with exactly the pinned digest. Never substitute its local TF output.

## Reproduce the comparison

Use a clean checkout, Linux x86-64 and uv 0.13.4. The two commands run
in separate processes so the ISA cap applies only to capture.

```bash
set -euo pipefail
work=$(mktemp -d)
git clone -q https://github.com/deezer/spleeter.git "$work/upstream"
git -C "$work/upstream" checkout -q --detach c8854001ac8acad34a9bc2bd15f28475541828b1
uv sync --locked --python 3.12 --group dev --group release
export TF_ENABLE_ONEDNN_OPTS=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
unset DNNL_MAX_CPU_ISA ONEDNN_MAX_CPU_ISA
uv run --no-sync python scripts/prepare_five_stem.py --work "$work/weights"
args=(--upstream-root "$work/upstream" --weights "$work/weights" --reference "$work/frozen.pcm")
ONEDNN_MAX_CPU_ISA=AVX2 uv run --no-sync python scripts/compare_five_stem_reference.py fingerprint \
  --upstream-root "$work/upstream" --weights "$work/weights"
ONEDNN_MAX_CPU_ISA=AVX2 uv run --no-sync python scripts/compare_five_stem_reference.py freeze "${args[@]}"
uv run --no-sync python scripts/compare_five_stem_reference.py cpu "${args[@]}" --output "$work/paired.json"
```

The [CPU replay workflow](../.github/workflows/five-stem-reference.yml) checks
regeneration on a separate runner. Its pull-request survey reports the CPU
and digest even on a mismatch. A mismatch skips both scoring and the paired
artifact, with an explicit warning. A manual replay requires a match. Both
`freeze` and the scoring commands reject a mismatched file. A successful
survey alone says nothing about inference.

For a future CUDA comparison, use the same verified file on both GPU hosts,
a CUDA-enabled PyTorch build and the `cuda` action in place of `cpu`. It invokes
the production FFT64 full-file and bounded CLIs. Compare the frozen scores
across hosts and the local scores within each host. Record CPU and GPU
identities alongside the output hashes.

This calibration-only experiment never opens TRIOS, changes the release
gate or provisions a GPU. The existing long-audio and holdout checks still
apply. Five-stem weights remain research-only.

For private cross-host delivery, full prediction retention and independent
CPU replay, see [the paired calibration protocol](five-stem-private-pair.md).
