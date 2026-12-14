# Replay the same private five-stem reference on two CUDA hosts

The [PR 83 manifest](../scripts/five_stem_reference.json) is authoritative.
Both devices receive the same 61,713,720 bytes with SHA-256
`d4c50ed8848fac3846e29e80b35ac31ac276a2c6a0acfab85c4bce5ab98a4c9f`.
A locally generated file, even with the same byte count, is unusable unless
all 25 stem digests and the complete digest match. Prior CUDA score reports
contain insufficient data for rescoring.

## Private transfer

[Paired calibration](../.github/workflows/runpod-paired.yml) uses an ephemeral
age X25519 key on its receiving runner. Only the public recipient is shared.
The CPU pool checks the vendor first. Intel candidates run the locked AVX2
capture with TF CPU 2.18.1. Only successful captures can publish an encrypted
file. The receiver takes one file, authenticates it, checks every stem and
uses that file for both workers. If no candidate reproduces the file, stop
before spending. A pull request exercises only this CPU path using a
run-specific ephemeral recipient. Manual runs also require an explicit
operator public recipient.

For a new run, keep the private key outside the checkout and retain it until
the encrypted results have been independently verified and backed up.
Use a dedicated directory on the authorized scoring host.

```bash
umask 077
work=$(mktemp -d)
uv run --no-project --with pyrage==1.3.0 python runpod/paired_pcm.py keygen "$work/receiver.agekey" > "$work/receiver.pub"
cat "$work/receiver.pub"
```

Use only the printed **public** recipient in the manual workflow on main.
The default target `cpu` needs no lease. After read-only resource checks,
CI and a separate budget approval, `pair` with `confirm_paid` selects one
4090 then one Blackwell MIG 24 GB. Single targets are for separately approved
measurements. No fallback, paid rerun or retry of Pod creation. Estimates use
a 60-minute maximum per device at $0.90/h and $0.69/h respectively. The pair
preflight requires $3 headroom. Storage and transfer charges are provider-billed.
The first device must be deleted, its artifact uploaded and all scores verified
before starting the second. Do not redispatch a failed run without checking
its provisioning receipts, live inventory and remaining approval.

Each worker receives the same verified PCM through authenticated chunked
HTTPS. The account key stays on the controller. Only mount metadata is read.
Raw files stay outside the checkout and persistent mount. The results archive
allowlist is `provision.json.age`, `paired.json.age` and `predictions.age`.
The combined report is also encrypted as `comparison.json.age`. Keep the
selected encrypted reference and both result archives before expiry
(14 days for the reference, 30 days for the device results).

## Offline verification

Use the same checkout as the measurement. Verify artifact IDs and ZIP digests
from the run. Put the selected `frozen.age` in the private work directory.
Put each device's three files under `paired-4090/` and `paired-blackwell/`.
With the CPU environment installed, run the following from the project root.

```bash
set -euo pipefail
umask 077
receive_pcm() {
  uv run --no-project --with pyrage==1.3.0 python runpod/paired_pcm.py receive "$@"
}
receive_pcm "$work/frozen.age" "$work/frozen.pcm" "$work/receiver.agekey"
for device in 4090 blackwell; do
  dir="$work/paired-$device"
  for name in provision.json paired.json; do
    receive_pcm "$dir/$name.age" "$dir/$name" "$work/receiver.agekey" --json
  done
  receive_pcm "$dir/predictions.age" "$dir.pcm" "$work/receiver.agekey" --report "$dir/paired.json"
done
uv sync --locked --group dev --group release
uv run --no-sync python scripts/paired_replay.py "$work/frozen.pcm" \
  "$work/paired-4090" "$work/paired-blackwell" --output "$work/comparison.json"
```

Each device file holds 185,141,160 bytes in manifest case order. Within
each case the streams are local TF, full FFT64 CLI and bounded FFT64 CLI.
Within a stream the five stems follow manifest order, each stereo planar
little-endian float32 at 44.1 kHz. Each CLI result is read once for both
scores. All channel samples must satisfy
`abs(output - reference) <= 1e-5 + 1e-4 * abs(reference)` against the respective
reference. No gain, alignment or sample trimming. The CPU verifier recomputes
both verdicts, their sample overlap and the cross-device differences.

Compare local and frozen scores within one host to measure reference effects.
Compare both predictions against the frozen file and directly against each
other to measure remaining device-path differences. Driver and host differences
can still confound an architectural attribution. This calibration never opens
TRIOS. It cannot authorize a weight release or replace long-file acceptance.
