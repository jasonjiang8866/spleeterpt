# Private calibration via the existing Global Volume

[Three 4090 starts and cleanup (Chinese)](../docs/results/precision-relay-20261228/4090-startup.html) ·
[Attempts 4 and 5 and the regional availability checks](../docs/results/precision-relay-20261228/capacity.html) ·
[Attempt 7 and the CUDA checks](../docs/results/precision-relay-20261229/cuda-preflight.html) ·
[Run 8 and the synthetic inverse FFT control](../docs/results/precision-relay-20261229/cuda-pair-8.html)

The [CUDA precision pair](../.github/workflows/runpod-cuda-precision.yml)
can accept one upload from the operator. The 4090 writes an encrypted object
after validating its own measurement. The Blackwell MIG reads it on a separate
mount after the first Pod has been deleted. No additional Pod is provisioned.
Leaving `upload_commitment` empty keeps the signed private storage path.

## Verify the validation snapshot

Both the Pod and the runner require the 50-file validation snapshot from
[CUDA calibration](../docs/results/cuda-precision-20261124/provenance.json)
and the [separator benchmark](../docs/results/separator-benchmark-41277234620.json).
The [500-file training snapshot](../docs/results/convergence-preflight-41290451685.json)
has a different digest. The offline workflow tests check both pins against
archived receipts before contacting the provider.

The third attempt stopped at `snapshot`. The incorrect pin would reject the
historical validation receipt, but that run did not identify the first failing
check. With the relay, `snapshot` now checks the mount. The subsequent stages
`snapshot-provenance`, `snapshot-manifest`, `snapshot-receipt` and
`snapshot-digest` distinguish reading the metadata, reconstructing the
validation manifest, comparing the exact receipt bytes and checking SHA-256.
The worker reads only `musdb18/provenance.json` and `snapshot.json` below
`/global/step90-validation-v1` for this check. Any failure keeps upload closed.

## Before dispatch

Check the [read-only catalog](../.github/workflows/five-stem-capacity.yml).
The advisory field `precision_pair.both_quoted_with_regions` requires a
qualifying quote and a nonempty list of eligible regions for each device.
A top-level LOW label with an empty list is reported as `no-eligible-regions`.
The two devices can use different regions. This flag does not reserve capacity,
check budget or authorize a launch. The paid controller checks both quotes
again before provisioning.

Use an approved machine with Python 3.10–3.12 on Linux or macOS, a private
directory outside the checkout and an HTTPS route to the RunPod HTTP proxy.
The sender uses the system trust store, checks TLS and supports an HTTP CONNECT
proxy configured through `HTTPS_PROXY`. Do not dispatch if uploads are blocked.
Make sure live GitHub Actions logs are available. No provider credential is
needed on the sender.

RunPod [automatically supplies a Pod-scoped key](https://docs.runpod.io/pods/templates/environment-variables)
under the same environment variable name as the runner's account credential.
The controller never sends the account key. The precision launcher unsets the
Pod variable before cloning. The HTTP worker also excludes it and the result
token from all child environments. Keep the study's independent rejection of
either credential.

From the checkout, verify the private bundle and prepare a fresh ticket.

```bash
umask 077
python3 runpod/precision_sender.py prepare ../precision.bundle ../upload.ticket
```

Only the printed commitment belongs in `upload_commitment`. Keep the ticket
file private. Never put the bundle, ticket, private URLs or keys into Git,
workflow inputs, chat or logs. Preparation does not call the provider.

## One approved run

1. Verify the intended commit on main, account headroom, capacity and the
   operator's availability. Dispatch manually on main with the public commitment
   and paid confirmation. The workflow allows one attempt on each device,
   no fallback, up to 60 minutes each. The approved rates are at most
   $0.90/hour for the 4090 and $0.69/hour for Blackwell MIG 24 GB.
   The pair alone can use $1.59 of $3. Count earlier attempts against any
   cumulative limit before allowing for transfer, storage and cleanup.
   Provider billing can lag. The workflow does not meter earlier attempts.
2. Verify the Actions run ID and full commit SHA on that run. Get the 4090
   Pod ID from the authenticated live job log only. Wait for
   `Ready for the private calibration upload`. Do not trust an endpoint
   supplied by a third party. The worker must complete environment setup,
   snapshot checks, CUDA device validation, policy tests and model preparation
   before the upload opens. The controller allows ten minutes from launch,
   and the worker waits at most seven minutes once it requests the bundle.
   The earlier deadline wins. The Blackwell key transfer has the same setup
   gate and a four-minute worker wait.
3. Use the verified values as shell variables and send once.

```bash
python3 runpod/precision_sender.py send ../precision.bundle ../upload.ticket \
  "$POD_ID" --experiment "${RUN_ID}-1" --commit "$MAIN_SHA"
```

The sender checks the public run, commit and commitment before sending any
private bytes. The upload ticket cannot fetch results. Retire the ticket
after the attempt. If transfer fails, stop and verify cleanup. Never re-run
a paid job to recover this handoff.

## Evidence and recovery

On [attempt 7](https://github.com/jasonjiang8866/spleeterpt/actions/runs/52407309041)
the 4090 passed snapshot verification and imports, then stopped at
`cuda (signal unknown)`. At `d710541`, the worker had one marker from the
start of the hardware check through creation of the temporary workspace.
The original failure cannot be attributed to a specific check. No private
upload or Blackwell lease followed. The [independent inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/52407976675)
reported zero Pods after deletion.

For subsequent relay runs the authenticated failure response keeps the
`cuda` stage and identifies the last check with a fixed signal. A
`cuda-name`, `cuda-capability` or `cuda-memory` query failure differs from
a returned value rejected by the profile (`-mismatch`). Check the pinned
build and runtime for `cuda-torch` and `cuda-runtime`, and device visibility
for `cuda-available` and `cuda-count`. The `cuda-driver` query has a 15-second
timeout and separate signals for missing executable, nonzero exit, timeout
and empty output. The next stage, `workspace`, starts after hardware validation.
These labels do not authorize an upload. Keep logs and exception text local.

Check the last `Precision stage` printed by the controller. A failure before
`await-input` is a startup failure. The service rejects uploads during setup
or after failure. For the relay, `check-environment` validates the child
configuration before installing dependencies. A fixed `env-*` label identifies
the rejected check. The study then repeats the check at `environment`. Do not
dump the Pod environment or relax the credential guard to diagnose a failure.
The sender shows the HTTP status, acknowledged byte count
and a fixed conflict category when available. No raw worker output is
copied into the job log. Missing receipts or an unknown stage do not prove
the Global Volume is clear.

The receiver checks the ciphertext receipt and authenticates the decrypted
bundle against the frozen calibration. It removes the matched object once and
checks absence on its own mount. The runner removes its ephemeral key and raw
reports. The aggregate artifact retains the five original-mix stem scores in
the core, support and in-range comparison windows for each policy, mode and
reference. These are calibration diagnostics. Release eligibility stays false.

Check both deletion confirmations and refresh read-only inventory. If the
second device never starts, the key is discarded and a sealed object can
remain. The workflow logs a cleanup warning with a run-specific filename
and the ciphertext checksum when available. On a later authorized mount,
verify the receipt before using `precision_volume.cleanup`. Do not use wildcard
deletion, guess a missing checksum, or create extra compute for cleanup.

## Real five-stem synthesis grid (v3)

[Real input and independent CPU replay (Chinese)](../docs/results/synthesis-20270102/real-five-stem-cpu.html)
· [Aggregate measurements](../docs/results/synthesis-20270102/real-five-stem-cpu.json)

The private workflow uses the original MP3 and five pinned calibration cases.
Each of the three precision policies runs a full reference and four independent
file passes per case. Only the inverse transform and overlap-add change within
the file grid. The analysis policy stays at `auto` and `wide_fft=True`.

| Mode | Last inverse batch | Overlap-add |
| --- | --- | --- |
| `full` | Full input | Full fold |
| `bounded` | Native | Summed tail |
| `bounded_frames` | Native | Last three windowed frames |
| `padded` | Pad to 512 frames, then trim | Summed tail |
| `padded_frames` | Pad to 512 frames, then trim | Last three windowed frames |

To opt in on a matching five-stem model, pass
`synthesis_fft_batch_policy="pad-long-tail", overlap_add="frames"` to
`separate_file` or `separate_iter`. The default remains native inverse
batching with a summed tail. Only the partial final block of a multi-window
input gets extra zero spectra **after masking**. The extra frames are removed
before the Hann window. A single-window example cannot test this padding.

Each device produces 375 stereo predictions and 750 comparisons with frozen
and local TF. For `d6_piano_drums`, read `candidate_padded_frames_exact`
(25/25 vs the full prediction) separately from `candidate_padded_frames_passed`
(25/25 for each TF reference). The stricter `candidate_passed` spans all five
modes. A successful workflow can still fail any of these numerical checks.
Check `full_agreement` inside and outside joins and the original mix's five
stem scores in `original_windows` for the core of frames 198–202. In
`full_agreement`, `padding_restored` and `padding_lost` compare
`bounded_frames` to `padded_frames`. The older `restored` and `lost`
compare `bounded` to `bounded_frames`.

Only the five `music_multiwindow` waveforms exercise the padded inverse
batch. Read `synthesis_breakdown` for their per-stem bit differences and
TF violations. The other 20 waveforms are controls. Their
`unchanged_by_padding` counts should both be 20 when comparing like-for-like
overlap policies. An unexpected difference needs investigation even if the
waveform still meets the reference tolerance.

The `performance` fields sum one wall-clock observation per case, including
cold calls and the bounded WAV round trip. CUDA is synchronized before and
after each call. The maximum per-call PyTorch allocated-memory peak includes
resident weights and excludes non-PyTorch allocations. CPU reports use null
for the CUDA peak. These observations are diagnostic, with no speed ranking.
The run never opens the holdout or grants release eligibility. The private
workflow still requires a 4090 and Blackwell MIG. The synthetic-only 5090
option does not apply to this workflow.

For a local CPU run use the same private inputs, outside the checkout.

```sh
umask 077
export TF_ENABLE_ONEDNN_OPTS=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
python scripts/study_cuda_precision.py "$WEIGHTS" "$UPSTREAM" "$FROZEN" \
  --device cpu --audio "$AUDIO" --output "$PRIVATE_REPORT"
python scripts/verify_cpu_precision.py "$WEIGHTS" "$UPSTREAM" "$FROZEN" \
  "$AUDIO" "$PRIVATE_REPORT" "$PRIVATE_VERIFICATION"
```

Keep raw hashes, prediction details and calibration inputs private.
The v3 comparator rejects older schemas.

## Historical three-path calibration (v2)

[Interactive protocol in Chinese](../docs/results/frame-history-20261228/cuda-pair.html)
(download the HTML and open locally).

The v2 worker called `study_cuda_precision.py` once per device. In that
invocation each of five cases runs all three precision policies through:

| Mode | Inference | Reference for bit comparisons |
| --- | --- | --- |
| `full` | Full input | The same device and policy |
| `bounded` | Float WAV, summed tail | `full` |
| `bounded_frames` | Float WAV, three windowed frames | `full` |

Each device produces 225 stereo predictions in memory or temporary files
and 450 comparisons with frozen and local TF references. The worker retains
the current case's full CPU predictions for comparison. This study does not
measure peak streaming memory. The added work stays within the existing
deadline and uses the same leases and private handoff. No automatic retries.

The v2 worker and runner required v2 coverage and the exact mode mapping.
The comparator exports the following aggregate evidence:

* `devices.<gpu>.full_agreement.<policy>` counts exact waveforms, changed
  FP32 values inside and outside the cropped overlap intervals, and waveforms
  restored or lost when moving from `bounded` to `bounded_frames`. Each stereo
  channel is counted separately, including changes in the sign of zero.
* `candidate_frames_exact` checks all 25 three-frame predictions against
  the full predictions for `d6_piano_drums` on each device. Device-to-device
  and local TF hash matches are separate diagnostics.
* `candidate_passed` requires all 25 waveforms to meet the TF tolerance on
  every mode, reference and device for that candidate. Calibration keeps
  `release_eligible` and `holdout_opened` false regardless of either flag.

The v1 two-mode reports remain historical evidence and cannot be mixed with
v2 measurements. The existing manual main-only workflow, input checks, GPU
order, cleanup checks and published-model defaults are unchanged.

## Synthetic inverse FFT control

The [fixed-spectrum pair](../.github/workflows/runpod-synthesis.yml) is a separate
manual experiment. It supplies synthetic spectra and never loads calibration
audio, weights, private transfer keys or the holdout. The existing Global Volume
is mounted for the normal read-only snapshot metadata check.

[Run 8](https://github.com/jasonjiang8866/spleeterpt/actions/runs/52428380728)
completed both GPU measurements and cleanup. The candidate missed the TF
tolerance and the three-frame bitwise check on both GPUs. Differences remained
outside the joins. The holdout stayed closed.

The [batch probe](../scripts/probe_synthesis_batches.py) was added after the run.
From the locked CPU environment, run it independently with

```sh
uv run --no-sync python scripts/probe_synthesis_batches.py
```

It uses only the multiwindow length and seeded synthetic spectra. It compares
full inverse FFT frames with native blocks of 512, 512 and 5 frames and with
the last block zero-padded to 512 and trimmed back to 5. Each arm feeds both
overlap methods. The counters compare FP32 bits against the same full synthesis.
The probe retains full tensors and provides no streaming memory measurement.
The optional `--device cuda` uses a local GPU. The CPU counts in the report
do not establish the source of the CUDA differences.

### Cross-host fixture

The default Gaussian probe stays available for reproducing the historical
control. A common seed alone did not guarantee identical Gaussian samples
across CPU instruction sets. For the pair, generate signed 24-bit integers,
multiply by an exact power of two and set the imaginary components at DC and
Nyquist to zero. The input digest is pinned in
[synthesis_pair.py](synthesis_pair.py). Check the same bytes on a CPU before
any provider call and again on each device.

```sh
uv run --no-sync python scripts/probe_synthesis_batches.py --portable > /tmp/spt-cpu.json
python runpod/synthesis_pair.py --check-cpu /tmp/spt-cpu.json
```

The probe counts inverse and windowed differences by block. For each arm,
`refold` compares a full fold of that arm's windowed frames with the original
full reference. The `*_vs_refold` counters compare each streaming method
with a full fold of **its own** windowed frames. These isolate overlap-add
from errors inherited from the inverse transform. Join and non-join counts
refer to cropped stereo scalar samples. Matching counts alone do not establish
that the same positions changed.

With a separate paid authorization, select the reviewed main SHA in
`expected_sha` and set `confirm_paid` once. First-attempt manual dispatch only.
The job checks both quotes, monthly headroom and the existing volume. It
resolves and checks the pinned image before each lease. The first GPU must
report valid measurements and confirmed deletion before the Blackwell MIG
can start.

The first slot prefers the RTX 4090 at US$0.90/hour for up to 20 minutes.
Only enable `allow_5090` when the substitute is authorized. An explicit
no-capacity response for the 4090 before provisioning then permits one
RTX 5090 at US$1.39/hour for up to 12 minutes. Pricing errors, ambiguous
catalog replies and failed creates never trigger a substitute. The second
slot remains a Blackwell MIG 24 GB at US$0.69/hour for up to 20 minutes.
The planned compute ceilings are US$0.53 with a 4090 and US$0.508 with a
5090 before ancillary charges. Use `first_target` and the per-device
`lease_seconds` in the report. Both devices in a 5090 pair use Blackwell,
so this pair cannot reproduce an Ada versus Blackwell comparison. Check
cumulative project spend against the US$3 authorization before dispatch.
Controller estimates exclude storage and transfers. Check the read-only
inventory after cleanup.

Only the CPU counters and the validated pair summary are uploaded. Nonzero
differences are observations. No diagnostic result changes model release gates.

## Separate CPU diagnostic

The [overlap probe](../scripts/study_cpu_overlap.py) compares `full` and
the historical `bounded` mode on the same CPU. Run it outside the paid workflow with local
inputs and a fresh output path, all outside the checkout. Use a working
environment for the existing precision study. The probe captures intermediate
tensors in memory, so it does not measure streaming memory consumption.

```sh
export TF_ENABLE_ONEDNN_OPTS=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
python scripts/study_cuda_precision.py "$WEIGHTS" "$UPSTREAM" "$FROZEN" \
  --audio "$AUDIO" --device cpu --output "$PRIVATE_REPORT"
python scripts/study_cpu_overlap.py "$WEIGHTS" "$UPSTREAM" "$FROZEN" \
  "$AUDIO" "$PRIVATE_REPORT" "$PRIVATE_COUNTERS"
```

The second command verifies that full and bounded outputs reproduce the first
command's fingerprints. It rejects differences before overlap-add, then tests
a summed tail and preceding-frame context on identical synthesis frames.
Keep both reports private. The probe does not modify model weights or the CLI.
