# Private calibration via the existing Global Volume

[4090 startup incident and local replay (Chinese)](../docs/results/precision-relay-20261228/4090-startup.html)

The [CUDA precision pair](../.github/workflows/runpod-cuda-precision.yml)
can accept one upload from the operator. The 4090 writes an encrypted object
after validating its own measurement. The Blackwell MIG reads it on a separate
mount after the first Pod has been deleted. No additional Pod is provisioned.
Leaving `upload_commitment` empty keeps the signed private storage path.

## Before dispatch

Use an approved machine with Python 3.10–3.12 on Linux or macOS, a private
directory outside the checkout and an HTTPS route to the RunPod HTTP proxy.
The sender uses the system trust store, checks TLS and supports an HTTP CONNECT
proxy configured through `HTTPS_PROXY`. Do not dispatch if uploads are blocked.
Make sure live GitHub Actions logs are available. No provider credential is
needed on the sender.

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
   This leaves at least $1.41 within $3 for transfer, storage and cleanup.
   The check is a planning allowance. Provider billing can lag.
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

Check the last `Precision stage` printed by the controller. A failure before
`await-input` is a startup failure. The service rejects uploads during setup
or after failure. The sender shows the HTTP status, acknowledged byte count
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
