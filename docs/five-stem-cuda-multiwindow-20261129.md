# Five-stem CUDA waveform failures on repeated music

The FFT64 CLI reproduced **23/25** strict waveform comparisons in both full-file and bounded mode on a single Blackwell MIG 24 GB. All 270 out-of-tolerance channel samples on the repeated music fixture occur at the same stem, channel and sample index in both modes. **Zero** fall inside the two model-window overlap-add regions. Five-stem weights remain research-only and the CUDA TRIOS holdout remains unopened. [GPU run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46253940046) · [Previous acceptance run](five-stem-cuda-cli-fft64-20261127.md).

## Where the modes exceed the official TensorFlow tolerance

| Stem | Left | Right | Shared by both modes | By output window (1 / 2 / 3) | In overlap-add regions | Worst error / tolerance |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Drums | 49 | 7 | 56/56 | 22 / 34 / 0 | 0 | 1.187× |
| Bass | 204 | 10 | 214/214 | 15 / 199 / 0 | 0 | 1.504× |

Counts are per mode at the frozen sample-wise tolerance of `1e-5 + 1e-4 × abs(TF reference)`. Vocals, piano and other passed on the same input. Independent set intersections over the complete per-channel index lists verified the counts. The full-file and bounded PCM hashes differ on both failing stems even though their strict-failure sets coincide.

![Strict-failure locations across the 23.78-second waveform, by stem and stereo channel](results/cuda-multiwindow-20261129/failure-locations.png)

The largest group contains 199 of 214 bass failures (93.0%) on the left channel, between samples 1,012,857 and 1,013,686 inclusive (22.96728–22.98608 s). The first output window contains the other 15 bass failures. The nearest failed sample to an internal model-window start is 110.7 ms away. The nearest to either input-repeat join is 804.3 ms away. The two overlap-add regions together cover 0.586% of the fixture. Timestamps use the decoded 44.1 kHz waveform.

For the next precision comparison, retain the complete repeated input and its model context. Use those 199 left-bass positions to compare the shared decoder, masks and reconstruction against TensorFlow on window 2. Track all five stems alongside the targeted range. The operation responsible remains an open question.

## Repeatability, long files and worker completion

Compared with the preceding GPU run, all 5 input hashes, 25 TensorFlow stem hashes and 50 CUDA output hashes matched across the five fixtures. Each mode passed all five stems on original music, the short excerpt, silence and boundary impulses. The repeated mixture passed three of five. The same three long-file comparisons (60 s real and 60/600 s synthetic) each passed all five stems between full-file and bounded inference, with maximum absolute difference 2.98e-8. On the 600 s synthetic input, peak GPU allocation was 571.8 MiB bounded and 17,419.9 MiB full-file.

The worker finished the entire suite at `14ce3e5ce7a3738553903073b7b415e94d69fa5a`. The repaired FFT diagnostic produced all 84 shape cases. Three CUDA regression tests, 15 bounded edge cases and three standalone 12 s piano excerpts from the same recording passed their respective checks. Only the official CLI calibration registered a numerical rejection. The workflow recovered the archive after deleting compute and verified each member. The standalone piano excerpts are separate from the gated TRIOS recordings.

The controller measured 561.5 s at US$0.69/hour, an estimated US$0.108 for compute. This estimate excludes persistent storage and request charges. Independent inventories found zero project Pods before the run, one matching MIG during it, and zero after cleanup. [Preflight](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46253835718) · [Active Pod](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46253990591) · [Post-run inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46254782827).

The archived CLI JSON is preserved byte-for-byte after decompression. Its SHA-256 is `0d12e2af3535734e80fffa7eddd0cf0bdbae0e325047147db8c70c495f120c5e`. Per-stem sample indices are under `calibration.music_multiwindow.failure_locations`. [Raw CLI report](results/cuda-multiwindow-20261129/cuda-cli.json.gz) · [Artifact, checkpoint and cleanup provenance](results/cuda-multiwindow-20261129/provenance.json).

## Decoder-window replay on Intel CPU

The 199 left-bass samples depend on four synthesis frames (990–993, zero-based) in model window 2. Each replay processes the entire 1,048,713-sample stereo input. The native arm uses FFT64 analysis and FP32 network arithmetic. For the next seven arms, swap in progressively longer official TensorFlow decoder prefixes on the same native magnitude and six native encoder skips for each of the five stems. Each prefix ends after its block's transposed convolution, activation and normalization. The rest of inference runs in PyTorch. This keeps all other model windows intact and lets adjacent rows isolate a single block or head.

The mask arm then substitutes TensorFlow's post-logit arithmetic and ratio masks in window 2. The inverse arm changes the whole-track synthesis on those exact same masked spectra. Finally, a positive control restores the official masked spectra in window 2 before TensorFlow synthesis and requires byte-identical output at all 199 targets. These positions retain the original per-sample tolerance and TensorFlow reference throughout each run.

| Intel Xeon Platinum 8573C, repeated music | Worst target error / tolerance | Bass failures at the 199 targets | Bass failures, whole stereo track | Drum failures, whole stereo track |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.970 | 0 | 929 | 859 |
| TF decoder blocks 1–5 | 0.916 | 0 | 929 | 899 |
| TF decoder blocks 1–6 | 0.469 | 0 | 882 | 769 |
| TF through output logits | 0.469 | 0 | 882 | 769 |
| TF through ratio masks | 0.470 | 0 | 882 | 769 |
| TF inverse on those masked spectra | 0.470 | 0 | 883 | 769 |
| Official spectra restored in window 2 | 0.000 | 0 | 883 | 769 |

Switching the sixth block fixed 47 bass, 130 drum and one piano channel sample across the track, with zero newly failing samples in any stem compared with the fifth-block arm. This ranks block 6 for a CUDA replay. The Intel baseline already passed the targeted positions, and both its TensorFlow and native PCM hashes differ from the historical GPU run. Only a matching CUDA replay can attribute those GPU failures.

Two independent local processes produced identical native and reference hashes, signed target errors and whole-track counts for every arm. The archived run used study commit `386a9d3a36d1b3ec1cb7d25daa7b56329527edea`, PyTorch 2.8.0+cpu and TensorFlow 2.18.1 with oneDNN disabled. Its decompressed JSON SHA-256 is `be09c2b5850558cff861f58ec6389c5ce7b5542df400bfa23c919c092e3ba7be`.

The [raw CPU report](results/cuda-multiwindow-20261129/bass-window-intel.json.gz) records every signed target error, all stems' whole-track counts and the before/after transitions for all 11 arms. The CPU study is available under **Five-stem CPU audio cross study → bass-window**. For a separately authorized Blackwell replay, select the existing five-stem RunPod workflow with CLI acceptance, FFT batch study, the FFT64 CLI profile and the bass study enabled. The GPU study requires the historical input, checkpoint, official reference and all five full-file output hashes to match before evaluating the cuts.

### Audit a recovered replay

Run `python runpod/bass_window_result.py path/to/bass-window.json` on the worker export. The command also accepts the archived Intel `.json.gz`. For each adjacent pair it reports how many of the 199 frozen left-bass samples crossed the strict threshold in either direction and how many are still failing. The remaining fixed and newly failing counts cover all other channel samples across all five stems. The block-six row compares the six-block prefix with the five-block prefix.

On the Intel archive, block six fixed zero target failures and 178 failures elsewhere (47 bass, 130 drums and one piano), with zero newly failing samples. The recovered CUDA audit additionally requires the historical reference, native hashes and failing stem counts. A complete study remains diagnostic evidence for the separate release checks.
