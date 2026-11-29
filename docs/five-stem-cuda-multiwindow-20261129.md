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
