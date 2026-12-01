# Five-stem decoder replay on Blackwell MIG

The production FFT64 CLI reproduced all 199 previously recorded left-bass failures on the repeated music fixture. Substituting TensorFlow's first decoder block in window 2 brought all 199 samples within tolerance and introduced 72 drum failures. Extending that prefix through block 2 fixed 74 drum samples and introduced none relative to the one-block replay. Of the six decoder prefixes, the two-block prefix had the fewest whole-track failures, with 15 bass and 54 drum channel samples still outside tolerance. [GPU run](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46727568505) · [Frozen coordinates and CPU replay](five-stem-cuda-multiwindow-20261129.md).

## What changed across all five stems

Each decoder prefix runs in the official TensorFlow graph on all five stems, using the identical native encoder skips and magnitude from window 2. The remaining decoder blocks run in PyTorch. We retained the complete 23.78-second stereo input and the strict per-sample tolerance of `1e-5 + 1e-4 × abs(TF reference)`. The two rightmost columns count changes **from the preceding row** over every channel sample outside the 199 frozen targets. A fixed sample has crossed back inside tolerance.

| Decoder prefix supplied by TensorFlow | Target failures / 199 | Worst target error / tolerance | Bass failures, whole track | Drum failures, whole track | Other positions fixed | Other positions newly failing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 199 | 1.504 | 214 | 56 | — | — |
| Block 1 | 0 | 0.927 | 15 | 128 | 0 | 72 |
| Blocks 1–2 | 0 | 0.636 | 15 | 54 | 74 | 0 |
| Blocks 1–3 | 23 | 1.036 | 58 | 54 | 7 | 27 |
| Blocks 1–4 | 22 | 1.020 | 37 | 44 | 30 | 0 |
| Blocks 1–5 | 0 | 0.882 | 15 | 119 | 0 | 75 |
| Blocks 1–6 | 0 | 0.412 | 125 | 43 | 97 | 131 |

Vocals, piano and other stayed within tolerance throughout the CUDA replay. Extending the five-block prefix through block 6 fixed 97 drum samples and introduced 21 drum and 110 bass failures elsewhere. Both prefixes already passed the target samples. On Intel the same sixth-block comparison had fixed 178 samples elsewhere and introduced zero. The GPU evidence favors testing a native equivalent of the first two decoder blocks. A controlled follow-up can compare native changes to block 1 alone, block 2 alone and both together on the full calibration suite. The contribution of individual kernels remains open.

The logits and ratio-mask arms each preserved the previous failure counts and sets. Switching the inverse transform to TensorFlow introduced one drum failure. Restoring official masked spectra in window 2 reproduced all 199 reference samples byte-for-byte. The complete paired audit covers all 11 arms. [Raw GPU study](results/cuda-bass-window-20261202/bass-window.json.gz) · [Paired audit](results/cuda-bass-window-20261202/audit.json).

## Release status and resource use

The public CLI passed **23/25** fixture/stem comparisons in each of full-file and bounded mode. The repeated mix still failed on drums and bass. Against the November 29 Blackwell run, all five input, 25 reference and 50 output PCM hashes matched. The CUDA TRIOS holdout remained unopened. Five-stem weights remain research-only. [CLI evidence](results/cuda-bass-window-20261202/cuda-cli.json.gz).

The worker completed all measurements at `221f83c099f03cad2480c5da8ee22a0f9f2b354a`. The workflow recorded a numerical rejection and verified the recovered archive after deleting compute. An independent process verified the downloaded ZIP, tar and each member, then reproduced the paired counts with the auditor at `6bcc3b1ae758073f4c876fa08631c5c25b052df2`. The controller recorded 353.97 seconds at US$0.69/hour, for an estimated US$0.06784 in compute. The estimate excludes storage and request charges. Independent inventory found zero project Pods before the run, one matching Blackwell MIG during it and zero after cleanup. [Provenance](results/cuda-bass-window-20261202/provenance.json) · [Preflight](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46727250372) · [Running worker](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46727784750) · [Final inventory](https://github.com/jasonjiang8866/spleeterpt/actions/runs/46728877997).
