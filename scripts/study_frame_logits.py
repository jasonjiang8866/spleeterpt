"""First-window FFT64 study. Diagnostic TF substitutions, never a release path."""

import argparse
import hashlib
import io
import json
import os
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from compare_five_stem_reference import checked_manifest, unpack
from localize_paired_errors import CASES
from parity_metrics import ATOL, RTOL
from study_frame_bounds import CORE, FIRST, LAST, SUPPORT
from verify_cuda_cli import CONFIG, pcm_hash

from spleeterpt import audio
from spleeterpt.checkpoint import load_model
from spleeterpt.cli import _cuda_precision
from spleeterpt.convert import layer_name
from spleeterpt.pretrained import digest

STEMS = CONFIG.instruments
PAIR = ("drums", "bass")
ARMS = {"drums": PAIR[:1], "bass": PAIR[1:], "both": PAIR}
FRAMES = slice(FIRST, LAST + 1)
GUARDS = {"comparison": (322560, 324608), "piano": (769593, 770210)}


def checked(array, length):
    x = np.asarray(array)
    if x.dtype != np.float32 or x.shape != (2, length) or not np.isfinite(x).all():
        raise ValueError("Expected finite, aligned stereo float32")
    return x


def identical(a, b):
    return np.array_equal(a.view(np.uint32), b.view(np.uint32))


def ratios(output, reference):
    ref = reference.astype(np.float64)
    return (output - ref) / (ATOL + RTOL * np.abs(ref))


def stats(before, after):
    previous, current = np.abs(before) > 1, np.abs(after) > 1
    return {
        "failed": int(current.sum()),
        "failed_l": int(current[0].sum()),
        "fixed": int((previous & ~current).sum()),
        "new": int((current & ~previous).sum()),
        "peak": float(np.abs(after).max()),
        "rms": float(np.sqrt(np.mean(after**2))),
    }


class Score:
    """Bounded rescoring after checking the entire waveform outside support."""

    def __init__(self, baseline, reference):
        if set(baseline) != set(STEMS) or set(reference) != set(STEMS):
            raise ValueError("Require exactly five tracks")
        self.length = baseline[STEMS[0]].shape[-1]
        if self.length < SUPPORT[1]:
            raise ValueError("Incomplete synthesis support")
        self.baseline = {s: checked(baseline[s], self.length) for s in STEMS}
        self.reference = {s: checked(reference[s], self.length) for s in STEMS}
        self.before, self.outside, self.guards = {}, {}, {}
        start, stop = SUPPORT
        for s in STEMS:
            err = ratios(self.baseline[s], self.reference[s])
            self.before[s] = err[:, start:stop].copy()
            self.outside[s] = int((np.abs(err) > 1).sum() - (np.abs(self.before[s]) > 1).sum())
            for key, (a, b) in GUARDS.items():
                if b <= self.length:
                    self.guards.setdefault(key, {})[s] = int((np.abs(err[:, a:b]) > 1).sum())

    def evaluate(self, outputs):
        if set(outputs) != set(STEMS):
            raise ValueError("Missing or unexpected stem")
        start, stop = SUPPORT
        core = slice(CORE[0] - start, CORE[1] - start)
        rows = {}
        pair = []
        for s in STEMS:
            x = checked(outputs[s], self.length)
            base = self.baseline[s]
            if not identical(x[:, :start], base[:, :start]) or not identical(
                x[:, stop:], base[:, stop:]
            ):
                raise ValueError(f"Change outside synthesis support: {s}")
            old = self.before[s]
            new = ratios(x[:, start:stop], self.reference[s][:, start:stop])
            region = stats(old, new)
            rows[s] = {
                "core": stats(old[:, core], new[:, core]),
                "support": region,
                "full_failed": self.outside[s] + region["failed"],
                "max_waveform_change": float(
                    np.max(np.abs(x[:, start:stop].astype(np.float64) - base[:, start:stop]))
                ),
            }
            if s in PAIR:
                pair.append((old[:, core], new[:, core]))
        (d0, d1), (b0, b1) = pair
        was = (np.abs(d0) > 1) | (np.abs(b0) > 1)
        now = (np.abs(d1) > 1) | (np.abs(b1) > 1)
        return {
            "stems": rows,
            "pair_core": {
                "failed": int(now.sum()),
                "fixed": int((was & ~now).sum()),
                "new": int((~was & now).sum()),
                "both": int(((np.abs(d1) > 1) & (np.abs(b1) > 1)).sum()),
            },
        }


def inject(native, replacements):
    """Copy only the specified logits, never the waveform or a normalized mask."""
    if not replacements or not set(replacements) <= set(PAIR):
        raise ValueError("Invalid intervention")
    if native.shape[:3] != (1, 5, 2) or native.shape[3] <= LAST:
        raise ValueError("Expected a complete first model window")
    result = native.clone()
    for stem, value in replacements.items():
        target = result[:, STEMS.index(stem), :, FRAMES, :]
        if (
            value.shape != target.shape
            or value.dtype != target.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Invalid donor logits")
        target.copy_(value)
    return result


class Replay:
    """Cache the native carrier and all windows, then rerun mask and Hann synthesis."""

    def __init__(self, model, waveform):
        self.length = waveform.shape[-1]
        self.logits = {}
        self.magnitude = None
        self.spectrum = None
        inverse = audio.istft
        window = -1

        def enter(_, args):
            nonlocal window
            window += 1
            if window == 0:
                self.magnitude = args[0]

        def capture(stem):
            def hook(_, __, value):
                if window == 0:
                    self.logits[stem] = value

            return hook

        def save(spectrum, config, length):
            self.spectrum = spectrum
            return inverse(spectrum, config, length)

        self.base = audio.separate(model, waveform, wide_fft=True)
        with ExitStack() as stack:
            stack.callback(model.register_forward_pre_hook(enter).remove)
            for stem, net in model.unets.items():
                stack.callback(net.register_forward_hook(capture(stem)).remove)
            stack.enter_context(patch.object(audio, "istft", save))
            observed = audio.separate(model, waveform, wide_fft=True)
        self.check_identity(observed)
        self.native = torch.stack([self.logits[s] for s in STEMS], 1)
        if not torch.isfinite(self.native).all():
            raise ValueError("Non-finite native logits")
        self.chunk = audio.stft(
            waveform.to(self.native.device), CONFIG, inference=True, wide_fft=True
        )[:, : CONFIG.segment_frames]
        self.check_identity(
            self.render(inject(self.native, {s: self.logits[s][:, :, FRAMES] for s in PAIR}))
        )

    def check_identity(self, result):
        for s in STEMS:
            if not identical(self.base[s].numpy(), result[s].numpy()):
                raise ValueError(f"Native replay failed for {s}")

    def render(self, logits):
        estimates = logits.softmax(1) * self.magnitude.unsqueeze(1)
        n = self.chunk.shape[-2]
        masks = audio.ratio_masks(estimates, CONFIG)[0, :, :, :n]
        spec = self.spectrum.clone()
        spec[:, :, :n] = masks * self.chunk.unsqueeze(0)
        result = audio.istft(spec, CONFIG, self.length).cpu()
        return dict(zip(STEMS, result, strict=True))


def donors(oracle, model, replay, stem):
    """Run one TF block on native inputs, then finish the network in Torch.

    An encoder supplies *both* the raw skip and its activated main branch.
    Decoder blocks end after activation and BN. All donors use full spatial
    context. Only the final five rows of interest are ever injected.
    """
    from diagnose_numerics import nchw, nhwc
    from study_bn_order import decoder_controls
    from study_network_halves import graph_boundary

    index, net = STEMS.index(stem), model.unets[stem]
    feature = oracle.builder.spectrogram_feature
    magnitude = replay.magnitude
    graph = oracle.graph
    fixed = {feature: nhwc(magnitude.cpu())}
    skips, head = graph_boundary(graph, index)
    enc_inputs = [
        graph.get_tensor_by_name(
            "pretrained/" + layer_name("conv2d", index * 7 + k) + "/Conv2D:0"
        ).op.inputs[0]
        for k in range(6)
    ]
    dec_inputs = [decoder_controls(model, oracle, k)[index][1] for k in range(6)]
    norms = [
        graph.get_tensor_by_name(
            "pretrained/" + layer_name("batch_normalization", index * 12 + 6 + k) + "/cond/Merge:0"
        )
        for k in range(6)
    ]

    def run(output, source, x):
        return oracle.session.run(output, {**fixed, source: nhwc(x.cpu())})

    def like(y, value):
        return torch.empty_like(y).copy_(nchw(value))

    def decode(raw, change=None):
        x = raw[-1]
        for i, (conv, norm) in enumerate(zip(net.decoder, net.decoder_norm, strict=True)):
            before = x
            x = norm(net.decoder_activation(conv(before)))
            if change == i:
                x = like(x, run(norms[i], dec_inputs[i], before))
            if i < 5:
                x = torch.cat((raw[4 - i], x), dim=1)
        return x

    def encode(change=None):
        x = magnitude
        raw = []
        for i, conv in enumerate(net.encoder):
            before = x
            y = conv(before)
            x = net.encoder_activation(net.encoder_norm[i](y)) if i < 5 else y
            if change == i:
                if i < 5:
                    skip, act = run([skips[i], enc_inputs[i + 1]], enc_inputs[i], before)
                    y, x = like(y, skip), like(x, act)
                else:
                    x = y = like(y, run(skips[i], enc_inputs[i], before))
            raw.append(y)
        return raw

    raw = encode()
    state = decode(raw)
    native = replay.logits[stem]
    if not torch.equal(net.output(state), native):
        raise ValueError("Native stem replay failed")

    def save(value):
        if value.shape != native.shape or not torch.isfinite(value).all():
            raise ValueError("Invalid donor output")
        return value[:, :, FRAMES, :].clone()

    full = oracle.session.run(head, fixed)
    results = {"network": save(nchw(full).to(native.device))}
    results["wide_tail"] = save(net(magnitude, wide=True))
    feeds = {**fixed, **dict(zip(skips, (nhwc(x.cpu()) for x in raw), strict=True))}
    decoded = oracle.session.run(head, feeds)
    results["decoder"] = save(nchw(decoded).to(native.device))
    results["head"] = save(like(native, run(head, norms[-1], state)))
    for i in range(6):
        results[f"D{i + 1}"] = save(net.output(decode(raw, i)))
    for i in range(6):
        results[f"E{i + 1}"] = save(net.output(decode(encode(i))))
    return results


def single_frames(native, tf_logits):
    """Keep all other rows of the five-frame donor bit-identical to Torch."""
    for i in range(LAST - FIRST + 1):
        value = native[:, :, FRAMES].clone()
        value[:, :, i] = tf_logits[:, :, i]
        yield f"F{FIRST + i}", value


def direct_check(model, waveform, changes, expected):
    """Independent end-to-end check without using Replay.render."""

    def replace(donor):
        calls = 0

        def hook(_, __, value):
            nonlocal calls
            calls += 1
            if calls == 1:
                edited = value.clone()
                edited[:, :, FIRST : LAST + 1] = donor
                return edited

        return hook

    with ExitStack() as stack:
        for stem, donor in changes.items():
            handle = model.unets[stem].register_forward_hook(replace(donor))
            stack.callback(handle.remove)
        direct = audio.separate(model, waveform, wide_fft=True)
    if any(not identical(direct[s].numpy(), expected[s].numpy()) for s in STEMS):
        raise ValueError("End-to-end intervention differs from cached synthesis")


def wide_infer(model, waveform, selected):
    def widen(_, args, kwargs):
        return args, {**kwargs, "wide": True}

    with ExitStack() as stack:
        if selected == STEMS:
            out = audio.separate(model, waveform, five_stem_cpu_precision=True)
        else:
            for s in selected:
                hook = model.unets[s].register_forward_pre_hook(widen, with_kwargs=True)
                stack.callback(hook.remove)
            out = audio.separate(model, waveform, wide_fft=True)
    return out


def wide_control(model, waveform, scores, arms=None):
    """Separate follow-up, widening D6 convolution and head at every frame.

    This is a native precision test, with no TF donation. The all-stem control
    calls the existing CPU precision mode. No locality assumption applies.
    """

    results = {}
    if arms is None:
        arms = {**ARMS, "all": STEMS, "trio": (*PAIR, "piano")}
    for name, selected in arms.items():
        out = wide_infer(model, waveform, selected)
        results[name] = {}
        for key, sc in scores.items():
            track = results[name][key] = {}
            for s in STEMS:
                ref = sc.reference[s]
                new = ratios(checked(out[s], sc.length), ref)
                old = ratios(sc.baseline[s], ref)
                regions = {"core": CORE, "support": SUPPORT, **GUARDS}
                track[s] = {"full": stats(old, new)}
                for group, (a, b) in regions.items():
                    if b <= sc.length:
                        track[s][group] = stats(old[:, a:b], new[:, a:b])
                del old, new
        del out
    return results


@torch.inference_mode()
def measure(model, oracle, waveform, frozen=None):
    reference = oracle.separate(waveform)
    replay = Replay(model, waveform)
    scores = {"local": Score(replay.base, reference)}
    if frozen is not None:
        scores["frozen"] = Score(replay.base, frozen)
    result = {
        "samples": replay.length,
        "input_sha256": pcm_hash(waveform.numpy()),
        "local_tf_sha256": {s: pcm_hash(reference[s]) for s in STEMS},
        "native_sha256": {s: pcm_hash(replay.base[s].numpy()) for s in STEMS},
        "native_identity": True,
        "guards": {name: score.guards for name, score in scores.items()},
        "baseline": {name: score.evaluate(replay.base) for name, score in scores.items()},
        "layers": {},
    }
    alternatives = {s: donors(oracle, model, replay, s) for s in PAIR}
    for s, choices in alternatives.items():
        choices.update(single_frames(replay.logits[s], choices["network"]))
    for layer in alternatives["drums"]:
        changes = {s: alternatives[s][layer] for s in PAIR}
        row = {"donor": {}, "arms": {}}
        for s, value in changes.items():
            delta = value.double() - replay.logits[s][:, :, FRAMES, :]
            row["donor"][s] = {
                "changed_bins": int(torch.count_nonzero(delta)),
                "max_abs": float(delta.abs().max()),
            }
        for arm, selected in ARMS.items():
            logits = inject(replay.native, {s: changes[s] for s in selected})
            outputs = replay.render(logits)
            if layer == "network" and arm == "both":
                direct_check(model, waveform, changes, outputs)
                result["direct_network_both_identity"] = True
            row["arms"][arm] = {name: sc.evaluate(outputs) for name, sc in scores.items()}
        result["layers"][layer] = row
        print(layer, [r["local"]["pair_core"]["failed"] for r in row["arms"].values()], flush=True)
    result["outside_support_identical"] = True
    if replay.native.device.type == "cpu":
        del outputs, replay, alternatives, logits
        result["wide_all_frames"] = wide_control(model, waveform, scores)
    return result


def prepare(audio_file, spec, frozen):
    from verify_audio_parity import audio_cases

    if audio_file is None:
        # The saved 1024-bin estimates cannot restore the original wideband mix.
        tracks = frozen[CASES[0]]
        x = torch.from_numpy(
            np.sum([tracks[s] for s in STEMS], axis=0, dtype=np.float64).astype("<f4")
        )
    else:
        # Decode exactly the bytes we checked. PCM identity alone permits remuxes.
        raw = Path(audio_file).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["source"]["audio_sha256"]:
            raise ValueError("Encoded audio SHA-256 mismatch before decoding")
        x = audio.read_audio(io.BytesIO(raw), CONFIG.sample_rate)
    cases = audio_cases(x, CONFIG, True)
    for name in CASES:
        sample = cases[name].numpy()
        checked(sample, spec["cases"][name]["samples"])
        exact = pcm_hash(sample) == spec["cases"][name]["input_pcm_sha256"]
        if exact != (audio_file is not None):
            raise ValueError("Input does not match the selected calibration mode")
    return {name: cases[name] for name in CASES}


def check_sources(weights, upstream_root, spec, hashes):
    pin = spec["source"]
    prefix, converted = weights / "5stems/model", weights / "5stems.pt"
    if digest(converted) != pin["converted_sha256"] or any(
        digest(Path(str(prefix) + ext)) != expected for ext, expected in hashes.items()
    ):
        raise ValueError("Checkpoint digest mismatch")
    files = ["model/__init__.py", "utils/tensor.py", "utils/__init__.py", "resources/5stems.json"]
    upstream = {name: digest(upstream_root / "spleeter" / name) for name in files}
    pinned = json.loads(Path(__file__).with_name("frame_tf_sources.json").read_text())
    if upstream != pinned["sha256"] or pinned["commit"] != pin["upstream_commit"]:
        raise ValueError("Unexpected upstream graph builder")
    return prefix, converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "upstream_root", "frozen"):
        parser.add_argument(name, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--audio", type=Path, help="Require the original MP3 and its exact decoded PCM"
    )
    group.add_argument("--proxy", action="store_true", help="Use a re-mix with new TF scores only")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from verify_audio_parity import OfficialGraph, tf

    torch.set_num_threads(2)
    spec, hashes = checked_manifest()
    prefix, converted = check_sources(args.weights, args.upstream_root, spec, hashes)
    pin = spec["source"]
    frozen = unpack(args.frozen.read_bytes(), spec)
    cases = prepare(args.audio, spec, frozen)
    model = load_model(converted, args.device)
    if model.config != CONFIG:
        raise ValueError("Unexpected model configuration")
    report = {
        "study": "frame-logits-v1",
        "release_eligible": False,
        "holdout_opened": False,
        "verified_mp3_sha256": None if args.proxy else pin["audio_sha256"],
        "input_kind": "frozen_stem_sum_proxy" if args.proxy else "verified_calibration",
        "frozen_sha256": spec["sha256"],
        "converted_sha256": pin["converted_sha256"],
        "upstream_commit": pin["upstream_commit"],
        "frames_inclusive": [FIRST, LAST],
        "core_half_open": CORE,
        "support_half_open": SUPPORT,
        "controls_half_open": GUARDS,
        "stems": STEMS,
        "atol": ATOL,
        "rtol": RTOL,
        "environment": {
            "device": args.device,
            "torch": torch.__version__,
            "tf": tf.__version__,
            "numpy": np.__version__,
            "torch_threads": torch.get_num_threads(),
            "TF_ENABLE_ONEDNN_OPTS": os.getenv("TF_ENABLE_ONEDNN_OPTS"),
            "ONEDNN_MAX_CPU_ISA": os.getenv("ONEDNN_MAX_CPU_ISA"),
        },
        "cases": {},
    }
    precision = _cuda_precision() if args.device == "cuda" else nullcontext()
    with closing(OfficialGraph(prefix, STEMS, args.upstream_root)) as oracle, precision:
        for name, waveform in cases.items():
            print(name, report["input_kind"], flush=True)
            report["cases"][name] = measure(
                model, oracle, waveform, None if args.proxy else frozen[name]
            )
    with args.output.open("x") as target:
        target.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
