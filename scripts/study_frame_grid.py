"""Cross individual synthesis frames and layer donors under two CPU reference paths."""

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch
from cross_frame_references import ARCHIVE, PROFILES
from frame_synthesis import LocalSynthesis
from study_frame_logits import (
    ARMS,
    ATOL,
    CASES,
    CONFIG,
    CORE,
    FIRST,
    FRAMES,
    LAST,
    PAIR,
    RTOL,
    STEMS,
    SUPPORT,
    Replay,
    Score,
    audio,
    check_sources,
    checked_manifest,
    direct_check,
    donors,
    identical,
    inject,
    layer_name,
    load_model,
    pcm_hash,
    prepare,
    ratios,
    single_frames,
    stats,
    unpack,
)


def fingerprints(values):
    return {s: pcm_hash(np.asarray(values[s])) for s in STEMS}


def compare_previous(profile, case, x, tf_hash, native=None):
    previous = json.loads(gzip.decompress((ARCHIVE / PROFILES[profile]).read_bytes()))
    old = previous["cases"][case]
    if x != old["input_sha256"] or tf_hash != old["local_tf_sha256"]:
        raise ValueError("Proxy input or TF reference did not reproduce")
    if native is not None and native != old["native_sha256"]:
        raise ValueError("Native proxy prediction did not reproduce")
    return old


def reference_worker(oracle, cases, args, folder):
    result = {}
    for name, wave in cases.items():
        x = pcm_hash(wave.numpy())
        y = oracle.separate(wave)
        hashes = fingerprints(y)
        if args.proxy:
            compare_previous(args.profile, name, x, hashes)
        result[name] = {"input": x, "tf": hashes}
        np.save(
            folder / f"{args.profile}-{name}.npy",
            np.stack([y[k] for k in STEMS]),
            allow_pickle=False,
        )
        print(args.profile, name, "TF reference verified", flush=True)
    (folder / f"{args.profile}-references.json").write_text(json.dumps(result))


def tensor_sources(oracle, model, stem):
    from study_bn_order import decoder_controls

    index = STEMS.index(stem)
    _, source, conv = decoder_controls(model, oracle, block=5)[index]
    base = "pretrained/" + layer_name("batch_normalization", index * 12 + 11)
    norm = oracle.graph.get_tensor_by_name(base + "/cond/Merge:0")
    activation = oracle.graph.get_tensor_by_name(base + "/cond/FusedBatchNorm_1:0").op.inputs[0]
    while activation.op.type in ("Switch", "Identity"):
        activation = activation.op.inputs[0]
    if activation.op.type != "Elu" or activation.op.inputs[0].name != conv.name:
        raise ValueError("Unexpected D6 activation boundary")
    return source, conv, activation, norm


def split_tail(oracle, model, replay, stem, prior):
    """Change only one operation, always fed from its unchanged Torch predecessor."""
    from diagnose_numerics import nchw, nhwc

    net = model.unets[stem]
    conv = net.decoder[-1]
    norm = net.decoder_norm[-1]
    act = net.decoder_activation
    seen = []
    handle = conv.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    try:
        logits = net(replay.magnitude)
    finally:
        handle.remove()
    if len(seen) != 1 or not torch.equal(logits, replay.logits[stem]):
        raise ValueError("D6 input recording changed logits")
    z = seen[0]
    pre = conv(z)
    post = act(pre)
    output = norm(post)
    if not torch.equal(net.output(output), logits):
        raise ValueError("Native tail did not replay")
    source, y, a, n = tensor_sources(oracle, model, stem)

    def replace(value, current, target, template):
        feed = {oracle.builder.spectrogram_feature: nhwc(replay.magnitude), current: nhwc(value)}
        return torch.empty_like(template).copy_(nchw(oracle.session.run(target, feed)))

    def head(tensor, *, wide=False):
        value = net.output(tensor, wide=wide)
        return value[:, :, FRAMES].clone()

    widened = norm(act(conv(z, wide=True)))
    if not torch.equal(head(widened, wide=True), prior["wide_tail"]):
        raise ValueError("Joint precision failed to reproduce")
    return {
        "D6_conv": head(norm(act(replace(z, source, y, pre)))),
        "D6_elu": head(norm(replace(pre, y, a, post))),
        "D6_bn": head(replace(post, a, n, output)),
        "wide_D6": head(widened),
        "wide_head": head(output, wide=True),
    }


def guarded_interval(frame):
    if frame == "all":
        return SUPPORT
    if type(frame) is not int or not FIRST <= frame <= LAST:
        raise ValueError("Frame outside study")
    end = frame * CONFIG.hop_length
    return end - CONFIG.n_fft + 1, end


def guard(before, after, frame):
    start, stop = guarded_interval(frame)
    for s in STEMS:
        old, new = before[s].numpy(), after[s].numpy()
        if not identical(old[:, :start], new[:, :start]) or not identical(
            old[:, stop:], new[:, stop:]
        ):
            raise ValueError(f"Change outside frame support in {s}")


def refs_for(folder, name, x):
    refs = {}
    for p in PROFILES:
        meta = json.loads((folder / f"{p}-references.json").read_text())[name]
        array = np.load(folder / f"{p}-{name}.npy", mmap_mode="r", allow_pickle=False)
        refs[p] = dict(zip(STEMS, array, strict=True))
        if meta["input"] != x or meta["tf"] != fingerprints(refs[p]):
            raise ValueError("Mismatched reference")
    return refs


def precision_run(model, wave, selected, mode):
    """Full clip control. Widen each operator independently with the same FFT64 frontend."""
    if mode not in ("D6", "head", "tail"):
        raise ValueError("Unknown precision scope")
    if mode == "tail" and selected == STEMS:
        return audio.separate(model, wave, five_stem_cpu_precision=True)

    return split_precision(
        model, wave, selected if mode != "head" else (), selected if mode != "D6" else ()
    )


def split_precision(model, wave, d6, heads):
    """Native all-frame precision masks, independent of the measured data."""
    if not (set(d6) | set(heads)) <= set(STEMS):
        raise ValueError("Unknown stem")

    def wide(_, inputs, kwargs):
        return inputs, {**kwargs, "wide": True}

    with ExitStack() as stack:
        layers = [model.unets[s].decoder[-1] for s in d6] + [model.unets[s].output for s in heads]
        for layer in layers:
            handle = layer.register_forward_pre_hook(wide, with_kwargs=True)
            stack.callback(handle.remove)
        return audio.separate(model, wave, wide_fft=True)


TRIO = (*PAIR, "piano")
# All proper, nonempty output-head subsets. Empty and full are in the original controls.
SUBSETS = {
    "D6_d": ("drums",),
    "D6_b": ("bass",),
    "D6_p": ("piano",),
    "D6_db": PAIR,
    "D6_dp": ("drums", "piano"),
    "D6_bp": ("bass", "piano"),
}


def record_control(controls, key, predicted, scores, old, profile):
    item = controls[key] = {"hashes": fingerprints(predicted), "scores": {}}
    for name, score in scores.items():
        track = item["scores"][name] = {}
        for stem in STEMS:
            ref = score.reference[stem]
            before = ratios(score.baseline[stem], ref)
            result = predicted[stem].numpy()
            if not np.isfinite(result).all() or result.shape != ref.shape:
                raise ValueError("Bad full-file prediction")
            after = ratios(result, ref)
            x, y = CORE
            row = {
                "full": stats(before, after),
                "core": stats(before[:, x:y], after[:, x:y]),
            }
            count = row["full"]["failed"]
            if count <= 24:
                row["violations"] = np.argwhere(np.abs(after) > 1).tolist()
            track[stem] = row
            if old and name == profile and key in ("trio_tail", "all_tail"):
                label = key.split("_")[0]
                prior = old["wide_all_frames"][label]["local"][stem]["full"]
                if row["full"] != prior:
                    raise ValueError("Full-clip control changed")
            del before, after
    print(
        key,
        [sum(v["full"]["failed"] for v in track.values()) for track in item["scores"].values()],
        flush=True,
    )


def head_subsets(model, wave, scores):
    controls = {}
    for key, heads in SUBSETS.items():
        predicted = split_precision(model, wave, TRIO, heads)
        record_control(controls, key, predicted, scores, None, None)
        del predicted
    return controls


# Post-hoc 2x2. The three-stem + piano head control is SUBSETS["D6_p"].
EXTRA = {
    "D6_p_vocals": (*TRIO, "vocals"),
    "D6_p_other": (*TRIO, "other"),
    "D6_p_all": STEMS,
}


def remaining_stems(model, wave, scores):
    controls = {}
    for key, stems in EXTRA.items():
        predicted = split_precision(model, wave, stems, ("piano",))
        record_control(controls, key, predicted, scores, None, None)
        del predicted
    return controls


def whole_clip(model, wave, scores, old, profile):
    controls = {}
    for label, selected in (("trio", TRIO), ("all", STEMS)):
        for mode in ("D6", "head", "tail"):
            predicted = precision_run(model, wave, selected, mode)
            record_control(controls, f"{label}_{mode}", predicted, scores, old, profile)
            del predicted
    controls.update(head_subsets(model, wave, scores))
    controls.update(remaining_stems(model, wave, scores))
    return controls


def choices(model, oracle, replay):
    matrix = {}
    for stem in PAIR:
        values = donors(oracle, model, replay, stem)
        values.update(split_tail(oracle, model, replay, stem, values))
        matrix[stem] = values
    if set(matrix[PAIR[0]]) != set(matrix[PAIR[1]]):
        raise ValueError("Unpaired donor")
    for layer in matrix[PAIR[0]]:
        full = {s: matrix[s][layer] for s in PAIR}
        yield layer, "all", full
        singles = {s: dict(single_frames(replay.logits[s], full[s])) for s in PAIR}
        for frame in range(FIRST, LAST + 1):
            yield layer, frame, {s: singles[s][f"F{frame}"] for s in PAIR}


def grid(model, oracle, wave, replay, scores, profile, old, full_synthesis):
    result = []
    box = None if full_synthesis else LocalSynthesis(replay)
    for layer, frame, values in choices(model, oracle, replay):
        row = {"layer": layer, "frame": frame, "arms": {}, "changed_bins": {}}
        result.append(row)
        for s, v in values.items():
            row["changed_bins"][s] = int(torch.count_nonzero(v != replay.logits[s][:, :, FRAMES]))
        for arm, selected in ARMS.items():
            edit = {s: values[s] for s in selected}
            if box is None:
                out = replay.render(inject(replay.native, edit))
            else:
                out = box.render(edit)
                # Verify three distinct sources under all three intervention arms.
                if (layer, frame) in (("network", "all"), ("D6_bn", 199), ("wide_D6", 200)):
                    full = replay.render(inject(replay.native, edit))
                    if any(not identical(out[s].numpy(), full[s].numpy()) for s in STEMS):
                        raise ValueError("Local and full synthesis disagree")
                    del full
            if frame != "all":
                guard(replay.base, out, frame)
            if arm == "both" and (layer, frame) in (("network", "all"), ("wide_D6", 200)):
                direct_check(model, wave, edit, out)
                row["direct_check"] = True
            measured = {key: sc.evaluate(out) for key, sc in scores.items()}
            row["arms"][arm] = measured
            if old:
                anchor = layer if frame == "all" else f"F{frame}" if layer == "network" else None
                if anchor in old["layers"]:
                    expected = old["layers"][anchor]["arms"][arm]["local"]
                    if measured[profile] != expected:
                        raise ValueError(f"Changed anchor {layer}/{frame}/{arm}")
            del out
        if frame == LAST:
            print(profile, layer, len(result) * len(ARMS), "cells", flush=True)
    return result


def measure_case(model, oracle, name, wave, args, folder, frozen):
    x = pcm_hash(wave.numpy())
    refs = refs_for(folder, name, x)
    if not args.proxy:
        refs["frozen"] = frozen[name]
    replay = Replay(model, wave)
    hashes = fingerprints(replay.base)
    tf_hashes = {key: fingerprints(tracks) for key, tracks in refs.items()}
    old = (
        compare_previous(args.profile, name, x, tf_hashes[args.profile], hashes)
        if args.proxy
        else None
    )
    scores = {key: Score(replay.base, reference) for key, reference in refs.items()}
    baseline = {key: sc.evaluate(replay.base) for key, sc in scores.items()}
    if old and old["baseline"]["local"] != baseline[args.profile]:
        raise ValueError("Baseline did not reproduce")
    result = {
        "input": x,
        "samples": wave.shape[-1],
        "native": hashes,
        "tf": tf_hashes,
        "baseline": baseline,
        "rows": grid(model, oracle, wave, replay, scores, args.profile, old, args.full_synthesis),
        "synthesis": "full" if args.full_synthesis else "local_checked",
    }
    if not args.proxy:
        result["baseline_full"] = {}
        for key, sc in scores.items():
            table = result["baseline_full"][key] = {}
            for stem in STEMS:
                before = ratios(sc.baseline[stem], sc.reference[stem])
                table[stem] = stats(before, before)
                if table[stem]["failed"] != baseline[key]["stems"][stem]["full_failed"]:
                    raise ValueError("Inconsistent full baseline")
                del before
    del replay
    result["global"] = whole_clip(model, wave, scores, old, args.profile)
    return result


@torch.inference_mode()
def worker(args, folder):
    from verify_audio_parity import OfficialGraph, tf

    torch.set_num_threads(2)
    if (
        os.getenv("TF_ENABLE_ONEDNN_OPTS") != "0"
        or os.getenv("DNNL_MAX_CPU_ISA") is not None
        or (os.getenv("ONEDNN_MAX_CPU_ISA") != ("AVX2" if args.profile == "avx2" else None))
    ):
        raise ValueError("Unexpected CPU settings")
    spec, hashes = checked_manifest()
    prefix, converted = check_sources(args.weights, args.upstream_root, spec, hashes)
    frozen = unpack(args.frozen.read_bytes(), spec)
    cases = prepare(args.audio, spec, frozen)
    with closing(OfficialGraph(prefix, STEMS, args.upstream_root)) as oracle:
        if args.stage == "reference":
            reference_worker(oracle, cases, args, folder)
            return
        model = load_model(converted, "cpu")
        if model.config != CONFIG:
            raise ValueError("Unexpected model")
        for name, wave in cases.items():
            print(args.profile, name, "grid", flush=True)
            data = measure_case(model, oracle, name, wave, args, folder, frozen)
            data["versions"] = {
                "torch": str(torch.__version__),
                "tf": tf.__version__,
                "numpy": np.__version__,
            }
            with (folder / f"{args.profile}-{name}.json").open("x") as out:
                json.dump(data, out, allow_nan=False, separators=(",", ":"))
            del data


def combine(args, folder):
    spec, _ = checked_manifest()
    run = {
        "study": "frame-by-layer-v2",
        "release_eligible": False,
        "holdout_opened": False,
        "frames": [FIRST, LAST],
        "core": CORE,
        "support": SUPPORT,
        "stems": STEMS,
        "atol": ATOL,
        "rtol": RTOL,
        "frozen_sha256": spec["sha256"],
        "input_kind": "frozen_stem_sum_proxy" if args.proxy else "verified_calibration",
        "verified_mp3_sha256": None if args.proxy else spec["source"]["audio_sha256"],
        "upstream_commit": spec["source"]["upstream_commit"],
        "converted_sha256": spec["source"]["converted_sha256"],
        "profiles": {},
    }
    for profile in PROFILES:
        run["profiles"][profile] = {}
        for name in CASES:
            data = json.loads((folder / f"{profile}-{name}.json").read_bytes())
            run["profiles"][profile][name] = data
    for name in CASES:
        first, second = [run["profiles"][p][name] for p in PROFILES]
        if any(first[k] != second[k] for k in ("tf", "input", "versions", "samples")):
            raise ValueError("Cross-profile mismatch")
    raw = json.dumps(run, separators=(",", ":"), allow_nan=False).encode()
    with args.output.open("xb") as out:
        out.write(gzip.compress(raw, mtime=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "upstream_root", "frozen"):
        p.add_argument(name, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", type=Path)
    group.add_argument("--proxy", action="store_true")
    p.add_argument("--output", required=True, type=Path, help="Aggregate JSON.gz (new file)")
    p.add_argument(
        "--full-synthesis",
        action="store_true",
        help="Recompute the full inverse FFT for every edit",
    )
    p.add_argument("--profile", choices=PROFILES, help=argparse.SUPPRESS)
    p.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--stage", choices=("reference", "measure"), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.stage:
        worker(args, args.folder)
        return
    if args.output.exists():
        raise FileExistsError("Use a new output path")
    with tempfile.TemporaryDirectory() as temp:
        for stage in ("reference", "measure"):
            for profile in PROFILES:
                env = {
                    **os.environ,
                    "TF_ENABLE_ONEDNN_OPTS": "0",
                    "OMP_NUM_THREADS": "2",
                    "OPENBLAS_NUM_THREADS": "1",
                    "TF_NUM_INTRAOP_THREADS": "2",
                    "TF_NUM_INTEROP_THREADS": "2",
                }
                for name in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"):
                    env.pop(name, None)
                if profile == "avx2":
                    env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        *sys.argv[1:],
                        "--profile",
                        profile,
                        "--stage",
                        stage,
                        "--folder",
                        temp,
                    ],
                    env=env,
                    check=True,
                )
        combine(args, Path(temp))


if __name__ == "__main__":
    main()
