"""Post-hoc 2x2 output-convolution study, holding five wide D6s and piano output fixed."""

from functools import partial

from study_frame_grid import STEMS, fingerprints, ratios, split_precision
from verify_original_candidates import launch, measure, replay

HEADS = {
    "D6_p_all": ("piano",),
    "add_drums": ("piano", "drums"),
    "add_bass": ("piano", "bass"),
    "add_both": ("piano", "drums", "bass"),
    "all_tail": STEMS,
}
# Left drum regression coordinates discovered on the original calibration.
# No corresponding changes to inference. Positions are for reporting only.
SAMPLES = {479832: (291384, 291388), 1048713: (684081,)}


def score_heads(model, wave, local, frozen):
    results = {}
    baseline = split_precision(model, wave, STEMS, HEADS["D6_p_all"])
    for key, heads in HEADS.items():
        pred = baseline if key == "D6_p_all" else split_precision(model, wave, STEMS, heads)
        row = results[key] = {"hashes": fingerprints(pred)}
        for mode, reference in (("frozen", frozen), ("local", local)):
            row[mode] = {s: measure(baseline[s], pred[s], reference[s]) for s in STEMS}
            selected = SAMPLES.get(wave.shape[-1])
            if selected:
                value = ratios(
                    pred["drums"].numpy()[0, list(selected)], reference["drums"][0, list(selected)]
                )
                row[mode]["drums"]["left_ratios"] = {
                    str(sample): float(abs(v)) for sample, v in zip(selected, value, strict=True)
                }
        del pred
    return results


if __name__ == "__main__":
    launch(
        partial(replay, score=score_heads),
        __file__,
        __doc__,
        study="verified-calibration-cpu-heads-v1",
        exploratory=True,
        baseline="D6_p_all",
        wide_output=HEADS,
        wide_d6=STEMS,
    )
