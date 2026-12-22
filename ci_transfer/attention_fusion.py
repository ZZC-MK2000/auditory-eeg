"""Test whether frozen MUSIN-G representations improve envelope tracking."""
import argparse
from collections import defaultdict
import time

import numpy as np
from scipy.optimize import minimize

from attention_data import CACHE, SUBJECTS, load_music
from attention_experiment import eligible_ci, music_group, write_csv
from evaluate import CACHE as CLAP_CACHE
from evaluate import INSTRUMENTS, edf_arrays, models, representations, save_features
from fetch import ROOT
from linear_attention import LinearTask, SHIFT, blend, fit, summarize_decisions


def prepare(cohort):
    networks = models()
    while True:
        remaining = 0
        for person in SUBJECTS[cohort]:
            for trial in range(1, 17):
                out = CACHE / f"moe_{person}_{trial:02}.npz"
                source = CACHE / f"{person}_{trial:02}.npz"
                if out.exists():
                    continue
                if not source.exists():
                    remaining += 1
                    continue
                with np.load(source) as data:
                    offset = int(round(float(data["shift_samples"]) * 8))
                edf = ROOT / "data set" / person / "EEG" / f"EEG_{trial:02}.edf"
                eeg, weights, _, _ = edf_arrays(edf)
                embeds = {}
                for kind, net in networks.items():
                    features, _ = representations(eeg, weights, {"trained": net}, offset)
                    embeds[kind] = features["projected"].reshape(2, 11, 512)
                save_features(out, **embeds)
        if remaining == 0:
            break
        time.sleep(45)


def content_scores(data):
    audio = []
    for trial in range(1, 17):
        pair = []
        for name in INSTRUMENTS:
            with np.load(CLAP_CACHE / f"{name}_{trial:02}.npz") as z:
                pair.append(z["embeddings"].reshape(2, 12, 512))
        audio.append(np.stack(pair))
    actual, shifted = defaultdict(list), defaultdict(list)
    for person, trial in zip(data.people, data.trials, strict=True):
        with np.load(CACHE / f"moe_{person}_{trial + 1:02}.npz") as eeg:
            for kind in ("trained", "random"):
                actual[kind].append(np.einsum("mtf,cmtf->mc", eeg[kind], audio[trial][:, :, :11]) / 11)
                shifted[kind].append(np.einsum("mtf,cmtf->mc", eeg[kind], audio[trial][:, :, 1:]) / 11)
    return {kind: (np.stack(actual[kind]), np.stack(shifted[kind])) for kind in actual}


def fusion_weights(task, indices, actual_content, kind):
    logits = []
    for person in np.unique(task.data.people[indices]):
        selection = task.data.people[indices] == person
        model = fit(kind, task.moments.average(indices[~selection]), .1)
        valid = indices[selection]
        temporal = task.score(valid, model)
        labels = task.data.labels[valid]
        _, t = summarize_decisions(temporal, labels)
        _, c = summarize_decisions(actual_content[valid], labels)
        logits.extend(np.stack([t.ravel(), c.ravel()], axis=-1))
    values = np.array(logits)
    scale = np.maximum(np.sqrt(np.mean(values**2, axis=0)), 1e-8)
    values /= scale
    obj = lambda w: np.logaddexp(0, -values @ w).mean() + .05 * (w**2).sum()
    result = minimize(obj, np.ones(2), bounds=[(0, 10), (0, 10)], method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x / scale


def export(data, test, values, shifted, weights, **fields):
    labels = data.labels[test]
    correct, margin = summarize_decisions(values, labels)
    sh_correct, sh_margin = summarize_decisions(shifted, labels)
    for index, row in enumerate(test):
        for minute in range(values.shape[1]):
            yield dict(**fields, person=data.people[row], trial=int(data.trials[row]), minute=minute,
                       label=int(labels[index]), score_cello=values[index, minute, 0],
                       score_clarinet=values[index, minute, 1], correct=correct[index, minute],
                       shifted_correct=sh_correct[index, minute], margin=margin[index, minute],
                       shifted_margin=sh_margin[index, minute], temporal_weight=weights[0],
                       content_weight=weights[1])


def score_variants(task, test, model, content, weights, prefix="", **fields):
    temporal = task.score(test, model)
    wrong = task.score(test, model, shift=SHIFT)
    baseline = "fusion_ridge" if not prefix else "trf_fusion_base"
    yield from export(task.data, test, temporal, wrong, (1, 0), variant=baseline, **fields)
    for kind, (actual, shifted) in content.items():
        a, b = weights[kind]
        if not prefix:
            yield from export(task.data, test, actual[test], shifted[test], (0, 1),
                              variant=f"content_{kind}", **fields)
        yield from export(task.data, test, a * temporal + b * actual[test],
                          a * wrong + b * shifted[test], (a, b), variant=f"{prefix}fusion_{kind}", **fields)


def evaluate_nh(nh, kind):
    task = LinearTask(nh, forward=kind == "trf")
    prefix = "trf_" if kind == "trf" else ""
    content = content_scores(nh)
    rows = []
    groups = music_group(nh.trials)
    for person in SUBJECTS["NH"]:
        for fold in range(4):
            test = np.flatnonzero((nh.people == person) & (groups == fold))
            for protocol, omitted in (("seen", (fold + 1) % 4), ("unseen", fold)):
                train = np.flatnonzero((nh.people != person) & (groups != omitted))
                model = fit(kind, task.moments.average(train), .1)
                weights = {k: fusion_weights(task, train, v[0], kind) for k, v in content.items()}
                rows.extend(score_variants(task, test, model, content, weights, stage="NH", source="nh",
                                           protocol=protocol, fold=fold, minutes=0, direction="both",
                                           prefix=prefix))
        print(f"{kind} fusion held out {person}", flush=True)
    return rows


def evaluate_ci(nh, ci, kind):
    source = LinearTask(nh, forward=kind == "trf")
    target = LinearTask(ci, forward=kind == "trf")
    prefix = "trf_" if kind == "trf" else ""
    nh_content, ci_content = content_scores(nh), content_scores(ci)
    groups = music_group(nh.trials)
    rows = []
    for fold in range(4):
        for protocol, omitted in (("seen", (fold + 1) % 4), ("unseen", fold)):
            train = np.flatnonzero(groups != omitted)
            prior = source.moments.average(train)
            weights = {k: fusion_weights(source, train, v[0], kind) for k, v in nh_content.items()}
            for person in SUBJECTS["CI"]:
                personal = np.flatnonzero(ci.people == person)
                for half in (0, 1):
                    test = personal[(ci.trials[personal] // 8 != half)
                                    & (music_group(ci.trials[personal]) == fold)]
                    choices = eligible_ci(personal, ci, half, fold, protocol == "unseen")
                    for minutes in (0, 4, 8):
                        cal = None
                        if minutes:
                            cal = target.moments.average(np.concatenate([b[:minutes // 4] for b in choices]))
                        model = fit(kind, blend(prior, cal), .1)
                        rows.extend(score_variants(target, test, model, ci_content, weights,
                                                   stage="CI", source="nh", protocol=protocol, fold=fold,
                                                   prefix=prefix,
                                                   direction="forward" if half == 0 else "reverse", minutes=minutes))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("NH", "CI"), required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--base", choices=("ridge", "trf"), default="ridge")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.stage)
    else:
        nh = load_music("NH")
        results = (evaluate_nh(nh, args.base) if args.stage == "NH"
                   else evaluate_ci(nh, load_music("CI"), args.base))
        suffix = "_trf" if args.base == "trf" else ""
        write_csv(f"{args.stage}_fusion{suffix}.csv", results)
