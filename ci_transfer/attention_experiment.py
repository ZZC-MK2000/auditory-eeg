"""Evaluate music-attention models with subject and grouped stimulus holdouts."""
import argparse
import csv
from dataclasses import replace

import numpy as np

from attention_data import CHANNELS, OUT, SUBJECTS, load_dtu, load_music
from linear_attention import LAGS, LinearTask, SHIFT, blend, fit, summarize_decisions

CONFIGS = {"ridge": (1, False, 1), "ridge_multiband": (4, False, 1),
           "cca": (4, False, 2), "trf": (1, True, 1),
           "ridge_dense": (1, False, 1), "cca_dense": (4, False, 2),
           "ridge_contrast": (1, False, 1), "cca_contrast": (4, False, 2),
           "trf_multiband": (4, True, 1), "trf_dense": (1, True, 1)}
ALPHAS = (.03, .1, .3)
SOURCES = ("personal", "nh", "dtu", "dtu_nh")


def music_group(trials):
    # Every fold takes one complete presentation per experimental block.
    return trials % 4


def select_alpha(task, source_rows, allowed, kind, components):
    people = task.data.people
    alphas = {alpha: [] for alpha in ALPHAS}
    for person in np.unique(people[source_rows]):
        train = source_rows[people[source_rows] != person]
        valid = allowed[people[allowed] == person]
        for alpha in ALPHAS:
            model = fit(kind, task.moments.average(train), alpha, components)
            correct, _ = summarize_decisions(task.score(valid, model), task.data.labels[valid])
            alphas[alpha].append(float(correct.mean()))
    return max(ALPHAS, key=lambda alpha: (np.mean(alphas[alpha]), -abs(np.log(alpha / .1))))


def rows_to_score(task, indices, model, **fields):
    expected = task.data.labels[indices]
    values = task.score(indices, model)
    shifted = task.score(indices, model, shift=SHIFT)
    swapped = task.score(indices[:1], model, swap=True)
    np.testing.assert_allclose(swapped, values[:1, :, ::-1], atol=2e-6)
    accuracy, margins = summarize_decisions(values, expected)
    sh_accuracy, sh_margins = summarize_decisions(shifted, expected)
    for j, index in enumerate(indices):
        for minute in range(values.shape[1]):
            yield dict(**fields, person=task.data.people[index], trial=int(task.data.trials[index]),
                       minute=minute, label=int(expected[j]), score_cello=float(values[j, minute, 0]),
                       score_clarinet=float(values[j, minute, 1]), correct=accuracy[j, minute],
                       shifted_correct=sh_accuracy[j, minute], margin=margins[j, minute],
                       shifted_margin=sh_margins[j, minute])


def nh_evaluation(data, name):
    bands, forward, ncomp = CONFIGS[name]
    kind = name.split("_")[0]
    dense_lags = name.endswith("_dense")
    contrast = name.endswith("_contrast")
    task = LinearTask(data, bands=bands, forward=forward, contrast=contrast,
                      lags=tuple(range(11)) if dense_lags else LAGS)
    group = music_group(data.trials)
    results = []
    for hold in SUBJECTS["NH"]:
        for fold in range(4):
            test = np.flatnonzero((data.people == hold) & (group == fold))
            for protocol, omitted in (("seen", (fold + 1) % 4), ("unseen", fold)):
                train = np.flatnonzero((data.people != hold) & (group != omitted))
                assert len(train) == 84 and len(test) == 4
                alpha = select_alpha(task, train, train, kind, ncomp)
                model = fit(kind, task.moments.average(train), alpha, ncomp)
                results.extend(rows_to_score(task, test, model, stage="NH", variant=name, source="nh",
                                             protocol=protocol, fold=fold, direction="both",
                                             minutes=0, alpha=alpha))
        print(f"{name} held out {hold}", flush=True)
    return results


def eligible_ci(train_rows, data, half, fold, new_music):
    # Match calibration sizes and balance while keeping the test stimuli absent in the unseen condition.
    choices = []
    for block in range(2 * half, 2 * half + 2):
        rows = train_rows[data.trials[train_rows] // 4 == block]
        if new_music:
            rows = rows[music_group(data.trials[rows]) != fold]
        choices.append(rows)
    return choices


def ci_evaluation(nh, ci, name, sources, sensitivity=None):
    bands, forward, ncomp = CONFIGS[name]
    if bands != 1 and any(source.startswith("dtu") for source in sources):
        raise ValueError("DTU's cached publisher envelopes provide only a broadband target.")
    kind = name.split("_")[0]
    lags = tuple(range(11)) if name.endswith("_dense") else LAGS
    contrast = name.endswith("_contrast")
    source_task = LinearTask(nh, bands=bands, forward=forward, lags=lags, contrast=contrast)
    target_task = LinearTask(ci, bands=bands, forward=forward, lags=lags, contrast=contrast)
    dtu_moments = None
    if any(source.startswith("dtu") for source in sources):
        dtu = load_dtu()
        dtu_task = LinearTask(dtu, bands=1, forward=forward, lags=lags, contrast=contrast)
        dtu_moments = dtu_task.moments.average(np.arange(len(dtu.labels)))
    rows = []
    variant = name if sensitivity is None else f"{name}_{sensitivity}"
    for fold in range(4):
        group = music_group(nh.trials)
        for protocol, omitted in (("seen", (fold + 1) % 4), ("unseen", fold)):
            source_indices = np.flatnonzero(group != omitted)
            alpha = select_alpha(source_task, source_indices, source_indices, kind, ncomp)
            nh_moments = source_task.moments.average(source_indices)
            source_options = {"personal": None, "nh": nh_moments, "dtu": dtu_moments,
                              "dtu_nh": blend(dtu_moments, nh_moments, .25)}
            for person in SUBJECTS["CI"]:
                person_rows = np.flatnonzero(ci.people == person)
                for half in (0, 1):
                    direction = "forward" if half == 0 else "reverse"
                    test = person_rows[(ci.trials[person_rows] // 8 != half)
                                       & (music_group(ci.trials[person_rows]) == fold)]
                    choices = eligible_ci(person_rows, ci, half, fold, protocol == "unseen")
                    assert len(test) == 2 and len(set(ci.labels[test])) == 2
                    for minutes in (0, 4, 8):
                        personal = None
                        if minutes:
                            count = minutes // 4
                            chosen = np.concatenate([block[-count:] if sensitivity == "last_calibration"
                                                     else block[:count] for block in choices])
                            assert len(chosen) == minutes // 2
                            assert ci.labels[chosen].sum() == len(chosen) // 2
                            assert not set(chosen) & set(test)
                            if protocol == "unseen":
                                assert not set(ci.trials[chosen]) & set(ci.trials[test])
                            personal = target_task.moments.average(chosen)
                        for source in sources:
                            prior = source_options[source]
                            if prior is None and personal is None:
                                continue
                            model = fit(kind, blend(prior, personal), alpha, ncomp)
                            rows.extend(rows_to_score(target_task, test, model, stage="CI", variant=variant,
                                                      source=source, protocol=protocol, fold=fold,
                                                      direction=direction, minutes=minutes, alpha=alpha))
            print(f"{name} {protocol} CI fold {fold + 1}/4", flush=True)
    return rows


def speech_check():
    data = load_dtu()
    task = LinearTask(data)
    rows = []
    for person in np.unique(data.people):
        mask = data.people == person
        train = np.flatnonzero(~mask & (data.groups % 4 != 0))
        test = np.flatnonzero(mask & (data.groups % 4 == 0))
        if not len(test):
            continue
        model = fit("ridge", task.moments.average(train), .1)
        values = task.score(test, model)
        shifted = task.score(test, model, shift=SHIFT)
        acc, margin = summarize_decisions(values, data.labels[test])
        control, shifted_margin = summarize_decisions(shifted, data.labels[test])
        rows.append(dict(person=person, trials=len(test), accuracy=float(acc.mean()),
                         shifted_accuracy=float(control.mean()), margin=float(margin.mean()),
                         shifted_margin=float(shifted_margin.mean())))
    write_csv("DTU_interface_check.csv", rows)
    print(f"DTU participants: {len(rows)}. Accuracy {np.mean([r['accuracy'] for r in rows]):.3f}. "
          f"Shifted {np.mean([r['shifted_accuracy'] for r in rows]):.3f}.", flush=True)


def write_csv(file, rows):
    path = OUT / file
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def without_lateral_electrodes(data):
    eeg = data.eeg.copy()
    active = np.array([c not in {"T7", "T8", "P7", "P8"} for c in CHANNELS])
    kept = eeg[:, active]
    kept -= kept.mean(axis=1, keepdims=True)
    eeg[:, active] = kept
    eeg[:, ~active] = 0
    return replace(data, eeg=eeg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("NH", "CI", "DTU"), required=True)
    parser.add_argument("--models", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=["personal", "nh"])
    parser.add_argument("--sensitivity", choices=("exclude_lateral", "last_calibration"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "DTU":
        speech_check()
        return
    nh = load_music("NH")
    ci = load_music("CI") if args.stage == "CI" else None
    if args.sensitivity and (ci is None or any(src.startswith("dtu") for src in args.sources)):
        parser.error("--sensitivity applies to CI with normal-hearing or personal calibration")
    if args.sensitivity == "exclude_lateral":
        nh, ci = without_lateral_electrodes(nh), without_lateral_electrodes(ci)
    for name in args.models:
        rows = (nh_evaluation(nh, name) if ci is None
                else ci_evaluation(nh, ci, name, args.sources, args.sensitivity))
        output_name = name if args.sensitivity is None else f"{name}_{args.sensitivity}"
        write_csv(f"{args.stage}_{output_name}.csv", rows)
        print(f"Wrote {len(rows)} minute-level scores for {name}", flush=True)


if __name__ == "__main__":
    main()
