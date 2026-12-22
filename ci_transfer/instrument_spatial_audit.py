"""Audit the instrument decoder with whole-instruction-schedule permutations."""
import argparse
import csv

import numpy as np
from scipy.linalg import solve

from attention_data import SUBJECTS, load_music
from attention_experiment import eligible_ci, music_group
from instrument_encoding import OUT, write_csv
from instrument_spatial import CONFIGS, calibration_draws, fit, read_features


def schedule_pool(data, cohort, draws):
    people = SUBJECTS[cohort]
    instruments = data.labels.reshape(len(people), -1)
    schedules, original = np.unique(instruments, axis=0, return_inverse=True)
    generator = np.random.default_rng(1273)
    assignments = [tuple(original)]
    seen = set(assignments)
    while len(assignments) <= draws:
        candidate = tuple(generator.permutation(original))
        if candidate not in seen:
            seen.add(candidate)
            assignments.append(candidate)
    instrument = schedules[np.array(assignments)].reshape(len(assignments), -1).T
    return 2 * (instrument ^ (data.trials[:, None] // 8)) - 1


def influence(reference, target, source_count):
    weights = np.full(len(reference), 1 / len(reference))
    if source_count and source_count != len(reference):
        weights[:source_count] = .5 / source_count
        weights[source_count:] = .5 / (len(reference) - source_count)
    means = weights @ reference
    centered = reference - means
    scales = np.sqrt(np.maximum(weights @ centered**2, .05 * np.mean(centered**2) + 1e-6))
    root = np.sqrt(weights)
    design = (centered / scales) * root[:, None]
    z = (target - means) / scales
    response = solve(design @ design.T + .5 * np.eye(len(design)), design @ z.T, assume_a="pos").T
    response *= root
    return response + (1 - response.sum(axis=1, keepdims=True)) * weights


def evaluate(cohort, variant, draws):
    data = load_music(cohort)
    feature = read_features(data, variant)
    labels = schedule_pool(data, cohort, draws)
    folds = music_group(data.trials)
    directions = ("forward", "reverse")
    stats = {}
    observed = []
    for person in SUBJECTS[cohort]:
        own = np.flatnonzero(data.people == person)
        for fold in range(4):
            source = np.flatnonzero((data.people != person) & (folds != fold))
            for half, direction in enumerate(directions):
                held = own[(folds[own] == fold) & (data.trials[own] // 8 != half)]
                target = feature[held].reshape(-1, feature.shape[-1])
                real = np.repeat(labels[held], 2, axis=0)
                blocks = eligible_ci(own, data, half, fold, True)
                for budget in (4, 8):
                    for _, local in calibration_draws(blocks, budget // 4, True):
                        for donor, indices, count in ((cohort, np.r_[source, local], len(source)),
                                                       ("personal", local, 0)):
                            reference = feature[indices].mean(axis=1)
                            estimate = influence(reference, target, count) @ labels[indices]
                            if not observed:
                                w, means, intercept = fit(reference, labels[indices, 0], count)
                                np.testing.assert_allclose(estimate[:, 0], (target - means) @ w + intercept,
                                                           atol=1e-10)
                            signed = estimate * real
                            correct = ((signed > 0) + .5 * (signed == 0)).mean(axis=0)
                            stats.setdefault((donor, budget, direction), []).append(correct)
                            stats.setdefault((donor, budget, "combined"), []).append(correct)
                            observed.append(dict(cohort=cohort, person=person, donor=donor, minutes=budget,
                                                 fold=fold, direction=direction, accuracy=correct[0],
                                                 calibration=" ".join(map(str, data.trials[local] + 1))))
        print(f"Instruction-schedule audit · {cohort} · {person}", flush=True)
    summaries = []
    for (donor, budget, direction), scores in sorted(stats.items()):
        values = np.stack(scores).mean(axis=0)
        low, high = np.quantile(values[1:], [.025, .975])
        summaries.append(dict(cohort=cohort, variant=variant, donor=donor, minutes=budget,
                              direction=direction, accuracy=values[0], null_mean=values[1:].mean(),
                              null_lo=low, null_hi=high, permutations=draws,
                              p_upper=(1 + np.count_nonzero(values[1:] >= values[0] - 1e-10)) / (draws + 1)))
    with (OUT / f"spatial_{variant}_all_group.csv").open(newline="") as file:
        reference = {(r["donor"], int(r["minutes"]), r["direction"]): float(r["accuracy"])
                     for r in csv.DictReader(file) if r["cohort"] == cohort and r["draw"] == "all"}
    for r in summaries:
        np.testing.assert_allclose(r["accuracy"], reference[r["donor"], r["minutes"], r["direction"]])
    return summaries, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=SUBJECTS)
    parser.add_argument("variant", choices=CONFIGS)
    parser.add_argument("--draws", type=int, default=511, choices=range(1, 2520), metavar="[1–2519]")
    args = parser.parse_args()
    report, observed = evaluate(args.cohort, args.variant, args.draws)
    name = f"schedule_{args.cohort}_{args.variant}"
    write_csv(f"{name}_group.csv", report)
    write_csv(f"{name}_observed.csv", observed)


if __name__ == "__main__":
    main()
