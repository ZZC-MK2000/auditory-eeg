"""Decode lateral attention from scalp covariance and map it to the instrument."""
import argparse
from itertools import combinations, product

import numpy as np
from scipy.linalg import solve

from attention_data import CHANNELS, SUBJECTS, bandpass, load_music
from attention_experiment import eligible_ci, music_group
from instrument_encoding import summarize, write_csv
from instrument_waveform import WAVE_CACHE, WAVE_RATE

FULL = tuple(range(len(CHANNELS)))
POSTERIOR = tuple(i for i, channel in enumerate(CHANNELS)
                  if channel not in {"FP1", "FP2", "F7", "F8", "F3", "F4", "FZ", "T7", "T8"})
ALPHA = ((8, 13),)
BROAD = ((2, 5), (5, 8), (8, 13), (13, 22), (22, 35))
MIRROR = (("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("T7", "T8"),
          ("C3", "C4"), ("P3", "P4"), ("P7", "P8"), ("O1", "O2"))
CONFIGS = {
    "mirror_alpha": (ALPHA, FULL, "mirror"),
    "mirror_multiband": (BROAD, FULL, "mirror"),
    "mirror_posterior": (BROAD, POSTERIOR, "mirror"),
    "tangent_multiband": (BROAD, FULL, "tangent"),
    "tangent_posterior": (BROAD, POSTERIOR, "tangent"),
    "tangent_posterior_low": (BROAD[:3], POSTERIOR, "tangent"),
    "tangent_posterior_high": (BROAD[3:], POSTERIOR, "tangent"),
    "lateral_alpha": (ALPHA, FULL, "lateral"),
    "lateral_multiband": (BROAD, FULL, "lateral"),
    "lateral_posterior": (BROAD, POSTERIOR, "lateral"),
    "lateral_centered": (BROAD, FULL, "lateral"),
    "lateral_posterior_centered": (BROAD, POSTERIOR, "lateral"),
}


def epoch_covariance(eeg, band):
    filtered = bandpass(eeg, WAVE_RATE, band)
    filtered -= filtered.mean(axis=0, keepdims=True)
    n = 50 * WAVE_RATE
    windows = np.stack([filtered[:, second * WAVE_RATE:second * WAVE_RATE + n] for second in (2, 62)])
    windows = windows.reshape(2, len(eeg), 5, -1).transpose(0, 2, 1, 3)
    windows -= windows.mean(axis=-1, keepdims=True)
    cov = (windows @ windows.swapaxes(-2, -1)) / windows.shape[-1]
    channel_mean = np.maximum(np.trace(cov, axis1=-2, axis2=-1) / len(eeg), 1e-8)
    return cov / channel_mean[..., None, None]


def cov_features(cov, channels, kind):
    labels = [CHANNELS[i] for i in channels]
    pairs = [(labels.index(a), labels.index(b)) for a, b in MIRROR if a in labels and b in labels]
    if kind == "mirror":
        left, right = zip(*pairs)
        log_power = np.log(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), 1e-6))
        return log_power[..., left] - log_power[..., right]
    eig, basis = np.linalg.eigh(cov + .10 * np.eye(len(channels)))
    log_cov = (basis * np.log(eig)[..., None, :]) @ basis.swapaxes(-2, -1)
    i, j = np.triu_indices(len(channels))
    if kind == "lateral":
        reflected = np.arange(len(channels))
        for left, right in pairs:
            reflected[left], reflected[right] = right, left
        image = log_cov[..., reflected[i], reflected[j]]
        return (log_cov[..., i, j] - image) * np.where(i == j, 1, np.sqrt(2)) / 2
    return log_cov[..., i, j] * np.where(i == j, 1, np.sqrt(2))


def read_features(data, name):
    bands, channels, kind = CONFIGS[name]
    features = []
    for person, trial in zip(data.people, data.trials, strict=True):
        path = WAVE_CACHE / f"{person}_{int(trial) + 1:02}.npz"
        with np.load(path) as source:
            eeg = source["eeg"][list(channels)]
        values = [cov_features(epoch_covariance(eeg, band), channels, kind) for band in bands]
        features.append(np.concatenate(values, axis=-1).mean(axis=1))
    return np.array(features)


def fit(features, labels, source_count, center=True):
    weights = np.full(len(features), 1 / len(features))
    if source_count and source_count != len(features):
        weights[:source_count] = .5 / source_count
        weights[source_count:] = .5 / (len(features) - source_count)
    means = weights @ features if center else np.zeros(features.shape[-1])
    centered = features - means
    scales = np.sqrt(np.maximum(weights @ centered**2, .05 * np.mean(centered**2) + 1e-6))
    centered = centered / scales
    average = weights @ labels if center else 0.
    x = centered * np.sqrt(weights[:, None])
    dual = solve(x @ x.T + .5 * np.eye(len(x)), (labels - average) * np.sqrt(weights), assume_a="pos")
    return x.T @ dual / scales, means, average


def score_rows(data, features, test, model, **fields):
    w, means, average = model
    relative_side = (features[test] - means) @ w + average
    predicted = relative_side * (1 - 2 * (data.trials[test] // 8))[:, None]
    for j, row in enumerate(test):
        label = int(data.labels[row])
        for minute in range(2):
            signed = float((2 * label - 1) * predicted[j, minute])
            yield dict(**fields, person=data.people[row], trial=int(data.trials[row]), minute=minute,
                       label=label, correct=float(signed > 0) + .5 * (signed == 0), margin=signed,
                       chance_correct=.5)


def calibration_draws(choices, count, exhaustive):
    if exhaustive:
        for first, second in product(*(combinations(block, count) for block in choices)):
            yield "all", np.array(first + second)
    else:
        for draw in ("early", "late"):
            yield draw, np.concatenate([block[:count] if draw == "early" else block[-count:] for block in choices])


def evaluate(name, data_by_cohort, exhaustive=False):
    rows = []
    subject_center = name.endswith("_centered")
    features_by_cohort = {group: read_features(data, name) for group, data in data_by_cohort.items()}
    sides_by_cohort = {group: 2 * (data.labels ^ (data.trials // 8)) - 1 for group, data in data_by_cohort.items()}
    for cohort, data in data_by_cohort.items():
        features = features_by_cohort[cohort]
        side = sides_by_cohort[cohort]
        for person in SUBJECTS[cohort]:
            own = np.flatnonzero(data.people == person)
            for fold in range(4):
                test_group = own[music_group(data.trials[own]) == fold]
                shared = dict(cohort=cohort, variant=name, fold=fold)
                priors = {}
                for donor in ((cohort, "NH") if exhaustive and cohort == "CI" else (cohort,)):
                    source = data_by_cohort[donor]
                    train = (source.people != person) & (music_group(source.trials) != fold)
                    x = features_by_cohort[donor][train].mean(axis=1)
                    y = sides_by_cohort[donor][train]
                    model = fit(x, y, len(x))
                    rows.extend(score_rows(data, features, test_group, model, **shared, donor=donor,
                                           minutes=0, direction="both", draw="none", calibration=""))
                    if subject_center:
                        people = source.people[train]
                        for source_person in np.unique(people):
                            group = people == source_person
                            x[group] -= x[group].mean(0)
                    priors[donor] = x, y
                for half in (0, 1):
                    test = test_group[data.trials[test_group] // 8 != half]
                    direction = "forward" if half == 0 else "reverse"
                    choices = eligible_ci(own, data, half, fold, True)
                    for minutes in (4, 8):
                        for draw, local in calibration_draws(choices, minutes // 4, exhaustive):
                            assert len(set(side[local])) == 2 and fold not in music_group(data.trials[local])
                            x = features[local].mean(axis=1)
                            y = side[local]
                            calibration = " ".join(map(str, data.trials[local] + 1))
                            baseline = x.mean(axis=0) if subject_center else 0.
                            x -= baseline
                            models = {"personal": fit(x, y, 0, center=not subject_center)}
                            for donor, (prior_x, prior_y) in priors.items():
                                models[donor] = fit(np.concatenate((prior_x, x)), np.r_[prior_y, y], len(prior_y),
                                                    center=not subject_center)
                            for donor, model in models.items():
                                w, means, intercept = model
                                model = w, means + baseline, intercept
                                rows.extend(score_rows(data, features, test, model, **shared, donor=donor,
                                                       minutes=minutes, direction=direction, draw=draw,
                                                       calibration=calibration))
            print(f"{name} · held out {person}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", choices=CONFIGS, nargs="+", default=list(CONFIGS))
    parser.add_argument("--all-draws", action="store_true")
    args = parser.parse_args()
    data = {cohort: load_music(cohort) for cohort in SUBJECTS}
    for variant in args.variants:
        rows = evaluate(variant, data, args.all_draws)
        suffix = "_all" if args.all_draws else ""
        write_csv(f"spatial_{variant}{suffix}_predictions.csv", rows)
        summary = summarize([dict(r, shifted_correct=r["chance_correct"], shifted_margin=0.) for r in rows])
        # The spatial model consumes EEG and the routing table, without aligned audio.
        # Keep its 50% reference distinct from stimulus displacement tests.
        renamed = [{"chance" + k[len("shifted"):] if k.startswith("shifted") else k: v
                    for k, v in row.items() if not k.startswith("margin_gap")} for row in summary]
        write_csv(f"spatial_{variant}{suffix}_group.csv", renamed)


if __name__ == "__main__":
    main()
