"""Leakage-audited song-recognition baselines on 5-second auditory EEG caches."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_music_caption_alignment import make_splits


def log_bandpower(eeg, rate=200):
    spectrum = np.fft.rfft(eeg.astype(np.float64), axis=-1)
    power = np.abs(spectrum) ** 2 / eeg.shape[-1]
    frequencies = np.fft.rfftfreq(eeg.shape[-1], 1 / rate)
    edges = np.geomspace(1, 45, 23)
    features = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (frequencies >= low) & (frequencies < high)
        features.append(np.log(power[..., mask].mean(axis=-1) + 1e-12))
    return np.stack(features, axis=-1).reshape(len(eeg), -1).astype(np.float32)


def subject_standardize(features, rows, train, n_subjects):
    means = np.zeros((n_subjects, features.shape[1]), dtype=np.float64)
    scales = np.ones_like(means)
    for subject in range(n_subjects):
        selected = train[rows[train, 0] == subject]
        means[subject] = features[selected].mean(axis=0)
        scales[subject] = features[selected].std(axis=0).clip(1e-3)
    return ((features - means[rows[:, 0]]) / scales[rows[:, 0]]).astype(np.float32)


def recording_standardize(features, rows, songs):
    result = features.copy()
    for subject, song in np.unique(np.column_stack((rows[:, 0], songs[rows[:, 1]])), axis=0):
        selected = (rows[:, 0] == subject) & (songs[rows[:, 1]] == song)
        result[selected] = (features[selected] - features[selected].mean(axis=0)) / features[selected].std(axis=0).clip(1e-3)
    return result


def fit_classifier(features, labels, c):
    return make_pipeline(StandardScaler(), PCA(n_components=min(128, len(features) - 1, features.shape[1]), random_state=0),
                         LogisticRegression(C=c, max_iter=1500, class_weight="balanced")).fit(features, labels)


def scores(model, features, n_classes):
    probabilities = model.predict_proba(features)
    result = np.zeros((len(features), n_classes), dtype=np.float64)
    result[:, model.classes_.astype(int)] = probabilities
    return result


def aggregate_trials(probabilities, rows, labels):
    predictions = probabilities.argmax(axis=1)
    keys, inverse = np.unique(np.column_stack((rows[:, 0], labels)), axis=0, return_inverse=True)
    totals = np.zeros((len(keys), probabilities.shape[1]))
    np.add.at(totals, inverse, probabilities)
    trial_predictions = totals.argmax(axis=1)
    return {
        "window_top1": float(accuracy_score(labels, predictions)),
        "trial_top1": float(accuracy_score(keys[:, 1], trial_predictions)),
        "windows": int(len(labels)),
        "trials": int(len(keys)),
    }


def adaptive_prototypes(features, rows, labels, train, n_subjects, n_classes):
    global_centers = np.stack([features[train[labels[train] == song]].mean(axis=0) for song in range(n_classes)])
    subject_centers = np.repeat(global_centers[None], n_subjects, axis=0)
    for subject in range(n_subjects):
        selected = train[rows[train, 0] == subject]
        for song in range(n_classes):
            group = selected[labels[selected] == song]
            if len(group):
                subject_centers[subject, song] = features[group].mean(axis=0)
    return subject_centers[rows[:, 0]]


def per_subject_classifier(features, rows, labels, train, validation, test, n_subjects,
                           return_probabilities=False, n_classes=None):
    n_classes = int(labels.max()) + 1 if n_classes is None else n_classes
    validation_probabilities = np.zeros((len(validation), n_classes))
    test_probabilities = np.zeros((len(test), n_classes))
    selected = {}
    for subject in range(n_subjects):
        subject_train = train[rows[train, 0] == subject]
        subject_validation = validation[rows[validation, 0] == subject]
        subject_test = test[rows[test, 0] == subject]
        best = None
        for c in (0.001, 0.01, 0.1, 1.0, 10.0):
            model = fit_classifier(features[subject_train], labels[subject_train], c)
            probabilities = scores(model, features[subject_validation], n_classes)
            metrics = aggregate_trials(probabilities, rows[subject_validation], labels[subject_validation])
            selection = (metrics["trial_top1"], metrics["window_top1"])
            if best is None or selection > best[0]:
                best = selection, c, model, metrics
        _, c, model, metrics = best
        validation_probabilities[np.isin(validation, subject_validation)] = scores(model, features[subject_validation], n_classes)
        test_probabilities[np.isin(test, subject_test)] = scores(model, features[subject_test], n_classes)
        selected[str(subject)] = {"c": c, "validation": metrics}
    result = {"validation": aggregate_trials(validation_probabilities, rows[validation], labels[validation]),
              "test": aggregate_trials(test_probabilities, rows[test], labels[test]), "subjects": selected}
    if return_probabilities:
        return result, validation_probabilities, test_probabilities
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("trial", "block"), default="block")
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    with np.load(args.cache / "targets.npz") as data:
        rows = data["rows"]
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    features = np.concatenate([log_bandpower(eeg[start:start + 128]) for start in range(0, len(eeg), 128)])
    songs = np.array([clip["song"] for clip in manifest["clips"]])
    song_ids = np.unique(songs)
    labels = np.searchsorted(song_ids, songs[rows[:, 1]])
    n_classes = len(song_ids)
    splits = make_splits(manifest, rows, songs, args.split)
    test_name = "test_block" if args.split == "block" else "test_trial"
    train, validation, test = (splits[name] for name in ("train", "val", test_name))
    variants = {
        "global": features,
        "subject_standardized": subject_standardize(features, rows, train, len(manifest["subjects"])),
        "recording_standardized": recording_standardize(features, rows, songs),
    }
    results = {}
    for name, values in variants.items():
        best = None
        for c in (0.001, 0.01, 0.1, 1.0, 10.0):
            model = fit_classifier(values[train], labels[train], c)
            validation_metrics = aggregate_trials(scores(model, values[validation], n_classes), rows[validation], labels[validation])
            selection = (validation_metrics["trial_top1"], validation_metrics["window_top1"])
            if best is None or selection > best[0]:
                best = selection, c, model, validation_metrics
        _, c, model, validation_metrics = best
        results[name] = {"validation": validation_metrics, "test": aggregate_trials(scores(model, values[test], n_classes), rows[test], labels[test]),
                         "selected_c": c}
        print(name, results[name], flush=True)
        key = f"{name}_per_subject_logistic"
        results[key] = per_subject_classifier(values, rows, labels, train, validation, test, len(manifest["subjects"]))
        print(key, {name: results[key][name] for name in ("validation", "test")}, flush=True)
    for name, values in variants.items():
        prototypes = adaptive_prototypes(values, rows, labels, train, len(manifest["subjects"]), n_classes)
        normalized = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
        normalized_prototypes = prototypes / np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8)
        probabilities = np.einsum("nd,nkd->nk", normalized, normalized_prototypes)
        key = f"{name}_adaptive_centroid"
        results[key] = {"test": aggregate_trials(probabilities[test], rows[test], labels[test])}
        print(key, results[key], flush=True)
    report = {"protocol": args.split, "dataset": manifest["dataset"], "classes": n_classes,
              "chance": 1 / n_classes, "constant_top1": float(np.bincount(labels[test]).max() / len(test)),
              "n_by_split": {name: len(indices) for name, indices in splits.items()},
              "feature": f"{eeg.shape[1]} channels x 22 log-spaced 1-45 Hz bands", "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
