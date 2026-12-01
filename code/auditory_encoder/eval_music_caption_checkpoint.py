"""Evaluate a trained caption MoE with subject-specific song and attribute readouts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from eval_nmedt_trial_baselines import aggregate_trials, fit_classifier, log_bandpower, per_subject_classifier
from train_music_caption_alignment import MusicCaptionEncoder, make_splits, song_identification


def attribute_readout(embeddings, rows, labels, train, validation, test, n_subjects):
    n_attributes = labels.shape[1]
    validation_probabilities = np.zeros((len(validation), n_attributes))
    test_probabilities = np.zeros((len(test), n_attributes))
    for subject in range(n_subjects):
        subject_train = train[rows[train, 0] == subject]
        subject_validation = validation[rows[validation, 0] == subject]
        subject_test = test[rows[test, 0] == subject]
        for attribute in range(n_attributes):
            target = labels[:, attribute]
            if len(np.unique(target[subject_train])) < 2:
                value = float(target[subject_train].mean())
                validation_probabilities[np.isin(validation, subject_validation), attribute] = value
                test_probabilities[np.isin(test, subject_test), attribute] = value
                continue
            best = None
            for c in (0.001, 0.01, 0.1, 1.0, 10.0):
                model = fit_classifier(embeddings[subject_train], target[subject_train], c)
                probabilities = model.predict_proba(embeddings[subject_validation])[:, 1]
                accuracy = float(((probabilities >= 0.5) == target[subject_validation]).mean())
                if best is None or accuracy > best[0]:
                    best = accuracy, model
            model = best[1]
            validation_probabilities[np.isin(validation, subject_validation), attribute] = model.predict_proba(
                embeddings[subject_validation])[:, 1]
            test_probabilities[np.isin(test, subject_test), attribute] = model.predict_proba(embeddings[subject_test])[:, 1]
    return validation_probabilities, test_probabilities


DISPLAY_NAMES = {
    "dense_onsets": "dense rhythmic attacks",
    "bright_timbre": "bright timbre",
    "bass_heavy": "prominent bass",
    "wide_dynamics": "wide dynamics",
    "fast_tempo": "fast tempo",
}


def describe(prediction, names):
    present = [DISPLAY_NAMES.get(name, name.replace("_", " ")) for name, value in zip(names, prediction, strict=True) if value]
    if not present:
        return "No listed rhythm or timbre attribute is prominent."
    return "The music has " + ", ".join(present) + "."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("block", "trial"), default="block")
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    with np.load(args.cache / "targets.npz") as data:
        rows = data["rows"]
    songs = np.array([clip["song"] for clip in manifest["clips"]])
    song_ids = np.unique(songs)
    labels = np.searchsorted(song_ids, songs[rows[:, 1]])
    n_classes = len(song_ids)
    splits = make_splits(manifest, rows, songs, args.split)
    test_name = "test_block" if args.split == "block" else "test_trial"
    train, validation, test = (splits[name] for name in ("train", "val", test_name))
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = MusicCaptionEncoder(checkpoint["state_dict"]["spatial_filters"], **checkpoint["model"]).eval()
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    encoded = {name: [] for name in ("song", "caption", "song_tokens", "song_band")}
    with torch.inference_mode():
        for start in range(0, len(eeg), 64):
            waveform = torch.from_numpy(eeg[start:start + 64].copy()).to(device)
            features = model.band_features(waveform)
            for task in ("song", "caption"):
                tokens, _, embedding = model(features, task=task)
                encoded[task].append(embedding.cpu().numpy())
                if task == "song":
                    encoded["song_tokens"].append(tokens.flatten(1).cpu().numpy())
                    encoded["song_band"].append(features.flatten(1).cpu().numpy())
    encoded = {task: np.concatenate(values) for task, values in encoded.items()}
    raw_band = np.concatenate([log_bandpower(eeg[start:start + 128]) for start in range(0, len(eeg), 128)])
    encoded["song_raw_band"] = raw_band
    encoded["song_spectral"] = np.concatenate((encoded["song_band"], raw_band), axis=1)
    encoded["song_combined"] = np.concatenate((encoded["song_spectral"], encoded["song_tokens"]), axis=1)
    readouts = {}
    readout_probabilities = {}
    for name in ("song", "song_tokens", "song_band", "song_raw_band", "song_spectral", "song_combined"):
        metrics, validation_scores, test_scores = per_subject_classifier(
            encoded[name], rows, labels, train, validation, test, len(manifest["subjects"]),
            return_probabilities=True, n_classes=n_classes)
        readouts[name] = metrics
        readout_probabilities[name] = (validation_scores, test_scores)
    selected_name = max(readouts, key=lambda name: (readouts[name]["validation"]["trial_top1"],
                                                    readouts[name]["validation"]["window_top1"]))
    song_readout = readouts[selected_name]
    random_features = np.random.default_rng(0).standard_normal(encoded["song"].shape).astype(np.float32)
    random_readout = per_subject_classifier(random_features, rows, labels, train, validation, test,
                                            len(manifest["subjects"]), n_classes=n_classes)
    prototype_metrics = aggregate_trials(encoded["song"][test] @ checkpoint["song_prototypes"].numpy().T,
                                         rows[test], labels[test])
    attributes = np.load(args.cache / "attributes.npz")
    names = attributes["names"].tolist()
    attribute_labels = attributes["labels"][rows[:, 1]]
    validation_probabilities, test_probabilities = attribute_readout(
        encoded["caption"], rows, attribute_labels, train, validation, test, len(manifest["subjects"]))
    _, random_attribute_probabilities = attribute_readout(
        random_features, rows, attribute_labels, train, validation, test, len(manifest["subjects"]))
    true_test = attribute_labels[test]
    predicted = test_probabilities >= 0.5
    keys, inverse = np.unique(np.column_stack((rows[test, 0], labels[test])), axis=0, return_inverse=True)
    trial_probabilities = np.zeros((len(keys), len(names)))
    np.add.at(trial_probabilities, inverse, test_probabilities)
    trial_probabilities /= np.bincount(inverse)[:, None]
    trial_prediction = trial_probabilities >= 0.5
    trial_true = np.stack([true_test[np.flatnonzero(inverse == index)[0]] for index in range(len(keys))])
    correct_count = (trial_prediction == trial_true).sum(axis=1)
    constant = np.array([attribute_labels[train, index].mean() >= 0.5 for index in range(len(names))])
    descriptions = [{"subject": manifest["subjects"][int(key[0])], "song": int(song_ids[key[1]]),
                     "description": describe(prediction, names),
                     "correct_attributes": int(count), "attributes": len(names)}
                    for key, prediction, count in zip(keys, trial_prediction, correct_count, strict=True)]
    report = {
        "protocol": args.split,
        "dataset": manifest["dataset"],
        "checkpoint": str(args.checkpoint),
        "song_target": checkpoint.get("song_target"),
        "recognition": {"selected_readout": selected_name, "subject_logistic": song_readout,
                        "all_subject_readouts": readouts, "random_feature_control": random_readout["test"],
                        "audio_prototype": prototype_metrics,
                        "chance": 1 / n_classes, "constant_top1": float(np.bincount(labels[test]).max() / len(test))},
        "attributes": {"reference": "Signal-level onset density, spectral centroid, bass power, dynamics and dataset BPM",
                       "names": names, "validation_accuracy": float(((validation_probabilities >= 0.5) == attribute_labels[validation]).mean()),
                       "overall_accuracy": float((predicted == true_test).mean()),
                       "per_attribute_accuracy": {name: float((predicted[:, index] == true_test[:, index]).mean())
                                                  for index, name in enumerate(names)},
                       "constant_baseline_accuracy": float((np.broadcast_to(constant, true_test.shape) == true_test).mean()),
                       "random_baseline_accuracy": 0.5,
                       "random_feature_control_accuracy": float(((random_attribute_probabilities >= 0.5) == true_test).mean()),
                       "mean_correct_attributes_per_trial": float(correct_count.mean()),
                       "fraction_trials_at_least_half": float((correct_count >= math.ceil(len(names) / 2)).mean()),
                       "constant_correct_attributes_per_trial": float((trial_true == constant).sum(axis=1).mean()),
                       "descriptions": descriptions},
    }
    np.savez(args.out.with_suffix(".npz"), rows=rows[test], labels=labels[test],
             song_model_names=np.asarray(list(readouts)),
             song_validation_probabilities=np.stack([readout_probabilities[name][0] for name in readouts]),
             song_test_probabilities=np.stack([readout_probabilities[name][1] for name in readouts]),
             attribute_probabilities=test_probabilities, attribute_labels=true_test, attribute_names=np.asarray(names))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"protocol": args.split, "song_target": checkpoint.get("song_target"),
                      "selected_readout": selected_name,
                      "readouts": {name: {split: value[split] for split in ("validation", "test")}
                                   for name, value in readouts.items()},
                      "audio_prototype": prototype_metrics}, indent=2), flush=True)
    print(json.dumps({key: value for key, value in report["attributes"].items() if key != "descriptions"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
