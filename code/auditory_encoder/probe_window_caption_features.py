"""Localize window-caption failures with validation-only continuous acoustic readouts."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from train_window_caption_bart import MusicCaptionEncoder, make_splits, pairs_for, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "encoder-checkpoint", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    songs = np.array([clip["song"] for clip in manifest["clips"]])
    rows = np.load(args.cache / "targets.npz")["rows"]
    values = np.load(args.cache / "attributes.npz")["clip_values"]
    split = make_splits(manifest, rows, songs, "block")
    train, val = split["train"], split["val"]
    clips = np.unique(rows[train, 1])
    low, mid, high = np.quantile(values[clips], [0.4, 0.5, 0.6], axis=0)
    truth = (values >= mid).astype(int)
    confident = (values > high).astype(int) - (values < low).astype(int)
    pairs = pairs_for(val, rows, songs, confident)
    targets = ((values - mid) / values[clips].std(0))[rows[:, 1]]
    checkpoint = torch.load(args.encoder_checkpoint, weights_only=True, map_location="cpu")
    model = MusicCaptionEncoder(checkpoint["state_dict"]["spatial_filters"], **checkpoint["model"])
    model.load_state_dict(checkpoint["state_dict"])
    model.cuda().eval()
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    active = np.concatenate((train, val))
    inputs = {}
    with torch.no_grad():
        for batch in np.array_split(active, (len(active) + 63) // 64):
            band = model.band_features(torch.from_numpy(eeg[batch]).cuda())
            caption = model.caption_tokens(band, routed=True)
            for key, feature in (("csp_bandpower", band), ("caption_expert", caption)):
                flat = feature.flatten(1).cpu().numpy()
                if key not in inputs:
                    inputs[key] = np.zeros((len(rows), flat.shape[1]), dtype=np.float32)
                inputs[key][batch] = flat
    results = {}
    for name, x in inputs.items():
        # Remove each listener-song training mean from both X and y to probe local changes.
        y = targets.copy()
        for listener, song in itertools.product(np.unique(rows[:, 0]), np.unique(songs)):
            group = (rows[:, 0] == listener) & (songs[rows[:, 1]] == song)
            calibration = train[group[train]]
            x[group] -= x[calibration].mean(0)
            y[group] -= y[calibration].mean(0)
        scaler = StandardScaler().fit(x[train])
        scaled = scaler.transform(x[train])
        for alpha in (100., 1000.):
            ridge = Ridge(alpha=alpha).fit(scaled, y[train])
            preds = np.zeros_like(targets)
            preds[val] = ridge.predict(scaler.transform(x[val]))
            score = metrics(preds, val, pairs, rows, truth)
            results[f"{name}_{alpha:g}"] = {k: score[k] for k in (
                "pair_accuracy", "pair_accuracy_by_song", "song_bootstrap_interval", "stimulus_pairs")}
    args.out.write_text(json.dumps({"split": "validation only", "continuous_readouts": results}, indent=2))
    print({key: value["pair_accuracy"] for key, value in results.items()})


if __name__ == "__main__":
    main()
