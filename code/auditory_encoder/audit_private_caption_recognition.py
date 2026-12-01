"""Replay protected song outputs and the previously selected NMED-T spectral classifier."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_nmedt_trial_baselines import log_bandpower, per_subject_classifier
from fit_private_caption_expert import PrivateCaptionModel, make_splits, restore, song_output


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "encoder-checkpoint", "run", "archived-scores"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text())
    rows = np.load(args.cache / "targets.npz")["rows"]
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    songs = np.array([c["song"] for c in manifest["clips"]])
    labels = np.searchsorted(np.unique(songs), songs[rows[:, 1]])
    split = make_splits(manifest, rows, songs, "block")
    train, val, test = (split[k] for k in ("train", "val", "test_block"))
    base = torch.load(args.encoder_checkpoint, weights_only=True, map_location="cpu")
    model = PrivateCaptionModel(base, "frozen").cuda().eval()
    prototypes = base["song_prototypes"].cuda()
    original = model
    original_emb, original_scores = song_output(original, eeg, test, prototypes)
    audit = {}
    for arm in summary["validation"]:
        checks = []
        for seed in summary["seeds"]:
            model = restore(base, args.run / f"{arm}_{seed}.pt")
            embeddings, scores = song_output(model, eeg, test, prototypes)
            checks.append({"max_embedding_change": float((embeddings-original_emb).abs().max()),
                           "max_score_change": float((scores-original_scores).abs().max()),
                           "changed_song_count": int((scores.argmax(1)!=original_scores.argmax(1)).sum())})
            torch.testing.assert_close(model.encoder.spatial_filters.cpu(), base["state_dict"]["spatial_filters"],
                                       atol=0, rtol=0)
        audit[arm] = checks
    # Every candidate has identical spatial filters. Refit the shared spectral readout once.
    csp = []
    for start in range(0, len(rows), 64):
        wave = torch.from_numpy(eeg[start:start+64].copy()).cuda()
        after = model.encoder.band_features(wave)
        torch.testing.assert_close(original.encoder.band_features(wave), after, atol=0, rtol=0)
        csp.append(after.flatten(1).cpu().numpy())
    raw = np.concatenate([log_bandpower(eeg[i:i+128]) for i in range(0, len(rows), 128)])
    features = np.concatenate((np.concatenate(csp), raw), axis=1)
    metrics, _, scores = per_subject_classifier(features, rows, labels, train, val, test,
        len(manifest["subjects"]), return_probabilities=True, n_classes=len(np.unique(songs)))
    archived = np.load(args.archived_scores)
    np.testing.assert_array_equal(archived["rows"], rows[test])
    index = archived["song_model_names"].tolist().index("song_spectral")
    old = archived["song_test_probabilities"][index]
    changes = int((scores.argmax(1) != old.argmax(1)).sum())
    result = {"direct": audit, "spectral": metrics["test"], "spectral_input_max_change": 0.,
              "spectral_windows_verified": len(rows), "archive_refit_changed_predictions": changes,
              "archive_refit_max_probability_delta": float(np.max(np.abs(old-scores)))}
    (args.run / "recognition_audit.json").write_text(json.dumps(result, indent=2))
    if any(max(check.values()) > 1e-6 for checks in audit.values() for check in checks):
        raise AssertionError(result)
    print(result["spectral"], "changed:", changes)


if __name__ == "__main__":
    main()
