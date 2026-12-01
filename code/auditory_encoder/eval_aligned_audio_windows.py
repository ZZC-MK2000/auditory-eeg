"""Match held-out MUSIN-G EEG to the actual stimulus audio of the supplied playback."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from train_music_caption_alignment import MusicCaptionEncoder, ResidualExpert, make_splits


def bandpower(eeg, sample_rate):
    frequencies = np.fft.rfftfreq(eeg.shape[-1], 1 / sample_rate)
    spectrum = np.abs(np.fft.rfft(eeg, axis=-1)) ** 2 / eeg.shape[-1]
    powers = [np.log10(spectrum[..., (frequencies >= lo) & (frequencies < lo+2)].mean(-1) + 1e-20)
              for lo in range(1, 45, 2)]
    return np.stack(powers, axis=-1).reshape(len(eeg), -1).astype(np.float32)


class WindowHead(nn.Module):
    def __init__(self, width, output, shared=None):
        super().__init__()
        self.shared = shared
        if shared is None:
            self.head = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, output))
        else:
            self.expert = ResidualExpert()
            self.gate = nn.Linear(128, 2)
            self.head = nn.Sequential(nn.LayerNorm(128), nn.Flatten(1), nn.Linear(width, output))

    def forward(self, x):
        if self.shared is not None:
            weights = self.gate(x.mean(1)).softmax(-1)
            x = weights[:, 0, None, None] * self.shared(x) + weights[:, 1, None, None] * self.expert(x)
        return self.head(x)


def score_report(scores, local_song, slot, counts):
    order = np.argsort(-scores, axis=1)
    ranks = np.argmax(order == slot[:, None], axis=1) + 1
    predicted = order[:, 0]
    top = ranks == 1
    random = np.full(len(slot), 0.)
    near_random = random.copy()
    for s, k in enumerate(counts):
        mask = local_song == s
        random[mask] = 1 / k
        near_random[mask] = (1 + (slot[mask] > 0).astype(int) + (slot[mask] < k-1).astype(int)) / k
    by_song = [float(top[local_song == s].mean()) for s in range(len(counts))]
    rng = np.random.default_rng(147)
    sample = rng.integers(len(counts), size=(5000, len(counts)))
    return {
        "top1": float(top.mean()), "uniform_top1": float(random.mean()),
        "top3": float((ranks <= 3).mean()), "uniform_top3": float((3*random).mean()),
        "within_one_window": float((np.abs(predicted-slot) <= 1).mean()),
        "uniform_within_one_window": float(near_random.mean()),
        "mean_rank": float(ranks.mean()), "by_song": by_song,
        "macro_excess_ci": np.quantile((np.asarray(by_song) - 1/np.asarray(counts))[sample].mean(1), [.025,.975]).tolist(),
    }


def train_head(x, songs, slots, gallery, valid, split, counts, seed, epochs, position, shared=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, val = split["train"], split["val"]
    head = WindowHead(int(np.prod(x.shape[1:])), len(gallery[0]) if position else gallery.shape[-1],
                      shared).cuda()
    if shared is not None:
        shared.requires_grad_(False)
    optim = torch.optim.AdamW((p for p in head.parameters() if p.requires_grad), lr=0.001, weight_decay=0.03)

    def scores(indices):
        values = head(x[indices])
        if not position:
            values = torch.einsum("bd,bkd->bk", F.normalize(values), gallery[songs[indices]]) / 0.09
        return values.masked_fill(~valid[songs[indices]], -torch.inf)

    best, best_summary = (-1, 0), None
    for epoch in range(1, epochs + 1):
        head.train()
        if shared is not None:
            shared.eval()
        for batch in np.array_split(rng.permutation(train), (len(train)+95)//96):
            loss = F.cross_entropy(scores(batch), slots[batch])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        head.eval()
        with torch.no_grad():
            validation = score_report(scores(val).cpu().numpy(), songs[val].cpu().numpy(),
                                      slots[val].cpu().numpy(), counts)
        key = (validation["top1"], -validation["mean_rank"])
        if key > best:
            best, best_summary = key, validation
            best_epoch = epoch
            state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    with torch.no_grad():
        test_scores = scores(split["test_trial"]).cpu().numpy()
    return {"selected_epoch": best_epoch, "validation": best_summary}, test_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--encoder-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = args.cache / "manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    song = np.array([c["song"] for c in metadata["clips"]])
    starts = np.array([c["start_s"] for c in metadata["clips"]])
    rows = np.load(args.cache / "targets.npz")["rows"]
    split = make_splits(metadata, rows, song, "trial")
    row_song = np.searchsorted(np.unique(song), song[rows[:, 1]])
    groups = [set(zip(rows[v, 0], row_song[v])) for v in split.values()]
    assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
    counts = np.unique(song, return_counts=True)[1]
    window = metadata["window_seconds"]
    assert metadata["hop_seconds"] == window and np.all(starts % window == 0)
    slot = starts[rows[:, 1]] // window
    valid = np.arange(counts.max()) < counts[:, None]
    audio = np.load(args.cache / "audio.npy")
    catalog = np.zeros((len(counts), counts.max(), audio.shape[-1]), dtype=np.float32)
    train_ids = np.unique(rows[split["train"], 1])
    for s in np.unique(song):
        these = np.flatnonzero(song == s)
        center_ids = train_ids[song[train_ids] == s]
        np.testing.assert_array_equal(np.sort(starts[these]), np.arange(len(these))*window)
        catalog[s-1, starts[these]//window] = audio[these] - audio[center_ids].mean(0)
    gallery = F.normalize(torch.from_numpy(catalog).cuda(), dim=-1)
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    power = np.concatenate([bandpower(eeg[i:i+64], metadata["eeg_rate"]) for i in range(0, len(eeg), 64)])
    scaler = StandardScaler().fit(power[split["train"]])
    features = {"bandpower": (torch.from_numpy(scaler.transform(power)).cuda(), None)}
    if args.encoder_checkpoint:
        base = torch.load(args.encoder_checkpoint, weights_only=True, map_location="cpu")
        base_info = json.loads((args.encoder_checkpoint.parent / "summary.json").read_text(encoding="utf-8"))
        assert base_info["configuration"]["split"] == "trial"
        assert base_info["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
        encoder = MusicCaptionEncoder(base["state_dict"]["spatial_filters"], **base["model"])
        encoder.load_state_dict(base["state_dict"])
        encoder.eval().requires_grad_(False).cuda()
        with torch.no_grad():
            tokens = torch.cat([encoder.encode_tokens(encoder.band_features(torch.from_numpy(eeg[i:i+64].copy()).cuda()))
                                for i in range(0, len(eeg), 64)])
        features["moe"] = (tokens, encoder.moe.experts["shared"])
    song_t, slot_t, valid_t = [torch.from_numpy(a).cuda() for a in (row_song, slot, valid)]
    test = split["test_trial"]
    reports, score_files = {}, {}
    for name, (x, shared) in features.items():
        for position in (False, True):
            tag = f"{name}_{'position' if position else 'clap'}"
            scores = []
            reports[tag] = []
            for seed in (17, 29, 43):
                info, predicted = train_head(x, song_t, slot_t, gallery, valid_t, split, counts, seed, args.epochs,
                                             position, shared=shared)
                scores.append(predicted)
                reports[tag].append({"seed": seed, **info,
                                     "test": score_report(predicted, row_song[test], slot[test], counts)})
                score_files[f"{tag}_{seed}"] = predicted
                print(tag, seed, info["selected_epoch"], reports[tag][-1]["test"]["top1"], flush=True)
            reports[tag + "_ensemble"] = score_report(np.mean(scores, 0), row_song[test], slot[test], counts)
    summary = {"window_seconds": window, "catalog_windows_by_song": counts.tolist(),
               "playbacks": dict(zip(split, map(len, groups))), "queries": {k:len(v) for k,v in split.items()},
               "reports": reports, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(args.out / "scores.npz", song=row_song[test], slot=slot[test], **score_files)


if __name__ == "__main__":
    main()
