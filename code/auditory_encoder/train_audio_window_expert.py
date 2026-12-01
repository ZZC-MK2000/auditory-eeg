"""Conditional within-song EEG retrieval against a gallery of five-second CLAP audio windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from train_music_caption_alignment import MusicCaptionEncoder, ResidualExpert, make_splits


class AudioWindowExpert(nn.Module):
    """An independent task gate and expert on the frozen encoder's ordered time tokens."""

    def __init__(self, base, gallery, expert=True):
        super().__init__()
        self.encoder = MusicCaptionEncoder(base["state_dict"]["spatial_filters"], **base["model"])
        self.encoder.load_state_dict(base["state_dict"])
        self.encoder.requires_grad_(False).eval()
        self.register_buffer("gallery", gallery)
        self.use_expert = expert
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Flatten(1), nn.Linear(5 * 128, 512))
        if expert:
            self.private = ResidualExpert(dropout=0.1)
            self.gate = nn.Linear(128, 2)

    def project(self, tokens):
        if self.use_expert:
            weights = self.gate(tokens.mean(1)).softmax(-1)
            tokens = (weights[:, 0, None, None] * self.encoder.moe.experts["shared"](tokens)
                      + weights[:, 1, None, None] * self.private(tokens))
        return F.normalize(self.head(tokens), dim=-1)

    def forward(self, eeg, task="window", song_index=None):
        if task in ("song", "caption"):
            return self.encoder.encode_eeg(eeg, task=task)
        if task != "window":
            raise ValueError("Expected window, song or caption")
        query = self.project(self.encoder.encode_tokens(self.encoder.band_features(eeg)))
        if song_index is None:
            return query
        song_index = torch.as_tensor(song_index, dtype=torch.long, device=query.device)
        if song_index.ndim == 0:
            song_index = song_index.expand(len(query))
        if song_index.shape != (len(query),) or song_index.min() < 0 or song_index.max() >= len(self.gallery):
            raise ValueError("Provide one gallery song index per EEG window")
        return torch.einsum("bd,bkd->bk", query, self.gallery[song_index])


def rank_report(scores, answers, songs, clips):
    correct = scores[np.arange(len(scores)), answers, None]
    greater = (scores > correct).sum(1)
    equal = (scores == correct).sum(1)
    def hits(k):
        return np.clip((k - greater) / equal, 0, 1)
    hit = hits(1)
    song_scores = {str(int(s)): float(hit[songs == s].mean()) for s in np.unique(songs)}
    bootstrap = np.random.default_rng(71).choice(list(song_scores.values()), (4000, len(song_scores))).mean(1)
    return {"candidates": scores.shape[1], "windows": len(scores), "unique_stimuli": len(np.unique(clips)),
            "top1": float(hit.mean()), "top5": float(hits(5).mean()),
            "mean_rank": float((1 + greater + (equal - 1) / 2).mean()), "by_song": song_scores,
            "song_bootstrap_95": np.quantile(bootstrap, [.025, .975]).tolist()}, hit


def matrix_scores(query, gallery, song):
    return torch.einsum("bd,bkd->bk", query, gallery[song])


def fit(base, gallery, features, row_song, row_slot, rows, train, val, mask, arm, seed, epochs, out):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AudioWindowExpert(base, gallery, arm == "expert").cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0004, weight_decay=0.03)
    best, history = (-1., -1.), []
    for epoch in range(1, epochs + 1):
        model.train()
        model.encoder.eval()
        for batch in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 128))):
            s = row_song[batch]
            logits = matrix_scores(model.project(features[batch]), gallery, s)
            logits = logits.masked_fill(~mask[s], -torch.inf)
            loss = F.cross_entropy(logits / 0.08, row_slot[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = matrix_scores(model.project(features[val]), gallery, row_song[val]).cpu().numpy()
        score, _ = rank_report(scores, row_slot[val].cpu().numpy(), row_song[val].cpu().numpy(), rows[val, 1])
        history.append([score["top1"], score["mean_rank"]])
        key = (score["top1"], -score["mean_rank"])
        if key > best:
            best = key
            state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            torch.save({"state": state, "arm": arm, "epoch": epoch, "seed": seed}, out / f"{arm}_{seed}.pt")
    return history


def load_expert(base, run, arm="expert", seed=17, device="cuda"):
    catalog = torch.load(run / "gallery.pt", weights_only=True, map_location="cpu")
    model = AudioWindowExpert(base, catalog["vectors"], arm == "expert")
    ckpt = torch.load(run / f"{arm}_{seed}.pt", weights_only=True, map_location="cpu")
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if ckpt["arm"] != arm or set(ckpt["state"]) != expected:
        raise ValueError("Unexpected window expert checkpoint")
    model.load_state_dict({**model.state_dict(), **ckpt["state"]})
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "encoder-checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("trial", "block"), required=True)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    manifest_path = args.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_run = json.loads((args.encoder_checkpoint.parent / "summary.json").read_text())
    if (base_run["configuration"]["split"] != args.split or
            base_run["manifest_sha256"] != hashlib.sha256(manifest_path.read_bytes()).hexdigest()):
        raise ValueError("Base must be fitted to the same split and cache")
    assert manifest["window_seconds"] == manifest["hop_seconds"] == 5
    songs = np.array([c["song"] for c in manifest["clips"]])
    starts = np.array([c["start_s"] for c in manifest["clips"]])
    song_ids, time_ids = np.unique(songs), np.unique(starts)
    clip_by_position = np.full((len(song_ids), len(time_ids)), -1)
    clip_by_position[np.searchsorted(song_ids, songs), np.searchsorted(time_ids, starts)] = np.arange(len(songs))
    assert np.all(clip_by_position >= 0) and clip_by_position.size == len(songs)
    rows = np.load(args.cache / "targets.npz")["rows"]
    splits = make_splits(manifest, rows, songs, args.split)
    train, val, test = (splits[k] for k in ("train", "val", "test_" + args.split))
    grouping = rows[:, 1] if args.split == "block" else rows[:, 0] * len(song_ids) + np.searchsorted(song_ids, songs[rows[:, 1]])
    assert not set(grouping[test]) & set(grouping[np.r_[train, val]]) and not set(grouping[val]) & set(grouping[train])
    rs = torch.as_tensor(np.searchsorted(song_ids, songs[rows[:, 1]]), device="cuda")
    rt = torch.as_tensor(np.searchsorted(time_ids, starts[rows[:, 1]]), device="cuda")
    mask = torch.zeros(clip_by_position.shape, dtype=torch.bool, device="cuda")
    mask[rs[train], rt[train]] = True
    raw = F.normalize(torch.from_numpy(np.load(args.cache / "audio.npy")[clip_by_position]).cuda(), dim=-1)
    center = (raw * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
    gallery = F.normalize(raw - center[:, None], dim=-1)
    torch.save({"vectors": gallery.cpu(), "song_ids": torch.from_numpy(song_ids),
                "start_seconds": torch.from_numpy(time_ids)}, args.out / "gallery.pt")
    base = torch.load(args.encoder_checkpoint, weights_only=True, map_location="cpu")
    assert np.array_equal(base["song_ids"].numpy(), song_ids)
    reference = AudioWindowExpert(base, gallery).cuda().eval()
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    x, original = [], {"song": [], "caption": []}
    with torch.no_grad():
        for i in range(0, len(eeg), 64):
            wave = torch.from_numpy(eeg[i:i+64].copy()).cuda()
            tok = reference.encoder.encode_tokens(reference.encoder.band_features(wave))
            x.append(tok)
            for task in original:
                original[task].append(reference.encoder.task_output(tok, task)[2])
    x = torch.cat(x)
    original = {k: torch.cat(v) for k, v in original.items()}
    report = {"split": args.split, "encoder_sha256": hashlib.sha256(args.encoder_checkpoint.read_bytes()).hexdigest(),
              "manifest_sha256": base_run["manifest_sha256"], "rows": {k: len(v) for k, v in splits.items()},
              "seeds": [17, 29, 43], "epochs": args.epochs, "validation_history": {}, "test": {}}
    for arm in ("linear", "expert"):
        history = [fit(base, gallery, x, rs, rt, rows, train, val, mask, arm, s, args.epochs, args.out)
                   for s in report["seeds"]]
        report["validation_history"][arm] = history
    (args.out / "selection.json").write_text(json.dumps(report, indent=2))
    answer, query_songs = rt[test].cpu().numpy(), songs[rows[test, 1]]
    pred_song = (original["song"][test] @ base["song_prototypes"].cuda().T).argmax(1).cpu().numpy()
    right_song = pred_song == rs[test].cpu().numpy()
    report["upstream_song_top1"] = float(right_song.mean())
    def evaluate(scores):
        m, hits = rank_report(scores, answer, query_songs, rows[test, 1])
        m["end_to_end_song_and_window"] = float(np.mean(hits * right_song))
        if args.split == "block":
            subset = np.unique(answer)
            m["held_windows_only"], _ = rank_report(scores[:, subset], np.searchsorted(subset, answer),
                                                    query_songs, rows[test, 1])
        return m
    report["test"]["old_song_head"] = evaluate(matrix_scores(original["song"][test], raw, rs[test]).cpu().numpy())
    if args.split == "trial":
        # A time-position readout trained with no audio. Shared playback timing can carry information.
        flat = x.flatten(1).cpu().numpy()
        scaler = StandardScaler().fit(flat[train])
        ridge = Ridge(alpha=1000.).fit(scaler.transform(flat[train]), np.eye(len(time_ids))[rt[train].cpu().numpy()])
        report["test"]["position_only"] = evaluate(ridge.predict(scaler.transform(flat[test])))
    predictions = {}
    for arm in ("linear", "expert"):
        report["test"][arm] = []
        for seed in report["seeds"]:
            model = load_expert(base, args.out, arm, seed)
            scores, max_delta = [], {"song": 0., "caption": 0.}
            with torch.no_grad():
                for batch in np.array_split(test, int(np.ceil(len(test)/64))):
                    wave = torch.from_numpy(eeg[batch]).cuda()
                    direct = model(wave, song_index=rs[batch])
                    cached = matrix_scores(model.project(x[batch]), gallery, rs[batch])
                    torch.testing.assert_close(direct, cached, atol=2e-6, rtol=1e-5)
                    scores.append(direct.cpu().numpy())
                    for task in original:
                        # The two paths see identical raw inputs and batch sizes.
                        old = reference.encoder.encode_eeg(wave, task=task)[2]
                        new = model(wave, task=task)[2]
                        max_delta[task] = max(max_delta[task], (new-old).abs().max().item())
            assert max(max_delta.values()) == 0
            scores = np.concatenate(scores)
            m = evaluate(scores)
            m["protected_embedding_max_change"] = max_delta
            report["test"][arm].append(m)
            predictions[f"{arm}_{seed}"] = scores
    np.savez_compressed(args.out / "scores.npz", rows=rows[test], correct_slot=answer,
                        predicted_song=song_ids[pred_song], song_ids=song_ids, start_seconds=time_ids, **predictions)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(args.split, "expert test top1", [s["top1"] for s in report["test"]["expert"]], flush=True)


if __name__ == "__main__":
    main()
