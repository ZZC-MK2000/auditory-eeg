"""Tune only the caption expert of a frozen EEG MoE and audit the song and BART paths."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spatial_spectral import BANDS
from train_window_caption_bart import (
    BartTokenizer, MusicCaptionEncoder, decode, load_bart, make_splits, metrics, pairs_for, projector_for,
)


class PrivateCaptionModel(nn.Module):
    def __init__(self, checkpoint, arm):
        super().__init__()
        self.arm = arm
        self.encoder = MusicCaptionEncoder(checkpoint["state_dict"]["spatial_filters"], **checkpoint["model"])
        self.encoder.load_state_dict(checkpoint["state_dict"])
        self.encoder.requires_grad_(False).eval()
        self.readout = nn.Sequential(nn.LayerNorm(128), nn.Flatten(), nn.Linear(5 * 128, 4))
        if arm != "frozen":
            self.encoder.moe.experts["caption"].requires_grad_(True)
        if arm in ("temporal", "fine"):
            self.temporal = nn.Sequential(nn.Conv1d(256, 32, 3, padding=1), nn.GELU(), nn.Conv1d(32, 128, 1))
            nn.init.zeros_(self.temporal[-1].weight)
            nn.init.zeros_(self.temporal[-1].bias)
        if arm == "fine":
            self.fine = nn.Sequential(nn.LayerNorm(32 * len(BANDS)), nn.Linear(32 * len(BANDS), 32),
                                      nn.GELU(), nn.Flatten(2), nn.Linear(4 * 32, 128))
            nn.init.zeros_(self.fine[-1].weight)
            nn.init.zeros_(self.fine[-1].bias)

    def routed(self, tokens, fine=None):
        moe = self.encoder.moe
        weights = moe.gates["caption"](tokens.mean(1)).softmax(-1)
        private = moe.experts["caption"](tokens)
        if self.arm in ("temporal", "fine"):
            delta = torch.diff(tokens, dim=1, prepend=tokens[:, :1])
            private = private + self.temporal(torch.cat((tokens, delta), dim=-1).transpose(1, 2)).transpose(1, 2)
        if self.arm == "fine":
            private = private + self.fine(fine)
        return weights[:, :1, None] * moe.experts["shared"](tokens) + weights[:, 1:, None] * private

    def forward(self, eeg, task="caption"):
        if task == "song":
            return self.encoder.encode_eeg(eeg, task="song")
        if task != "caption":
            raise ValueError("Expected caption or song")
        tokens = self.encoder.encode_tokens(self.encoder.band_features(eeg))
        fine = subsecond_features(self.encoder, eeg) if self.arm == "fine" else None
        routed = self.routed(tokens, fine)
        return routed, self.readout(routed)


def subsecond_features(model, eeg):
    spatial = model.spatial_filters @ eeg
    spectrum = torch.fft.rfft(spatial)
    frequencies = torch.fft.rfftfreq(eeg.shape[-1], d=1 / 200, device=eeg.device)
    powers = []
    for low, high in BANDS:
        filtered = torch.fft.irfft(spectrum * ((frequencies >= low) & (frequencies < high)), n=eeg.shape[-1])
        powers.append(filtered.reshape(len(eeg), 32, 5, 4, 50).square().mean(-1).clamp_min(1e-10).log())
    return torch.stack(powers, dim=-1).permute(0, 2, 3, 1, 4).flatten(3)


def pair_panel(indices, rows, songs, confident):
    pairs = pairs_for(indices, rows, songs, confident)
    i, j, s, directions = zip(*pairs)
    return np.array(i), np.array(j), np.array(s), np.stack(directions)


def pair_score(pred, panel):
    i, j, songs, directions = panel
    delta = ((pred[i] - pred[j]) * directions).sum(1)
    credit = (delta > 0) + 0.5 * (delta == 0)
    by_song = {str(s): float(credit[songs == s].mean()) for s in np.unique(songs)}
    return {"accuracy": float(np.mean(list(by_song.values()))), "by_song": by_song, "listener_pairs": len(i)}


def features_at(model, x, fine, indices):
    return model.routed(x[indices], fine[indices] if model.arm == "fine" else None)


def run_arm(checkpoint, arm, seed, x, fine, train, val, target, panels, epochs, out):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PrivateCaptionModel(checkpoint, arm).cuda().eval()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.00035, weight_decay=0.02)
    history = []
    best = -1
    i, j, _, directions = panels["train"]
    for epoch in range(epochs):
        # Keep the shared stack and both gates in eval mode throughout.
        model.encoder.moe.experts["caption"].train(arm != "frozen")
        for batch in np.array_split(rng.permutation(train), 56):
            sampled = rng.integers(len(i), size=len(batch))
            ids = np.concatenate((batch, i[sampled], j[sampled]))
            predicted, left, right = model.readout(features_at(model, x, fine, ids)).chunk(3)
            sign = torch.as_tensor(directions[sampled], dtype=x.dtype, device=x.device)
            difference = F.softplus(-sign * (left - right))
            ranking = (difference * sign.abs()).sum() / sign.abs().sum()
            loss = F.smooth_l1_loss(predicted, target[batch]) + ranking
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = np.zeros((len(x), 4))
            pred[val] = model.readout(features_at(model, x, fine, val)).cpu().numpy()
        scores = {name: pair_score(pred, panel) for name, panel in panels.items() if name != "train"}
        history.append(scores)
        if scores["validation"]["accuracy"] > best:
            best = scores["validation"]["accuracy"]
            state = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
            torch.save({"arm": arm, "seed": seed, "epoch": epoch + 1, "state": state}, out / f"{arm}_{seed}.pt")
    index = int(np.argmax([e["validation"]["accuracy"] for e in history]))
    print(arm, seed, index + 1, {k: round(v["accuracy"], 4) for k, v in history[index].items()}, flush=True)
    return {"epoch": index + 1, "scores": history[index], "history": history}


def restore(checkpoint, path):
    delta = torch.load(path, weights_only=True, map_location="cpu")
    model = PrivateCaptionModel(checkpoint, delta["arm"])
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(delta["state"]) != expected:
        raise ValueError("Incomplete private expert checkpoint")
    model.load_state_dict({**model.state_dict(), **delta["state"]})
    return model.cuda().eval()


@torch.no_grad()
def song_output(model, eeg, test, prototypes):
    embs, logits = [], []
    for batch in np.array_split(test, (len(test) + 63) // 64):
        emb = model(torch.from_numpy(eeg[batch]).cuda(), task="song")[2]
        embs.append(emb.cpu())
        logits.append((emb @ prototypes.T).cpu())
    return torch.cat(embs), torch.cat(logits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "encoder-checkpoint", "bart-run", "data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    songs = np.array([clip["song"] for clip in manifest["clips"]])
    starts = np.array([clip["start_s"] for clip in manifest["clips"]])
    rows = np.load(args.cache / "targets.npz")["rows"]
    values = np.load(args.cache / "attributes.npz")["clip_values"]
    split = make_splits(manifest, rows, songs, "block")
    train, val, test = (split[k] for k in ("train", "val", "test_block"))
    clips = np.unique(rows[train, 1])
    lo, mid, hi = np.quantile(values[clips], [.4, .5, .6], axis=0)
    truth = (values >= mid).astype(int)
    confident = (values > hi).astype(int) - (values < lo).astype(int)
    normalized = (values - mid) / values[clips].std(0)
    target = torch.as_tensor(normalized[rows[:, 1]], dtype=torch.float32, device="cuda")
    times = starts[rows[val, 1]]
    assert len(np.unique(times)) == 6 and manifest["eeg_rate"] == 200
    middle = np.median(times)
    sets = {"train": train, "validation": val, "early": val[times < middle], "late": val[times > middle]}
    panels = {k: pair_panel(v, rows, songs, confident) for k, v in sets.items()}
    base = torch.load(args.encoder_checkpoint, weights_only=True, map_location="cpu")
    bart_config = json.loads((args.bart_run / "summary.json").read_text())
    sha = hashlib.sha256(args.encoder_checkpoint.read_bytes()).hexdigest()
    assert sha == bart_config["encoder_sha256"]
    initial = PrivateCaptionModel(base, "frozen").cuda().eval()
    prototypes = base["song_prototypes"].cuda()
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    features, side = [], []
    with torch.no_grad():
        for start in range(0, len(rows), 64):
            wave = torch.from_numpy(eeg[start:start + 64].copy()).cuda()
            features.append(initial.encoder.encode_tokens(initial.encoder.band_features(wave)))
            side.append(subsecond_features(initial.encoder, wave))
    x, fine = torch.cat(features), torch.cat(side)
    baseline_emb, baseline_logits = song_output(initial, eeg, test, prototypes)
    seeds = [17, 29, 43]
    result = {"encoder_sha256": sha, "seeds": seeds, "epochs": args.epochs, "validation": {}}
    def fit(arm):
        result["validation"][arm] = [run_arm(base, arm, s, x, fine, train, val, target, panels,
                                              args.epochs, args.out) for s in seeds]
    def mean_score(arm, block):
        return float(np.mean([r["scores"][block]["accuracy"] for r in result["validation"][arm]]))
    for arm in ("frozen", "private", "temporal"):
        fit(arm)
    if not any(all(mean_score(arm, key) > mean_score("frozen", key) for key in ("validation", "early", "late"))
               for arm in ("private", "temporal")):
        fit("fine")
    selected = max((a for a in result["validation"] if a != "frozen"), key=lambda a: mean_score(a, "validation"))
    result["selected_challenger"] = selected
    (args.out / "selection.json").write_text(json.dumps(result, indent=2))
    test_panel = pair_panel(test, rows, songs, confident)
    test_pairs = pairs_for(test, rows, songs, confident)
    result["continuous_test"], result["recognition"], result["bart"] = {}, {}, {}
    result["song_top1"] = float((base["song_ids"][baseline_logits.argmax(1)].numpy() == songs[rows[test, 1]]).mean())
    bart_weights = torch.load(args.bart_run / "best.pt", weights_only=True, map_location="cpu")
    tokenizer = BartTokenizer.from_pretrained(args.data_root / "models/bart-base-tokenizer", local_files_only=True)
    bart = load_bart(args.data_root / "models/bart-base-tokenizer",
                     args.data_root / "models/lp-music-caps/model.safetensors").cuda().eval()
    bart.model.decoder.layers[-1].load_state_dict(bart_weights["layer"])
    projector = projector_for(bart_weights["arm"]).eval()
    projector.load_state_dict(bart_weights["projector"])
    for arm in ("frozen", selected):
        result["continuous_test"][arm] = []
        result["recognition"][arm] = []
        for seed in seeds:
            model = restore(base, args.out / f"{arm}_{seed}.pt")
            with torch.no_grad():
                pred = np.zeros((len(rows), 4))
                pred[test] = model.readout(features_at(model, x, fine, test)).cpu().numpy()
                result["continuous_test"][arm].append(pair_score(pred, test_panel))
            emb, logits = song_output(model, eeg, test, prototypes)
            audit = {"embedding_max_delta": (emb-baseline_emb).abs().max().item(),
                     "score_max_delta": (logits-baseline_logits).abs().max().item(),
                     "changed_predictions": (logits.argmax(1)!=baseline_logits.argmax(1)).sum().item()}
            result["recognition"][arm].append(audit)
            if max(audit.values()) > 1e-6:
                raise AssertionError(audit)
            if seed == seeds[0]:
                raw = torch.from_numpy(eeg[test[:8]]).cuda()
                with torch.no_grad():
                    torch.testing.assert_close(model(raw)[0], features_at(model, x, fine, test[:8]), atol=2e-5, rtol=1e-5)
                    routed = torch.cat([features_at(model, x, fine, batch) for batch in np.array_split(np.arange(len(x)), 40)])
                    if bart_weights["arm"].endswith("centered"):
                        for subject in np.unique(rows[:, 0]):
                            for song in np.unique(songs):
                                group = (rows[:, 0] == subject) & (songs[rows[:, 1]] == song)
                                routed[group] -= routed[train[group[train]]].mean(0)
                    pred, texts = decode(bart, projector, routed, test, tokenizer, bart_config["selected"]["guidance"],
                                         routed[train].mean(0, keepdim=True))
                result["bart"][arm] = metrics(pred, test, test_pairs, rows, truth)
                with (args.out / f"{arm}_sentences.jsonl").open("w", encoding="utf-8") as f:
                    for index, text in zip(test, texts, strict=True):
                        subject, clip = rows[index]
                        f.write(json.dumps({"subject": manifest["subjects"][subject], "song": int(songs[clip]),
                                            "start_s": int(starts[clip]), "text": text}) + "\n")
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print("Completed", selected, flush=True)


if __name__ == "__main__":
    main()
