"""Train BART on four acoustic attributes of individual five-second reference windows."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch.nn import functional as F

from train_music_text_decoder import (
    BartTokenizer, EEGTextProjector, MusicCaptionEncoder, extract_tokens, load_bart, make_splits,
)


NAMES = ["onset_density", "brightness", "bass_fraction", "dynamics"]
PHRASES = [("sparse attacks", "dense attacks"), ("dark timbre", "bright timbre"),
           ("weak bass", "strong bass"), ("narrow dynamics", "wide dynamics")]


class AttributeProjector(EEGTextProjector):
    """Give the decoder four additional EEG-derived tokens supervised by window attributes."""

    def __init__(self):
        super().__init__()
        self.regressor = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(5 * 128),
                                             torch.nn.Linear(5 * 128, 4))
        self.attribute_ids = torch.nn.Parameter(torch.randn(4, 768) * 0.02)
        self.attribute_scales = torch.nn.Parameter(torch.randn(4, 768) * 0.02)

    def forward(self, tokens):
        logits = self.regressor(tokens).unsqueeze(-1)
        evidence = self.attribute_ids + self.attribute_scales * logits.tanh()
        return torch.cat((evidence, super().forward(tokens)), dim=1)


def projector_for(arm):
    return (AttributeProjector() if arm == "attribute_pair" else EEGTextProjector()).cuda()


def sentence(values):
    return ", ".join(options[int(value)] for options, value in zip(PHRASES, values)) + "."


def parse(text):
    text = text.lower()
    return [float(high in text) if (low in text) != (high in text) else 0.5
            for low, high in PHRASES]


def pairs_for(indices, rows, songs, confident):
    """Pair rows of the same listener and song, with at least one clear opposing attribute."""
    groups = {}
    for i in indices:
        listener, clip = rows[i]
        groups.setdefault((listener, songs[clip]), []).append(i)
    pairs = []
    for (_, song), group in groups.items():
        for i, j in itertools.combinations(group, 2):
            directions = confident[rows[i, 1]] - confident[rows[j, 1]]
            different = np.abs(directions) == 2
            if different.any():
                pairs.append((i, j, int(song), np.where(different, np.sign(directions), 0)))
    return pairs


def metrics(predictions, indices, pairs, rows, truth):
    predicted = predictions[indices]
    actual = truth[rows[indices, 1]]
    f1 = {}
    for k, name in enumerate(NAMES):
        scores = []
        for cls in (0, 1):
            guessed, target = predicted[:, k] == cls, actual[:, k] == cls
            scores.append(2 * (guessed & target).sum() / max(1, guessed.sum() + target.sum()))
        f1[name] = float(np.mean(scores))
    i, j, songs, directions = zip(*pairs)
    # A fixed sentence gives exactly the same score to both windows in a pair.
    delta = ((predictions[list(i)] - predictions[list(j)]) * np.stack(directions)).sum(1)
    credit = (delta > 0) + 0.5 * (delta == 0)
    songs = np.asarray(songs)
    per_song = {str(song): float(credit[songs == song].mean()) for song in np.unique(songs)}
    song_scores = np.array(list(per_song.values()))
    rng = np.random.default_rng(2026)
    ci = np.quantile(rng.choice(song_scores, (4000, len(song_scores))).mean(1), [0.025, 0.975])
    stimuli = {tuple(sorted((int(rows[a, 1]), int(rows[b, 1])))) for a, b in zip(i, j)}
    return {"pair_accuracy": float(song_scores.mean()), "pair_accuracy_by_song": per_song,
            "song_bootstrap_interval": ci.tolist(), "stimulus_pairs": len(stimuli),
            "listener_pairs": len(pairs), "tie_rate": float((delta == 0).mean()),
            "macro_f1": float(np.mean(list(f1.values()))), "attribute_f1": f1,
            "explicit_attribute_fraction": float((predicted != 0.5).mean())}


class EEGGuidance:
    """Subtract a fixed training-mean EEG language prior for the same generated prefix."""

    def __init__(self, bart, mean_memory, strength):
        self.bart = bart
        self.encoder_output = bart.get_encoder()(inputs_embeds=mean_memory, return_dict=True)
        self.strength = strength

    def __call__(self, input_ids, scores):
        prior = self.bart(encoder_outputs=self.encoder_output, decoder_input_ids=input_ids,
                          use_cache=False).logits[:, -1].float()
        return scores + self.strength * (scores.log_softmax(-1) - prior.log_softmax(-1))


@torch.no_grad()
def decode(bart, projector, features, indices, tokenizer, strength=0., train_mean=None):
    bart.eval()
    projector.eval()
    texts = []
    for batch in np.array_split(indices, max(1, (len(indices) + 63) // 64)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            guidance = []
            if strength:
                reference = projector(train_mean.expand(len(batch), -1, -1))
                guidance.append(EEGGuidance(bart, reference, strength))
            generated = bart.generate(inputs_embeds=projector(features[batch]), max_new_tokens=32,
                                      num_beams=1, do_sample=False, logits_processor=guidance)
        texts.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    predictions = np.full((len(features), 4), 0.5)
    predictions[indices] = np.array([parse(text) for text in texts])
    return predictions, texts


def row_losses(logits, targets):
    losses = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")
    return losses.sum(1) / (targets != -100).sum(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "data-root", "encoder-checkpoint", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--decode-from", type=Path, help="Reuse a window-caption run selected on validation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    songs = np.array([c["song"] for c in meta["clips"]])
    starts = np.array([c["start_s"] for c in meta["clips"]])
    rows = np.load(args.cache / "targets.npz")["rows"]
    values = np.load(args.cache / "attributes.npz")["clip_values"]
    assert meta["window_seconds"] == meta["hop_seconds"] == 5 and np.isfinite(values).all()
    splits = make_splits(meta, rows, songs, "block")
    train, val, test = (splits[k] for k in ("train", "val", "test_block"))
    train_clips = np.unique(rows[train, 1])
    assert not set(train_clips) & set(rows[val, 1]) and not set(rows[test, 1]) & set(rows[np.r_[train, val], 1])
    lo, threshold, hi = np.quantile(values[train_clips], [0.4, 0.5, 0.6], axis=0)
    truth = (values >= threshold).astype(int)
    confident = (values > hi).astype(int) - (values < lo).astype(int)
    groups = [train[rows[train, 1] == clip] for clip in train_clips]
    negatives = {}
    for clip in train_clips:
        differs = (np.abs(confident[clip] - confident[train_clips]) == 2).any(axis=1)
        negatives[clip] = train_clips[(songs[train_clips] == songs[clip]) & differs]
    val_pairs = pairs_for(val, rows, songs, confident)
    checkpoint = torch.load(args.encoder_checkpoint, weights_only=True, map_location="cpu")
    encoder = MusicCaptionEncoder(checkpoint["state_dict"]["spatial_filters"], **checkpoint["model"])
    encoder.load_state_dict(checkpoint["state_dict"])
    features = extract_tokens(encoder.cuda(), np.load(args.cache / "eeg.npy", mmap_mode="r"),
                              "cuda", token_mode="ordered", routed=True).cuda()
    del encoder
    centered = features.clone()
    for listener, song in itertools.product(np.unique(rows[:, 0]), np.unique(songs)):
        group = (rows[:, 0] == listener) & (songs[rows[:, 1]] == song)
        centered[group] -= features[train[group[train]]].mean(0)
    model_dir = args.data_root / "models/bart-base-tokenizer"
    tokenizer = BartTokenizer.from_pretrained(model_dir, local_files_only=True)
    encoded = tokenizer([sentence(v) for v in truth], padding=True, return_tensors="pt")
    targets = encoded.input_ids.masked_fill(encoded.attention_mask == 0, -100).cuda()
    result = {"dataset": meta["dataset"], "thresholds": [lo.tolist(), threshold.tolist(), hi.tolist()],
              "encoder_sha256": hashlib.sha256(args.encoder_checkpoint.read_bytes()).hexdigest(),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "selection": "validation macro-song pair accuracy, then macro F1 on generated text",
              "validation": {}}
    best = (-1., -1.)
    arms = ("window_ce", "window_pair", "window_pair_centered", "attribute_pair")
    if args.decode_from:
        previous = json.loads((args.decode_from / "validation.json").read_text())
        if (previous["encoder_sha256"] != result["encoder_sha256"] or previous["thresholds"] != result["thresholds"]
                or previous["config"]["seed"] != args.seed or previous["dataset"] != meta["dataset"]):
            raise ValueError("Validation checkpoint configuration mismatch")
        result["validation"] = previous["validation"]
        result["selected"] = previous["selected"]
        arms = ()
    for arm in arms:
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        x = centered if arm.endswith("centered") else features
        bart = load_bart(model_dir, args.data_root / "models/lp-music-caps/model.safetensors").cuda()
        projector = projector_for(arm)
        # Tune the EEG bridge and final decoder layer, keeping the language model small-data friendly.
        bart.requires_grad_(False)
        bart.model.decoder.layers[-1].requires_grad_(True)
        optimizer = torch.optim.AdamW([{"params": projector.parameters(), "lr": 0.0005},
                                       {"params": bart.model.decoder.layers[-1].parameters(), "lr": 0.00015}])
        result["validation"][arm] = []
        for epoch in range(1, args.epochs + 1):
            bart.train()
            projector.train()
            order = rng.permutation(np.concatenate([rng.choice(g, min(6, len(g)), replace=False) for g in groups]))
            for batch in np.array_split(order, int(np.ceil(len(order) / 32))):
                ids = rows[batch, 1]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    memory = projector(x[batch])
                    positive = row_losses(bart(inputs_embeds=memory, labels=targets[ids]).logits, targets[ids])
                    loss = positive.mean()
                    if arm == "attribute_pair":
                        attribute_targets = torch.as_tensor(truth[ids], dtype=torch.float32, device="cuda")
                        attr_logits = projector.regressor(x[batch])
                        loss = loss + F.binary_cross_entropy_with_logits(attr_logits, attribute_targets)
                    if arm != "window_ce":
                        keep = np.array([i for i, clip in enumerate(ids) if len(negatives[clip])], dtype=int)
                        if len(keep):
                            neg = targets[[rng.choice(negatives[ids[i]]) for i in keep]]
                            wrong = row_losses(bart(inputs_embeds=memory[keep], labels=neg).logits, neg)
                            loss = loss + 0.5 * F.softplus(positive[keep] - wrong + 0.2).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(projector.parameters()) + list(bart.model.decoder.layers[-1].parameters()), 1.)
                optimizer.step()
            pred, _ = decode(bart, projector, x, val, tokenizer)
            score = metrics(pred, val, val_pairs, rows, truth)
            result["validation"][arm].append(score)
            key = (score["pair_accuracy"], score["macro_f1"])
            print(arm, epoch, key, flush=True)
            if key > best:
                best = key
                result["selected"] = {"arm": arm, "epoch": epoch}
                torch.save({"projector": projector.state_dict(), "layer": bart.model.decoder.layers[-1].state_dict(),
                            "arm": arm, "epoch": epoch}, args.out / "best.pt")
        del optimizer, bart, projector
        (args.out / "validation.json").write_text(json.dumps(result, indent=2))
    chosen = torch.load((args.decode_from or args.out) / "best.pt", weights_only=True)
    if (chosen["arm"], chosen["epoch"]) != (result["selected"]["arm"], result["selected"]["epoch"]):
        raise ValueError("Checkpoint and validation selection disagree")
    bart = load_bart(model_dir, args.data_root / "models/lp-music-caps/model.safetensors").cuda()
    projector = projector_for(chosen["arm"])
    projector.load_state_dict(chosen["projector"])
    bart.model.decoder.layers[-1].load_state_dict(chosen["layer"])
    x = centered if chosen["arm"].endswith("centered") else features
    train_mean = x[train].mean(0, keepdim=True)
    result["validation_guidance"] = {}
    for strength in (0., 0.5, 1.):
        pred, _ = decode(bart, projector, x, val, tokenizer, strength, train_mean)
        result["validation_guidance"][strength] = metrics(pred, val, val_pairs, rows, truth)
    strength = max(result["validation_guidance"], key=lambda k: (
        result["validation_guidance"][k]["pair_accuracy"], result["validation_guidance"][k]["macro_f1"]))
    result["selected"]["guidance"] = strength
    (args.out / "validation.json").write_text(json.dumps(result, indent=2))
    pred, texts = decode(bart, projector, x, test, tokenizer, strength, train_mean)
    test_pairs = pairs_for(test, rows, songs, confident)
    result["test"] = metrics(pred, test, test_pairs, rows, truth)
    baseline = np.zeros_like(pred)
    for song in np.unique(songs):
        baseline[songs[rows[:, 1]] == song] = (truth[train_clips[songs[train_clips] == song]].mean(0) >= 0.5)
    result["song_template"] = metrics(baseline, test, test_pairs, rows, truth)
    audio = np.load(args.cache / "audio.npy")
    readout = Ridge(alpha=1.).fit(audio[train_clips], truth[train_clips])
    audio_pred = (readout.predict(audio) >= 0.5).astype(float)
    result["reference_audio_clap"] = metrics(audio_pred[rows[:, 1]], test, test_pairs, rows, truth)
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row, text in zip(test, texts, strict=True):
            subject, clip = rows[row]
            item = {"listener": meta["subjects"][subject], "song": int(songs[clip]), "start_s": int(starts[clip]),
                    "generated": text, "reference": sentence(truth[clip])}
            f.write(json.dumps(item) + "\n")
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print("held-out", result["selected"], result["test"], flush=True)


if __name__ == "__main__":
    main()
