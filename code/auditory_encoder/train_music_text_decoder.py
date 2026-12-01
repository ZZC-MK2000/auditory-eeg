"""Decode ordered MoE caption tokens into controlled natural-language attribute descriptions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import BartConfig, BartForConditionalGeneration, BartTokenizer

from train_music_caption_alignment import MusicCaptionEncoder, make_splits


PHRASES = {
    "dense_onsets": "dense rhythmic attacks",
    "bright_timbre": "bright timbre",
    "bass_heavy": "prominent bass",
    "wide_dynamics": "wide dynamics",
    "fast_tempo": "fast tempo",
}


def canonical_text(labels, names):
    present = [PHRASES[name] for name, value in zip(names, labels, strict=True) if value]
    if not present:
        return "No listed rhythm or timbre attribute is prominent."
    return "The music has " + ", ".join(present) + "."


def parse_attributes(text, names):
    lowered = text.casefold()
    return np.array([PHRASES[name].casefold() in lowered for name in names], dtype=np.int8)


def load_bart(model_dir, weights):
    config = BartConfig.from_pretrained(model_dir, local_files_only=True)
    model = BartForConditionalGeneration(config)
    state = load_file(str(weights))
    state = {key.removeprefix("bart."): value for key, value in state.items() if key.startswith("bart.")}
    for module in ("encoder", "decoder"):
        state.setdefault(f"model.{module}.embed_tokens.weight", state["model.shared.weight"])
    model.load_state_dict(state, strict=True)
    return model


class EEGTextProjector(nn.Module):
    def __init__(self, width=128, hidden=768):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden))

    def forward(self, tokens):
        hidden = self.net(tokens)
        return hidden.unsqueeze(1) if hidden.ndim == 2 else hidden


@torch.inference_mode()
def extract_tokens(encoder, eeg, device, token_mode="ordered", routed=False):
    encoder.eval()
    output = []
    for start in range(0, len(eeg), 64):
        waveform = torch.from_numpy(eeg[start:start + 64].copy()).to(device)
        features = encoder.band_features(waveform)
        tokens = encoder.caption_tokens(features, routed=routed)
        output.append((tokens.mean(dim=1) if token_mode == "pooled" else tokens).cpu())
    return torch.cat(output)


@torch.inference_mode()
def generate_attributes(model, projector, tokens, tokenizer, names, device, batch_size=32, mean_tokens=None):
    model.eval()
    projector.eval()
    predictions = []
    texts = []
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start:start + batch_size].to(device)
        if mean_tokens is not None:
            batch = mean_tokens.to(device).expand_as(batch)
        embeddings = projector(batch)
        generated = model.generate(inputs_embeds=embeddings, max_new_tokens=40, num_beams=2,
                                   decoder_start_token_id=model.config.decoder_start_token_id,
                                   no_repeat_ngram_size=2)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        predictions.extend(parse_attributes(text, names) for text in decoded)
        texts.extend(decoded)
    return np.stack(predictions), texts


def attribute_report(predicted, truth, rows, labels):
    window_accuracy = float((predicted == truth).mean())
    keys, inverse = np.unique(np.column_stack((rows[:, 0], labels)), axis=0, return_inverse=True)
    totals = np.zeros((len(keys), predicted.shape[1]), dtype=np.float64)
    np.add.at(totals, inverse, predicted)
    trial_prediction = (totals / np.bincount(inverse)[:, None]) >= 0.5
    trial_truth = np.stack([truth[np.flatnonzero(inverse == index)[0]] for index in range(len(keys))])
    correct = (trial_prediction == trial_truth).sum(axis=1)
    return {"window_attribute_accuracy": window_accuracy,
            "trial_attribute_accuracy": float((trial_prediction == trial_truth).mean()),
            "mean_correct_attributes": float(correct.mean()),
            "fraction_trials_at_least_half": float((correct >= (truth.shape[1] + 1) // 2).mean()),
            "per_attribute_accuracy": {name: float((predicted[:, index] == truth[:, index]).mean())
                                       for index, name in enumerate(PHRASES)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--token-mode", choices=("ordered", "pooled"), default="ordered")
    parser.add_argument("--routed", action="store_true",
                        help="Feed BART the caption-gated MoE output instead of shared temporal tokens")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Use positive epochs and batch size")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    with np.load(args.cache / "targets.npz") as data:
        rows = data["rows"]
    attributes = np.load(args.cache / "attributes.npz")
    names = attributes["names"].tolist()
    if set(names) != set(PHRASES):
        raise ValueError("Text decoder expects the five controlled signal attributes")
    truth = attributes["labels"][rows[:, 1]]
    songs = np.array([clip["song"] for clip in manifest["clips"]])
    song_ids = np.unique(songs)
    labels = np.searchsorted(song_ids, songs[rows[:, 1]])
    splits = make_splits(manifest, rows, songs, "block")
    train, validation, test = (splits[name] for name in ("train", "val", "test_block"))
    checkpoint = torch.load(args.encoder_checkpoint, weights_only=True, map_location="cpu")
    encoder = MusicCaptionEncoder(checkpoint["state_dict"]["spatial_filters"], **checkpoint["model"])
    encoder.load_state_dict(checkpoint["state_dict"], strict=True)
    encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    tokens = extract_tokens(encoder, eeg, device, token_mode=args.token_mode, routed=args.routed)
    model_dir = args.data_root / "models/bart-base-tokenizer"
    tokenizer = BartTokenizer.from_pretrained(model_dir, local_files_only=True)
    bart = load_bart(model_dir, args.data_root / "models/lp-music-caps/model.safetensors").to(device)
    projector = EEGTextProjector().to(device)
    clip_labels = np.searchsorted(song_ids, songs)
    captions = [canonical_text(attributes["song_labels"][label], names) for label in clip_labels]
    encoded = tokenizer(captions, padding="max_length", truncation=True, max_length=48, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    targets = input_ids.masked_fill(attention_mask == 0, -100)
    optimizer = torch.optim.AdamW(list(projector.parameters()) + list(bart.parameters()), lr=args.lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(17)
    history = []
    best = None
    best_state = None
    mean_tokens = tokens[train].mean(dim=0, keepdim=True)
    for epoch in range(1, args.epochs + 1):
        projector.train()
        bart.train()
        order = torch.as_tensor(train)[torch.randperm(len(train), generator=generator)]
        total_loss = 0.0
        for batch in order.split(args.batch):
            clip_ids = torch.as_tensor(rows[batch.numpy(), 1], device=device)
            output = bart(inputs_embeds=projector(tokens[batch].to(device)),
                          labels=targets[clip_ids], return_dict=True)
            loss = output.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(projector.parameters()) + list(bart.parameters()), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        predicted, _ = generate_attributes(bart, projector, tokens[validation], tokenizer, names, device)
        metrics = attribute_report(predicted, truth[validation], rows[validation], labels[validation])
        history.append({"epoch": epoch, "train_token_loss": total_loss / len(train), "validation": metrics})
        print(epoch, history[-1], flush=True)
        selection = (metrics["fraction_trials_at_least_half"], metrics["trial_attribute_accuracy"])
        if best is None or selection > best:
            best = selection
            best_state = {"projector": {key: value.detach().cpu().clone() for key, value in projector.state_dict().items()},
                          "bart": {key: value.detach().cpu().clone() for key, value in bart.state_dict().items()},
                          "epoch": epoch}
    projector.load_state_dict(best_state["projector"])
    bart.load_state_dict(best_state["bart"])
    predicted, generated = generate_attributes(bart, projector, tokens[test], tokenizer, names, device)
    test_metrics = attribute_report(predicted, truth[test], rows[test], labels[test])
    mean_predicted, _ = generate_attributes(bart, projector, tokens[test], tokenizer, names, device, mean_tokens=mean_tokens)
    control_metrics = attribute_report(mean_predicted, truth[test], rows[test], labels[test])
    torch.save({"projector": best_state["projector"], "bart": best_state["bart"], "epoch": best_state["epoch"],
                "encoder_checkpoint": str(args.encoder_checkpoint), "names": names,
                "token_mode": args.token_mode, "routed": args.routed}, args.out / "text_decoder.pt")
    examples = [{"subject": manifest["subjects"][int(rows[index, 0])], "song": int(songs[rows[index, 1]]),
                 "text": text, "predicted": dict(zip(names, prediction.astype(bool).tolist(), strict=True)),
                 "truth": dict(zip(names, truth[index].astype(bool).tolist(), strict=True))}
                for index, text, prediction in zip(test[:100], generated[:100], predicted[:100], strict=True)]
    report = {"configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "best_epoch": best_state["epoch"], "history": history, "test": test_metrics,
              "mean_token_control": control_metrics, "random_attribute_accuracy": 0.5,
              "constant_attribute_accuracy": float((np.broadcast_to(truth[train].mean(axis=0) >= 0.5, truth[test].shape) == truth[test]).mean()),
              "examples": examples}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
