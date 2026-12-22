"""Train and evaluate full-window EEG to frozen CLAP-text alignment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from torch import nn
from torch.nn import functional as F

from spatial_spectral import BANDS, SpectralTokenizer


N_FILTERS = 32
D_MODEL = 128
ARMS = {
    "legacy19": ("legacy19", True),
    "global_pca": ("global_pca", True),
    "global_csp": ("global_csp", True),
    "regional_csp": ("regional_csp", True),
    "random_regions": ("random_regions", True),
    "regional_no_rank_loss": ("regional_csp", False),
}


def regularized_csp(low, high, n_filters, shrinkage=0.1):
    # Reject null directions before shrinkage (e.g. the removed common reference).
    total = low + high
    values, vectors = eigh(total)
    keep = vectors[:, values > values[-1] * 1e-6]
    if keep.shape[1] < n_filters:
        raise ValueError(f"Requested {n_filters} CSP components with rank {keep.shape[1]}")
    projected = [keep.T @ cov @ keep for cov in (low, high)]
    regularized = [(1 - shrinkage) * cov + shrinkage * np.trace(cov) / len(cov) * np.eye(len(cov))
                   for cov in projected]
    eigenvalues, vectors = eigh(regularized[1], regularized[0] + regularized[1])
    order = np.argsort(-np.abs(eigenvalues - 0.5))[:n_filters]
    return (keep @ vectors[:, order]).T


def fit_filters(x, rows, clip, pulse, groups, legacy):
    # Train rows only; equal trial weight after trace normalization.
    cov = {}
    for batch in rows.split(32):
        eeg = x[batch, :, ::4]
        eeg = eeg - eeg.mean(dim=-1, keepdim=True)
        value = eeg @ eeg.mT
        value = value / value.diagonal(dim1=-1, dim2=-2).sum(-1).clamp_min(1e-8)[:, None, None]
        for index, matrix in zip(clip[batch].tolist(), value.cpu().numpy(), strict=True):
            cov.setdefault(index, []).append(matrix)
    clip_ids = np.array(sorted(cov))
    matrices = np.stack([np.mean(cov[i], axis=0) for i in clip_ids]).astype(np.float64)
    threshold = np.median(pulse[clip_ids])
    positive = pulse[clip_ids] > threshold
    if positive.sum() < 2 or (~positive).sum() < 2:
        raise ValueError("Insufficient training examples on either side of the pulse proxy split")
    low, high = matrices[~positive].mean(0), matrices[positive].mean(0)
    n_channels = len(low)
    _, pca = eigh(matrices.mean(0))
    out = {
        "legacy19": np.pad(np.eye(n_channels)[np.asarray(legacy) - 1], ((0, N_FILTERS - len(legacy)), (0, 0))),
        "global_pca": pca[:, -N_FILTERS:].T[::-1],
        "global_csp": regularized_csp(low, high, N_FILTERS),
    }
    global_half = out["global_csp"][:N_FILTERS // 2]
    permuted = np.random.default_rng(1701).permutation(n_channels)
    group_sizes = np.cumsum([len(indices) for indices in groups.values()])[:-1]
    rng_groups = dict(zip(groups, np.split(permuted, group_sizes), strict=True))
    for name, arrangement in (("regional_csp", groups), ("random_regions", rng_groups)):
        sections = [global_half]
        quotient, remainder = divmod(N_FILTERS // 2, len(groups))
        for group_id, indices in enumerate(arrangement.values()):
            ix = np.ix_(indices, indices)
            local = regularized_csp(low[ix], high[ix], quotient + int(group_id < remainder))
            padded = np.zeros((len(local), n_channels))
            padded[:, indices] = local
            sections.append(padded)
        out[name] = np.concatenate(sections)
    filters = {name: torch.from_numpy((weights / np.maximum(np.linalg.norm(weights, axis=1, keepdims=True), 1e-10))
                                     .astype(np.float32)).to(x.device) for name, weights in out.items()}
    return filters, float(threshold)


class ResidualExpert(nn.Module):
    def __init__(self, width=D_MODEL, hidden_width=256, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, hidden_width)
        self.down = nn.Linear(hidden_width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        residual = self.dropout(self.down(F.gelu(self.up(self.norm(tokens)))))
        return tokens + residual


class TaskGatedMoE(nn.Module):
    """MMoE-style routing between one shared and one task-specific expert."""

    def __init__(self, tasks, dropout=0.2, expert_width=256):
        super().__init__()
        self.tasks = tuple(tasks)
        self.experts = nn.ModuleDict({"shared": ResidualExpert(hidden_width=expert_width, dropout=dropout)})
        self.gates = nn.ModuleDict()
        for task in self.tasks:
            self.experts[task] = ResidualExpert(hidden_width=expert_width, dropout=dropout)
            self.gates[task] = nn.Linear(D_MODEL, 2)

    def route(self, tokens, task):
        context = tokens.mean(dim=1)
        weights = self.gates[task](context).softmax(dim=-1)
        shared = self.experts["shared"](tokens)
        private = self.experts[task](tokens)
        routed = weights[:, 0, None, None] * shared + weights[:, 1, None, None] * private
        return routed, weights

    def statistics(self, tokens):
        result = {}
        for task in self.tasks:
            weights = self.gates[task](tokens.mean(dim=1)).softmax(dim=-1)
            mean = weights.mean(dim=0)
            result[task] = {
                "mean_weights": mean.tolist(),
                "weight_std": weights.std(dim=0).tolist(),
                "effective_experts": float(1 / mean.detach().square().sum().clamp_min(1e-8)),
            }
        return result


class MusicCaptionEncoder(nn.Module):
    """Fixed spatial filters, temporal EEG encoding and optional task-gated experts."""

    def __init__(self, filters, sample_rate, n_tokens, dropout=0.2, architecture="shared",
                 tasks=("caption",), expert_width=256):
        super().__init__()
        if architecture not in {"shared", "moe"} or not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("Use architecture shared/moe and distinct nonempty tasks")
        if any(task not in {"song", "caption"} for task in tasks):
            raise ValueError("Tasks must be song or caption")
        self.architecture = architecture
        self.tasks = tuple(tasks)
        self.default_task = tasks[0]
        self.register_buffer("spatial_filters", filters.detach().clone())
        self.tokenizer = SpectralTokenizer(N_FILTERS, patch=sample_rate, sfreq=sample_rate, d=D_MODEL)
        dim = N_FILTERS * len(BANDS)
        self.register_buffer("feature_mean", torch.zeros(dim))
        self.register_buffer("feature_std", torch.ones(dim))
        self.position = nn.Parameter(torch.empty(1, n_tokens, D_MODEL))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.feature_dropout = nn.Dropout(dropout)
        block = nn.TransformerEncoderLayer(D_MODEL, 4, D_MODEL * 4, dropout=dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.temporal = nn.TransformerEncoder(block, num_layers=4, enable_nested_tensor=False)
        if architecture == "moe":
            self.moe = TaskGatedMoE(self.tasks, dropout=dropout, expert_width=expert_width)
            self.heads = nn.ModuleDict({task: nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 512))
                                        for task in self.tasks})
        else:
            self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 512))
            if len(self.tasks) > 1:
                self.caption_head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 512))

    def band_features(self, eeg):
        return self.tokenizer.band_features(self.spatial_filters @ eeg)

    def standardize(self, features):
        return ((features - self.feature_mean) / self.feature_std).clamp(-8, 8)

    def input_tokens(self, features):
        return self.tokenizer.proj(self.feature_dropout(self.standardize(features))) + self.position

    def encode_tokens(self, features):
        return self.temporal(self.input_tokens(features))

    def task_output(self, tokens, task):
        if task not in self.tasks:
            raise ValueError(f"Task {task!r} is not enabled")
        if self.architecture == "moe":
            routed, _ = self.moe.route(tokens, task)
            projection = self.heads[task](routed.mean(dim=1))
        else:
            head = self.head if len(self.tasks) == 1 or task == "song" else self.caption_head
            projection = head(tokens.mean(dim=1))
        return tokens, tokens.mean(dim=1), F.normalize(projection)

    def forward(self, features, task=None):
        return self.task_output(self.encode_tokens(features), task or self.default_task)

    def forward_tasks(self, features, tasks):
        tokens = self.encode_tokens(features)
        return {task: self.task_output(tokens, task) for task in tasks}

    def gate_statistics(self, features):
        if self.architecture != "moe":
            return None
        return self.moe.statistics(self.encode_tokens(features))

    def caption_tokens(self, features, routed=True):
        tokens = self.encode_tokens(features)
        if routed and self.architecture == "moe":
            tokens, _ = self.moe.route(tokens, "caption")
        return tokens

    def encode_eeg(self, eeg, task=None):
        return self(self.band_features(eeg), task=task)


def contrastive_loss(embeddings, clip_ids, texts, caption_ids, song_ids, temperature, full_catalog=False):
    candidate_ids = (torch.arange(len(texts), device=texts.device) if full_catalog
                     else torch.unique(clip_ids, sorted=True))
    logits = embeddings @ texts[candidate_ids].T / temperature
    positive = caption_ids[clip_ids, None] == caption_ids[candidate_ids][None, :]
    # Same-song different captions are unknown rather than negatives. This also masks overlaps.
    eligible = positive | (song_ids[clip_ids, None] != song_ids[candidate_ids][None, :])
    positives = logits.masked_fill(~positive, -torch.inf)
    candidates = logits.masked_fill(~eligible, -torch.inf)
    eeg_to_text = (candidates.logsumexp(1) - positives.logsumexp(1)).mean()
    # Text prototypes with no batch EEG positive still compete in the forward direction.
    present = positive.any(dim=0)
    text_to_eeg = (candidates[:, present].logsumexp(0) - positives[:, present].logsumexp(0)).mean()
    return (eeg_to_text + text_to_eeg) / 2


def variance_covariance_loss(pooled, mode="covariance"):
    centered = pooled - pooled.mean(0)
    cov = centered.T @ centered / (len(centered) - 1)
    sd = torch.sqrt(cov.diagonal() + 1e-4)
    variance = F.relu(0.5 - sd).mean()
    off = cov - torch.diag(cov.diagonal())
    if mode == "correlation":
        # Penalize redundant directions regardless of their overall amplitude.
        decorrelation = (off / (sd[:, None] * sd[None, :])).square().sum() / cov.shape[0]
    else:
        decorrelation = off.square().sum() / (cov.shape[0] * (cov.shape[0] - 1))
    return variance, decorrelation


def rank_statistics(value):
    value = value.detach().double().cpu()
    centered = value - value.mean(0)
    eigenvalues = torch.linalg.svdvals(centered).square()
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-18)
    return {
        "effective_rank": float(torch.exp(-(probabilities * probabilities.clamp_min(1e-18).log()).sum())
                                if eigenvalues.sum() > 1e-18 else 0),
        "mean_feature_sd": float(centered.square().mean(0).sqrt().mean()),
        "top_component_share": float(probabilities[0]),
    }


def matching_scores(embedding, clips, text, songs, starts, caption_ids, window):
    candidates = torch.unique(clips)
    scores = embedding @ text[candidates].T
    exact = clips[:, None] == candidates[None, :]
    equivalent = caption_ids[clips, None] == caption_ids[candidates][None, :]
    paired = scores[exact][:, None]
    same_song = songs[clips, None] == songs[candidates][None, :]
    separate = (starts[clips, None] - starts[candidates][None, :]).abs() >= window
    cross = ~same_song & ~equivalent
    within = same_song & separate & ~equivalent
    metrics = {"paired_cosine": float(paired.mean())}
    for name, mask in (("cross_song", cross), ("within_song_nonoverlap", within)):
        valid = mask.any(dim=1)
        if not valid.any():
            metrics[name] = None
            continue
        deltas = paired - scores
        credit = (deltas > 1e-6).float() + 0.5 * (deltas.abs() <= 1e-6)
        count = mask.sum(dim=1)[valid]
        metrics[name] = {
            "pair_accuracy": float(((credit * mask).sum(dim=1)[valid] / count).mean()),
            "mean_margin": float(((deltas * mask).sum(dim=1)[valid] / count).mean()),
            "queries": int(valid.sum()),
        }
    return metrics


def center_within_recordings(pooled, subjects, song_ids):
    residual = pooled.clone()
    for subject, song in torch.unique(torch.stack((subjects, song_ids), dim=1), dim=0):
        rows = (subjects == subject) & (song_ids == song)
        residual[rows] -= pooled[rows].mean(dim=0)
    return residual


def build_song_reference(target, songs, training_clips):
    song_ids = torch.unique(songs)
    unique_clips = torch.unique(training_clips)
    if not torch.equal(torch.unique(songs[unique_clips]), song_ids):
        raise ValueError("Song identification requires examples of every candidate in the training fold")
    prototypes = torch.stack([target[unique_clips[songs[unique_clips] == song]].mean(0) for song in song_ids])
    return song_ids, F.normalize(prototypes)


def song_identification(embedding, song_labels, subjects, reference):
    song_ids, prototypes = reference
    scores = embedding @ prototypes.T
    window_prediction = song_ids[scores.argmax(dim=1)]
    playbacks, inverse = torch.unique(torch.stack((subjects, song_labels), dim=1), dim=0, return_inverse=True)
    playback_scores = scores.new_zeros(len(playbacks), len(song_ids))
    playback_scores.index_add_(0, inverse, scores)
    playback_prediction = song_ids[playback_scores.argmax(dim=1)]
    return {"window_top1": float((window_prediction == song_labels).float().mean()),
            "trial_top1": float((playback_prediction == playbacks[:, 1]).float().mean()),
            "windows": len(scores), "trials": len(playbacks), "candidates": song_ids.tolist()}


def make_splits(manifest, rows, songs, protocol="joint"):
    stimulus = songs[rows[:, 1]]
    if protocol in {"trial", "block"}:
        ordered_songs = np.unique(songs)
        if protocol == "block":
            counts = [int((songs == song).sum()) for song in ordered_songs]
            if len(set(counts)) != 1 or counts[0] < 12 or counts[0] % 4:
                raise ValueError("Block splits need equally sized song panels with at least 12 windows")
            local = np.empty(len(songs), dtype=np.int64)
            for song in ordered_songs:
                indices = np.flatnonzero(songs == song)
                local[indices] = np.arange(len(indices))
            slot = local[rows[:, 1]]
            train_end = counts[0] * 3 // 4
            val_end = counts[0] * 7 // 8
            return {name: np.flatnonzero(mask) for name, mask in {
                "train": slot < train_end, "val": (slot >= train_end) & (slot < val_end),
                "test_block": slot >= val_end,
            }.items()}
        # Both benchmark panels contain one continuous presentation per listener and song.
        slots = {10: ((0, 5), (2, 7)), 12: ((0, 4, 8), (2, 6))}
        if len(ordered_songs) not in slots:
            raise ValueError("Trial splits support the 10-song NMED-T and 12-song MUSIN-G panels")
        test_slots, val_slots = slots[len(ordered_songs)]
        relative_slot = (np.searchsorted(ordered_songs, stimulus) - rows[:, 0]) % len(ordered_songs)
        test_trial = np.isin(relative_slot, test_slots)
        val_trial = np.isin(relative_slot, val_slots)
        return {name: np.flatnonzero(mask) for name, mask in {
            "train": ~(test_trial | val_trial), "val": val_trial, "test_trial": test_trial,
        }.items()}

    subjects = np.asarray(manifest["subjects"])[rows[:, 0]]
    test_subject = np.isin(subjects, manifest["test_subjects"])
    val_subject = np.isin(subjects, manifest["val_subjects"])
    source_subject = ~(test_subject | val_subject)
    test_song = np.isin(stimulus, manifest["test_songs"])
    val_song = np.isin(stimulus, manifest["val_songs"])
    return {name: np.flatnonzero(mask) for name, mask in {
        "train": source_subject & ~(test_song | val_song),
        "val": val_subject & val_song,
        "test_joint": test_subject & test_song,
        "test_song_only": source_subject & test_song,
    }.items()}


def summarize_trial_split(manifest, rows, songs, splits):
    groups = {}
    for split, indices in splits.items():
        pairs = np.column_stack((rows[indices, 0], songs[rows[indices, 1]]))
        groups[split] = {(int(person), int(song)) for person, song in pairs}
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("A physical playback trial crosses split boundaries")
    return {split: [{"subject": manifest["subjects"][person], "song": song} for person, song in sorted(trials)]
            for split, trials in groups.items()}


@torch.no_grad()
def evaluate(model, features, indices, clip, subject, text, songs, starts, caption_ids, window,
             include_rank=True, song_reference=None, tasks=None):
    model.eval()
    tasks = tuple(tasks or model.tasks)
    outputs = {task: [] for task in tasks}
    for batch in indices.split(64):
        for task, (tokens, pooled, embedding) in model.forward_tasks(features[batch], tasks).items():
            outputs[task].append((tokens, pooled, embedding))
    clips = clip[indices]
    actual = {}
    rank = {}
    multiple = len(tasks) > 1
    for task in tasks:
        tokens, pooled, embedding = (torch.cat(part) for part in zip(*outputs[task], strict=True))
        if task == "song":
            if song_reference is None:
                raise ValueError("Song evaluation needs training-fold song prototypes")
            actual[task] = {"song_identification": song_identification(embedding, songs[clips], subject[indices],
                                                                       song_reference)}
        else:
            actual[task] = matching_scores(embedding, clips, text, songs, starts, caption_ids, window)
        if include_rank:
            prefix = f"{task}_" if multiple else ""
            inputs = features[indices]
            rank.update({
                f"{prefix}pooled_spectral_features": rank_statistics(model.standardize(inputs).mean(dim=1)),
                f"{prefix}pooled_transformer_input": rank_statistics(model.input_tokens(inputs).mean(dim=1)),
                f"{prefix}tokens": rank_statistics(tokens.flatten(0, 1)),
                f"{prefix}tokens_centered_per_time": rank_statistics((tokens - tokens.mean(0)).flatten(0, 1)),
                f"{prefix}pooled": rank_statistics(pooled),
                f"{prefix}pooled_centered_per_recording": rank_statistics(center_within_recordings(pooled, subject[indices], songs[clips])),
                f"{prefix}clap_projection": rank_statistics(embedding),
            })
    if not include_rank:
        return actual if multiple else actual[tasks[0]]
    result = {"real": actual if multiple else actual[tasks[0]], "rank": rank}
    gates = model.gate_statistics(features[indices])
    if gates is not None:
        result["gates"] = gates
    return result


def train_arm(args, arm, seed, model, features, splits, data, song_audio=None):
    clip, subject, text, songs, starts, caption_ids, window = data
    tasks = tuple(args.tasks)
    train, validation = splits["train"], splits["val"]
    with torch.no_grad():
        model.feature_mean.copy_(features[train].mean(dim=(0, 1)))
        model.feature_std.copy_(features[train].std(dim=(0, 1)).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = torch.Generator(device=features.device).manual_seed(seed)
    song_reference = None
    if "song" in tasks:
        song_reference = build_song_reference(song_audio if song_audio is not None else text, songs, clip[train])
    initial = evaluate(model, features, validation, *data, include_rank=False,
                       song_reference=song_reference, tasks=tasks)
    initial_caption = initial["caption"] if len(tasks) > 1 else initial
    if "caption" in tasks and initial_caption["within_song_nonoverlap"] is None:
        raise ValueError("Validation needs nonoverlapping clips with different captions")
    history = [{"epoch": 0, "validation": initial}]
    diagnostics = {}
    if args.development_only:
        diagnostics["initial"] = {name: evaluate(model, features, idx, *data, song_reference=song_reference, tasks=tasks)
                                  for name, idx in splits.items()}
    best = None
    best_epoch, state = 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = train[torch.randperm(len(train), generator=rng, device=train.device)].split(args.batch)
        task_loss_sums = {task: 0.0 for task in tasks}
        sum_reg = sum_var = sum_cov = 0.0
        examples = 0
        for batch in batches:
            if len(batch) < 2:
                continue
            losses = {}
            pooled_by_task = {}
            for task, (_, pooled, projected) in model.forward_tasks(features[batch], tasks).items():
                pooled_by_task[task] = pooled
                if task == "song":
                    loss_songs, loss_text = song_reference
                    losses[task] = contrastive_loss(projected, torch.searchsorted(loss_songs, songs[clip[batch]]),
                                                    loss_text, torch.arange(len(loss_songs), device=features.device),
                                                    loss_songs, args.temperature, full_catalog=True)
                else:
                    losses[task] = contrastive_loss(projected, clip[batch], text, caption_ids, songs, args.temperature)
            contrast = torch.stack(list(losses.values())).mean()
            rank_loss = contrast.new_zeros(())
            if ARMS[arm][1]:
                penalties = [variance_covariance_loss(pooled_by_task[task], args.rank_loss) for task in tasks]
                var = torch.stack([value[0] for value in penalties]).mean()
                cov = torch.stack([value[1] for value in penalties]).mean()
                rank_loss = args.variance_weight * var + args.covariance_weight * cov
                sum_var += float(var.detach()) * len(batch)
                sum_cov += float(cov.detach()) * len(batch)
            loss = contrast + rank_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            for task, value in losses.items():
                task_loss_sums[task] += float(value.detach()) * len(batch)
            sum_reg += float(rank_loss.detach()) * len(batch)
            examples += len(batch)
        val = evaluate(model, features, validation, *data, include_rank=False,
                       song_reference=song_reference, tasks=tasks)
        history.append({"epoch": epoch, "train_contrastive_loss": sum(task_loss_sums.values()) / examples,
                        "train_task_contrastive_loss": {task: value / examples for task, value in task_loss_sums.items()},
                        "train_rank_loss": sum_reg / examples, "train_variance_penalty": sum_var / examples,
                        "train_off_diagonal_penalty": sum_cov / examples, "validation": val})
        if len(tasks) > 1:
            selection = (val["song"]["song_identification"]["trial_top1"],
                         val["caption"]["within_song_nonoverlap"]["mean_margin"])
            improved = best is None or selection > best
        elif tasks == ("song",):
            identification = val["song_identification"]
            selection = (identification["trial_top1"], identification["window_top1"])
            improved = best is None or selection > best
        else:
            selection = val["within_song_nonoverlap"]["mean_margin"]
            improved = best is None or selection > best + 1e-6
        if improved:
            best, best_epoch = selection, epoch
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    if args.development_only:
        diagnostics["last"] = {name: evaluate(model, features, idx, *data, song_reference=song_reference, tasks=tasks)
                               for name, idx in splits.items()}
    model.load_state_dict(state)
    result = {"arm": arm, "seed": seed, "best_epoch": best_epoch, "history": history}
    if diagnostics:
        result["development_diagnostics"] = diagnostics
    result["splits"] = {name: evaluate(model, features, idx, *data, song_reference=song_reference, tasks=tasks)
                        for name, idx in splits.items()}
    checkpoint = {"state_dict": state, "model": {"sample_rate": args.eeg_rate, "n_tokens": window,
                                                "dropout": args.dropout, "architecture": args.architecture,
                                                "tasks": tasks, "expert_width": args.expert_width},
                  "arm": arm, "seed": seed, "song_target": args.song_target}
    if song_reference is not None:
        checkpoint["song_ids"], checkpoint["song_prototypes"] = (value.cpu() for value in song_reference)
    torch.save(checkpoint, args.out / f"{arm}_s{seed}.pt")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--variance-weight", type=float, default=1.0)
    parser.add_argument("--covariance-weight", type=float, default=0.1)
    parser.add_argument("--rank-loss", choices=("correlation", "covariance"), default="covariance",
                        help="Use scale-normalized decorrelation or the original pilot covariance penalty")
    parser.add_argument("--split", choices=("trial", "block", "joint"), default="trial",
                        help="Whole playback, within-recording temporal block, or listener-and-song holdout")
    parser.add_argument("--positive-unit", choices=("clip", "song"), default="clip",
                        help="Legacy single-task selector used when --tasks is auto")
    parser.add_argument("--architecture", choices=("shared", "moe"), default="shared",
                        help="Shared temporal encoder or task-gated mixture of experts")
    parser.add_argument("--tasks", choices=("auto", "song", "caption", "both"), default="auto",
                        help="Auto preserves --positive-unit; both trains song and caption pathways jointly")
    parser.add_argument("--expert-width", type=int, default=256,
                        help="Hidden width of each residual expert in MoE mode")
    parser.add_argument("--song-target", choices=("audio", "text"), default="text",
                        help="Use frozen stimulus-audio CLAP or caption-derived song prototypes")
    parser.add_argument("--development-only", action="store_true",
                        help="Load and evaluate just the training and validation windows")
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1 or args.batch < 2 or args.temperature <= 0 or args.expert_width < D_MODEL:
        parser.error("Use positive epochs, patience and temperature, batch >= 2, and expert width >= model width")
    args.tasks = ({"auto": ("song",) if args.positive_unit == "song" else ("caption",),
                   "song": ("song",), "caption": ("caption",), "both": ("song", "caption")}[args.tasks])
    if "song" in args.tasks and args.split not in {"trial", "block"}:
        parser.error("Song prototypes require the trial split so every candidate has training examples")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_bytes = (args.cache / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    args.eeg_rate = manifest["eeg_rate"]
    with np.load(args.cache / "targets.npz") as cache:
        rows, text = cache["rows"], torch.from_numpy(cache["text"]).to(device)
    song_audio = None
    if args.song_target == "audio":
        audio = np.load(args.cache / "audio.npy")
        if audio.shape != text.shape or not np.isfinite(audio).all():
            raise ValueError("Audio CLAP targets must be finite and match the caption target matrix")
        if not np.allclose(np.linalg.norm(audio, axis=-1), 1, atol=1e-5):
            raise ValueError("Audio CLAP targets must be L2-normalized")
        song_audio = torch.from_numpy(audio).to(device)
    clips = manifest["clips"]
    song_array = np.array([row["song"] for row in clips])
    pulse = np.array([row["pulse_proxy"] for row in clips])
    split_indices = make_splits(manifest, rows, song_array, args.split)
    trials = None
    if args.split == "trial":
        trials = summarize_trial_split(manifest, rows, song_array, split_indices)
    if args.development_only:
        source_rows = np.sort(np.concatenate([split_indices["train"], split_indices["val"]]))
        split_indices = {name: np.searchsorted(source_rows, split_indices[name]) for name in ("train", "val")}
        rows = rows[source_rows]
    else:
        source_rows = np.arange(len(rows))
    _, caption = np.unique([" ".join(row["caption"].casefold().split()) for row in clips], return_inverse=True)
    songs, starts, caption_ids, subject, clip = (torch.as_tensor(array, device=device) for array in
        (song_array, [row["start_s"] for row in clips], caption, rows[:, 0], rows[:, 1]))
    splits = {name: torch.as_tensor(idx, device=device) for name, idx in split_indices.items()}
    if any(len(idx) < 2 for idx in splits.values()):
        raise ValueError("Each train/validation/test combination must contain more than one row")
    data = (clip, subject, text, songs, starts, caption_ids, manifest["window_seconds"])
    eeg = np.load(args.cache / "eeg.npy", mmap_mode="r")
    x = torch.empty((len(source_rows), *eeg.shape[1:]), dtype=torch.float32, device=device)
    for start in range(0, len(x), 32):
        x[start:start + 32].copy_(torch.from_numpy(eeg[source_rows[start:start + 32]]))
    filters, threshold = fit_filters(x, splits["train"], clip, pulse, manifest["region_indices"], manifest["legacy_electrodes"])

    summary = {"configuration": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
               "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "csp_train_pulse_threshold": threshold,
               "n_by_split": {name: len(idx) for name, idx in splits.items()}, "runs": []}
    if trials is not None:
        summary["playback_trials"] = {name: trials[name] for name in splits}
    cached_name, features = None, None
    for arm in args.arms:
        front, _ = ARMS[arm]
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = MusicCaptionEncoder(filters[front], args.eeg_rate, manifest["window_seconds"], args.dropout,
                                        architecture=args.architecture, tasks=args.tasks,
                                        expert_width=args.expert_width).to(device)
            if front != cached_name:
                with torch.no_grad():
                    features = torch.cat([model.band_features(batch) for batch in x.split(32)])
                cached_name = front
            result = train_arm(args, arm, seed, model, features, splits, data, song_audio=song_audio)
            summary["runs"].append(result)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            if args.development_only:
                split_name = "val"
            elif args.split == "trial":
                split_name = "test_trial"
            elif args.split == "block":
                split_name = "test_block"
            else:
                split_name = "test_joint"
            metrics = result["splits"][split_name]
            rank_key = "pooled" if len(args.tasks) == 1 else "song_pooled"
            print(arm, seed, "epoch", result["best_epoch"], split_name, "real", metrics["real"],
                  "pooled rank", metrics["rank"][rank_key]["effective_rank"],
                  "gates", metrics.get("gates"), flush=True)


if __name__ == "__main__":
    main()
