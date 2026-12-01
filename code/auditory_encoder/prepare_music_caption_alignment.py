"""Prepare an onset-audited MUSIN-G EEG and music-caption pilot."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt
from transformers import ClapModel, ClapProcessor


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "information"))
from caption_lp import BartCaptionModel, SR, N_SAMPLES, load_file  # noqa: E402


EEG_RATE = 200
WINDOW = 8
HOP = 4
FIRST_SECOND = 16
VAL_SONGS = (3, 9)
TEST_SONGS = (6, 10, 12)
# The 19-channel mapping used by build_multidataset_cache. E129 is the Cz reference.
LEGACY_ELECTRODES = (25, 8, 33, 24, 5, 124, 122, 45, 42, 55, 93, 108, 58, 60, 62, 85, 96, 70, 83)


def resample(wave, source_rate, target_rate):
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(wave, target_rate // divisor, source_rate // divisor, axis=-1)


def clean_caption(caption):
    caption = re.sub(r"^The low quality recording features\s+", "", caption.strip(), flags=re.I)
    sentences = re.findall(r"[^.!?]+[.!?]+", caption)
    complete = " ".join(sentence.strip() for sentence in sentences)
    if len(complete.split()) >= 5:
        caption = complete
    if not caption or len(caption.split()) < 5:
        raise ValueError(f"Empty or unusable caption: {caption!r}")
    return caption[0].upper() + caption[1:]


def pulse_proxy(waveform):
    """Audio-only proxy for rhythmic periodicity, not a perceptual label."""
    frame = SR // 50
    envelope = np.sqrt(np.mean(waveform.reshape(-1, frame) ** 2, axis=1))
    onset = np.maximum(np.diff(np.log(envelope + 1e-4), prepend=np.log(envelope[0] + 1e-4)), 0)
    power = np.abs(np.fft.rfft((onset - onset.mean()) * np.hanning(len(onset)))) ** 2
    frequencies = np.fft.rfftfreq(len(onset), 1 / 50)
    return float(power[(frequencies >= 0.75) & (frequencies <= 4)].max() / (power[1:].sum() + 1e-12))


@torch.inference_mode()
def caption_targets(models, clap_dir, audio, device):
    captioner = BartCaptionModel(bart_type=str(models / "bart-base-tokenizer")).to(device).eval()
    state = load_file(str(models / "lp-music-caps" / "model.safetensors"))
    for module in ("encoder", "decoder"):
        state.setdefault(f"bart.model.{module}.embed_tokens.weight", state["bart.model.shared.weight"])
    captioner.load_state_dict(state)
    captions = []
    for start in range(0, len(audio), 8):
        clips = np.stack(audio[start:start + 8])
        padded = np.pad(clips, ((0, 0), (0, N_SAMPLES - clips.shape[1])))
        hidden = captioner.audio_encoder(torch.from_numpy(padded).to(device))
        ids = captioner.bart.generate(inputs_embeds=hidden, max_new_tokens=64, num_beams=3,
                                    min_length=5, repetition_penalty=1.1)
        captions.extend(clean_caption(value) for value in captioner.tokenizer.batch_decode(ids, skip_special_tokens=True))
    del captioner, state

    processor = ClapProcessor.from_pretrained(clap_dir, local_files_only=True)
    clap = ClapModel.from_pretrained(clap_dir, local_files_only=True).to(device).eval()
    encoded = []
    for start in range(0, len(captions), 32):
        batch = processor(text=captions[start:start + 32], return_tensors="pt", padding=True).to(device)
        encoded.append(torch.nn.functional.normalize(clap.get_text_features(**batch).pooler_output).cpu().numpy())
    return captions, np.concatenate(encoded)


@torch.inference_mode()
def audio_targets(clap_dir, audio, device):
    from transformers import ClapModel, ClapProcessor

    processor = ClapProcessor.from_pretrained(clap_dir, local_files_only=True)
    clap = ClapModel.from_pretrained(clap_dir, local_files_only=True).to(device).eval()
    rate = processor.feature_extractor.sampling_rate
    if rate != SR:
        audio = [resample(waveform, SR, rate) for waveform in audio]
    encoded = []
    for start in range(0, len(audio), 16):
        batch = processor(audio=list(audio[start:start + 16]), sampling_rate=rate,
                          return_tensors="pt", padding=True).to(device)
        encoded.append(torch.nn.functional.normalize(clap.get_audio_features(**batch).pooler_output).cpu().numpy())
    return np.concatenate(encoded).astype(np.float32)


def region_groups(locations):
    # EEGLAB template coordinates: X anterior, Y left. Scale fixed by the 129-sensor net.
    regions = {name: [] for name in ("frontal", "central", "temporal", "parietal", "occipital")}
    for index, loc in enumerate(locations):
        x, y = float(loc.X), float(loc.Y)
        if x >= 3:
            region = "frontal"
        elif x <= -5:
            region = "occipital"
        elif abs(y) >= 5.5:
            region = "temporal"
        elif x < -1.5:
            region = "parietal"
        else:
            region = "central"
        regions[region].append(index)
    if min(map(len, regions.values())) < 4:
        raise ValueError(f"Undersized regional CSP group: {list(map(len, regions.values()))}")
    return regions


def prepare_eeg(records, starts, subject_map, dataset, output, window_seconds=WINDOW):
    n_rows = sum(len(starts[song]) for _, song, _ in records)
    eeg = np.lib.format.open_memmap(output / "eeg.npy", mode="w+", dtype=np.float32,
                                    shape=(n_rows, 128, window_seconds * EEG_RATE))
    epoch_rows = []
    montage = None
    for subject, song, record in records:
        source = dataset / subject / f"ses-{song:02d}" / "eeg" / Path(record["source"]).name
        mat = loadmat(source, variable_names=["data", "srate", "chanlocs"], squeeze_me=True, struct_as_record=False)
        raw = mat["data"]
        rate = int(mat["srate"])
        channel_names = [str(ch.labels) for ch in mat["chanlocs"]]
        if (channel_names != [f"E{i}" for i in range(1, 130)] or rate != record["crop_sample_rate"]
                or raw.shape[0] != 129 or np.any(raw[-1]) or not np.isfinite(raw).all()
                or not math.isclose(raw.shape[1] / rate, record["eeg_duration_seconds"], abs_tol=1e-5)):
            raise ValueError(f"Unexpected stream, duration or reference in {source}")
        coords = np.array([[ch.X, ch.Y, ch.Z] for ch in mat["chanlocs"][:128]])
        if montage is None:
            montage = coords
            groups = region_groups(mat["chanlocs"][:128])
        if not np.allclose(coords, montage, atol=1e-4):
            raise ValueError(f"Inconsistent electrode coordinates in {source}")

        raw = raw[:128].astype(np.float32, copy=False)
        sos = butter(4, (0.75, 45), "bandpass", fs=rate, output="sos")
        # Filtering first preserves small-signal EEG riding on large electrode offsets.
        cleaned = np.clip(sosfiltfilt(sos, raw, axis=-1), -200, 200)
        cleaned -= cleaned.mean(axis=0, keepdims=True)
        continuous = resample(cleaned, rate, EEG_RATE)
        onset = round(record["onset_seconds"] * EEG_RATE)
        for second, clip in starts[song]:
            begin = onset + second * EEG_RATE
            epoch = continuous[:, begin:begin + window_seconds * EEG_RATE]
            if epoch.shape != eeg.shape[1:] or not np.isfinite(epoch).all():
                raise ValueError(f"Bad epoch in {source} at {second}s")
            eeg[len(epoch_rows)] = epoch
            epoch_rows.append((subject_map[subject], clip))
    eeg.flush()
    return np.array(epoch_rows, dtype=np.int64), groups


@torch.inference_mode()
def audit_audio_oracle(cache, dataset, clap_dir, device):
    """Score the actual stimulus without using EEG or fitting any parameters."""
    from train_music_caption_alignment import matching_scores

    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if clap_dir.name != manifest["clap_checkpoint"]:
        raise ValueError("Use the same frozen CLAP checkpoint as the cached text targets")
    clips = manifest["clips"]
    processor = ClapProcessor.from_pretrained(clap_dir, local_files_only=True)
    clap = ClapModel.from_pretrained(clap_dir, local_files_only=True).to(device).eval()
    rate = processor.feature_extractor.sampling_rate
    window = manifest["window_seconds"]
    recordings = {}
    embeddings = []
    for start in range(0, len(clips), 12):
        waveforms = []
        for clip in clips[start:start + 12]:
            song = clip["song"]
            if song not in recordings:
                raw, source_rate = sf.read(dataset / f"Code/ESongs/{song}.esh.wav", always_2d=True, dtype="float32")
                recordings[song] = resample(raw.mean(axis=1), source_rate, rate)
            begin = clip["start_s"] * rate
            waveforms.append(recordings[song][begin:begin + window * rate])
        batch = processor(audio=waveforms, sampling_rate=rate, return_tensors="pt").to(device)
        embeddings.append(torch.nn.functional.normalize(clap.get_audio_features(**batch).pooler_output))
    with np.load(cache / "targets.npz") as data:
        texts = torch.from_numpy(data["text"]).to(device)
    song_ids = torch.tensor([c["song"] for c in clips], device=device)
    times = torch.tensor([c["start_s"] for c in clips], device=device)
    _, inverse = np.unique([" ".join(c["caption"].casefold().split()) for c in clips], return_inverse=True)
    caption_ids = torch.from_numpy(inverse).to(device)
    audio = torch.cat(embeddings)
    scores = {}
    for name, selected in (("all", song_ids.unique()), ("test", torch.tensor(manifest["test_songs"], device=device))):
        indices = torch.where(torch.isin(song_ids, selected))[0]
        scores[name] = matching_scores(audio[indices], indices, texts, song_ids, times, caption_ids, window)
    scores["scope"] = "Frozen CLAP audio versus caption targets. Input stimulus is known; no EEG."
    (cache / "audio_oracle.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--clap-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--listeners", type=int, default=8)
    parser.add_argument("--windows-per-song", type=int, default=10,
                        help="Set to 0 for all complete windows after the initial trim.")
    parser.add_argument("--window-seconds", type=int, default=WINDOW)
    parser.add_argument("--hop-seconds", type=int, default=HOP)
    parser.add_argument("--first-second", type=int, default=FIRST_SECOND)
    parser.add_argument("--audio-oracle", action="store_true",
                        help="Score the actual audio against an existing cache in --out.")
    args = parser.parse_args()
    dataset = args.data_root / "raw/dataset/musin-g"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.audio_oracle:
        audit_audio_oracle(args.out, dataset, args.clap_dir, device)
        return
    if (args.listeners < 5 or min(args.window_seconds, args.hop_seconds) < 1 or args.first_second < 0
            or (args.windows_per_song != 0 and args.windows_per_song < 4)):
        parser.error("Select at least five listeners, four windows per song, and positive timing parameters")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")

    audit_file = args.data_root / "results/p7_audio_tracking_v2/timing_audit.json"
    audit_bytes = audit_file.read_bytes()
    audit = json.loads(audit_bytes)
    audited = {(r["subject"].split(":")[-1], int(r["stimulus"].split("-")[-1])): r for r in audit["records"]}
    subjects = sorted({subject for subject, _ in audited})[:args.listeners]
    songs = sorted({song for _, song in audited})
    if len(subjects) != args.listeners or songs != list(range(1, 13)):
        raise ValueError("Expected all 12 songs and the requested subset of audited listeners")
    if len({audited[s, 1]["acquisition"] for s in subjects}) != len(subjects):
        raise ValueError("Selected listeners do not have unique acquisitions")

    records, starts, targets, audio = [], {}, [], []
    for song in songs:
        path = dataset / f"Code/ESongs/{song}.esh.wav"
        wave, sr = sf.read(path, always_2d=True, dtype="float32")
        for subject in subjects:
            record = audited[subject, song]
            if (not record["full_129_channel_bit_exact"] or record["original_stimulus_event_type"] != "stm+"
                    or Path(record["audio"]).name != path.name
                    or abs(record["audio_duration_seconds"] - len(wave) / sr) > 1 / sr):
                raise ValueError(f"Unverified pairing for {subject}, song {song}")
            records.append((subject, song, record))
        mono = resample(wave.mean(axis=1), sr, SR)
        positions = list(range(args.first_second, len(wave) // sr - args.window_seconds + 1, args.hop_seconds))
        if args.windows_per_song:
            positions = positions[:args.windows_per_song]
        if len(positions) < 4:
            raise ValueError(f"Too few complete windows for song {song}")
        starts[song] = []
        for second in positions:
            segment = mono[second * SR:(second + args.window_seconds) * SR]
            starts[song].append((second, len(audio)))
            targets.append({"song": song, "start_s": second, "pulse_proxy": pulse_proxy(segment)})
            audio.append(segment)

    captions, embeddings = caption_targets(args.data_root / "models", args.clap_dir, audio, device)
    for target, caption in zip(targets, captions, strict=True):
        target["caption"] = caption
    print(f"Generated {len(targets)} audio-derived captions", flush=True)
    rows, regions = prepare_eeg(records, starts, {s: i for i, s in enumerate(subjects)}, dataset, args.out,
                                window_seconds=args.window_seconds)
    np.savez(args.out / "targets.npz", rows=rows, text=embeddings)
    audio_embeddings = audio_targets(args.clap_dir, audio, device)
    np.save(args.out / "audio.npy", audio_embeddings)
    (args.out / "audio_target.json").write_text(json.dumps({
        "clap_checkpoint": args.clap_dir.name, "shape": list(audio_embeddings.shape), "normalized": True,
        "source": "MUSIN-G stimulus windows at manifest start_s"}, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset": "MUSIN-G", "timing_audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "window_seconds": args.window_seconds, "hop_seconds": args.hop_seconds, "eeg_rate": EEG_RATE,
        "subjects": subjects, "test_subjects": subjects[-2:], "val_subjects": subjects[-3:-2],
        "val_songs": VAL_SONGS, "test_songs": TEST_SONGS, "legacy_electrodes": LEGACY_ELECTRODES,
        "region_indices": regions, "clap_checkpoint": args.clap_dir.name, "clips": targets,
        "captioner": f"LP-MusicCaps, {args.window_seconds} seconds of audio zero-padded to its 10-second input",
        "eeg_preprocessing": "128 active EGI channels, omitting the zero Cz reference. Filter 0.75–45 Hz, clip at ±200 µV, average-reference, then resample to 200 Hz.",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} EEG windows from {len(subjects)} listeners", flush=True)


if __name__ == "__main__":
    main()
