"""Build a 5-second, nonoverlapping trial cache from NMED-T's 200 Hz recordings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from prepare_music_caption_alignment import (
    EEG_RATE, LEGACY_ELECTRODES, SR, audio_targets, caption_targets, pulse_proxy, resample,
)


WINDOW = 5
FIRST_SECOND = 15


def electrode_groups(metadata):
    order = metadata["order"]
    groups = {name: [] for name in ("frontal", "central", "temporal", "parietal", "occipital")}
    for index, name in enumerate(order):
        label = metadata["mapping"][name]["name"].upper()
        if label.startswith(("FT", "TP", "T", "A1", "A2", "M")) or label in {"P7", "P8", "P9", "P10"}:
            group = "temporal"
        elif label.startswith(("PO", "O", "I")):
            group = "occipital"
        elif label.startswith(("CP", "P")):
            group = "parietal"
        elif label.startswith(("FC", "C")):
            group = "central"
        elif label.startswith(("FP", "AF", "F")):
            group = "frontal"
        else:
            raise ValueError(f"Unmapped electrode label: {label}")
        groups[group].append(index)
    if min(map(len, groups.values())) < 4:
        raise ValueError("Too few electrodes in a region for the regional CSP")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--clap-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows-per-trial", type=int, default=12)
    parser.add_argument("--audio-only", action="store_true",
                        help="Add frozen CLAP audio targets to an existing cache without rebuilding EEG")
    args = parser.parse_args()
    if args.windows_per_trial < 1:
        parser.error("Request at least one full window per playback")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.audio_only:
        manifest = json.loads((args.out / "manifest.json").read_text(encoding="utf-8"))
        mapping = json.loads((args.data_root / "raw/dataset/NMED-T/song_mapping.json").read_text(encoding="utf-8"))
        waveforms = []
        recordings = {}
        for clip in manifest["clips"]:
            song = clip["song"]
            if song not in recordings:
                filename = mapping[str(song - 21)]["file"]
                waveform, source_rate = sf.read(args.data_root / "raw/dataset/NMED-T/Music" / filename,
                                                dtype="float32", always_2d=True)
                recordings[song] = resample(waveform.mean(axis=1), source_rate, SR)
            start = clip["start_s"]
            waveforms.append(recordings[song][start * SR:(start + WINDOW) * SR])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        embeddings = audio_targets(args.clap_dir, waveforms, device)
        np.save(args.out / "audio.npy", embeddings)
        metadata = {"clap_checkpoint": args.clap_dir.name, "shape": list(embeddings.shape),
                    "normalized": True, "source": "Reference MP3 windows at manifest start_s"}
        (args.out / "audio_target.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Prepared {len(embeddings)} frozen CLAP audio targets", flush=True)
        return
    if any(args.out.iterdir()):
        parser.error("--out must be empty")

    dataset = args.data_root / "raw/dataset/NMED-T"
    mainv2 = args.data_root / "workspace/mainv2"
    timing_bytes = (dataset / "_din_events.json").read_bytes()
    timing = json.loads(timing_bytes)
    electrodes = json.loads((mainv2 / "results/nmedt_egi_to_1020.json").read_bytes())
    groups = electrode_groups(electrodes)
    order = electrodes["order"]
    if len(order) != 82 or len(set(order)) != len(order):
        raise ValueError("Expected the 82 unique EGI electrodes of the 200 Hz cache")
    legacy = [order.index(f"E{electrode}") + 1 for electrode in LEGACY_ELECTRODES]
    songs = range(21, 31)
    subjects = sorted({key.split("_")[0] for key in timing})
    subject_index = {subject: index for index, subject in enumerate(subjects)}
    mapping = json.loads((dataset / "song_mapping.json").read_text(encoding="utf-8"))
    positions = range(FIRST_SECOND, FIRST_SECOND + args.windows_per_trial * WINDOW, WINDOW)
    clips, waveforms, clip_ids = [], [], {}
    for song in songs:
        filename = mapping[str(song - 21)]["file"]
        waveform, source_rate = sf.read(dataset / "Music" / filename, dtype="float32", always_2d=True)
        mono = resample(waveform.mean(axis=1), source_rate, SR)
        for start in positions:
            segment = mono[start * SR:(start + WINDOW) * SR]
            if len(segment) != WINDOW * SR:
                raise ValueError(f"Window exceeds the song copy: {filename} at {start}s")
            clip_ids[song, start] = len(clips)
            waveforms.append(segment)
            clips.append({"song": song, "start_s": start, "pulse_proxy": pulse_proxy(segment)})

    records = {}
    for session, entry in sorted(timing.items()):
        subject = session.split("_")[0]
        for event in entry["stimulus_triggers"]:
            song = event["trigger"]
            if song not in songs:
                continue
            key = subject, song
            if key in records:
                raise ValueError(f"More than one playback for {key}")
            records[key] = (session, event["t_sec"])
    if set(records) != {(subject, song) for subject in subjects for song in songs}:
        raise ValueError("Incomplete NMED-T playback panel")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    captions, text = caption_targets(args.data_root / "models", args.clap_dir, waveforms, device)
    for clip, caption in zip(clips, captions, strict=True):
        clip["caption"] = caption
    samples = WINDOW * EEG_RATE
    eeg = np.lib.format.open_memmap(args.out / "eeg.npy", mode="w+", dtype=np.float32,
                                    shape=(len(records) * len(positions), len(order), samples))
    rows = []
    sessions = {}
    for (subject, song), (session, onset) in sorted(records.items()):
        if session not in sessions:
            signal = np.load(mainv2 / "data/nmedt200" / f"{session}.npy", mmap_mode="r")
            if signal.shape[0] != len(order):
                raise ValueError(f"Channel order mismatch in {session}")
            sessions[session] = signal
        for start in positions:
            begin = round(onset * EEG_RATE) + start * EEG_RATE
            signal = np.asarray(sessions[session][:, begin:begin + samples], dtype=np.float32)
            if signal.shape != eeg.shape[1:] or not np.isfinite(signal).all():
                raise ValueError(f"Invalid EEG window {session}, song {song}, start {start}")
            # The 200 Hz cache has already been filtered and clipped. Re-reference per sample.
            eeg[len(rows)] = signal - signal.mean(axis=0, keepdims=True)
            rows.append((subject_index[subject], clip_ids[song, start]))
    eeg.flush()
    np.savez(args.out / "targets.npz", rows=np.asarray(rows, dtype=np.int64), text=text)
    manifest = {"dataset": "NMED-T", "timing_sha256": hashlib.sha256(timing_bytes).hexdigest(),
                "window_seconds": WINDOW, "hop_seconds": WINDOW, "eeg_rate": EEG_RATE,
                "subjects": subjects, "region_indices": groups, "legacy_electrodes": legacy,
                "electrode_order": order, "clap_checkpoint": args.clap_dir.name, "clips": clips,
                "timing": "Dataset song triggers; reference MP3 copies provide caption supervision.",
                "eeg_preprocessing": "Existing 0.3–50 Hz then 200 Hz and ±300 µV cache; average reference applied here."}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"Prepared {len(rows)} disjoint EEG windows from {len(records)} playbacks", flush=True)


if __name__ == "__main__":
    main()
