"""Prepare aligned music- and speech-attention data on a common scalp montage."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from scipy import signal
import soundfile as sf

from evaluate import INSTRUMENTS, REPO, edf_arrays, montage, save_features
from fetch import ROOT, directory_entries
from mne.channels.interpolation import _make_interpolation_matrix

RATE = 25
CHANNELS = ("FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ",
            "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2")
SUBJECTS = {"NH": tuple(f"NH{i}" for i in range(1, 9)),
            "CI": tuple(f"CI{i:02}" for i in range(1, 9))}
CACHE = ROOT / "attention_25"
OUT = Path(__file__).resolve().parents[1] / "results/music_attention"


@dataclass
class Dataset:
    eeg: np.ndarray
    audio: np.ndarray
    labels: np.ndarray
    people: np.ndarray
    groups: np.ndarray
    trials: np.ndarray


@lru_cache
def scalp_map(names, destination=CHANNELS):
    positions = montage("standard_1005")
    available = np.stack([positions[c] for c in names])
    target = np.stack([positions[c] for c in destination])
    weights = _make_interpolation_matrix(available, target)
    for i, channel in enumerate(destination):
        if channel in names:
            weights[i] = 0
            weights[i, names.index(channel)] = 1
    return weights


def bandpass(samples, rate, band=(1., 8.)):
    sos = signal.butter(4, band, fs=rate, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, samples, axis=-1)


def standardize(eeg, audio, average_reference=True):
    """Scale whole epochs without labels. Preserve relative amplitude across EEG channels."""
    eeg = eeg - eeg.mean(axis=-1, keepdims=True)
    if average_reference:
        eeg = eeg - eeg.mean(axis=-2, keepdims=True)
    scale = np.maximum(np.sqrt(np.mean(eeg**2, axis=(-2, -1), keepdims=True)), 1e-8)
    audio = audio - audio.mean(axis=-1, keepdims=True)
    size = np.maximum(np.sqrt(np.mean(audio**2, axis=-1, keepdims=True)), 1e-8)
    return (eeg / scale).astype(np.float32), (audio / size).astype(np.float32)


def write_inventory():
    entries = directory_entries((ROOT / "directory.bin").read_bytes())
    rows = {}
    for entry in entries:
        if entry.is_dir():
            continue
        _, person, kind, filename = entry.filename.split("/")
        trial = int(Path(filename).stem[-2:])
        row = rows.setdefault((person, trial), {"person": person, "trial": trial,
                                               "block": (trial - 1) // 4, "half": (trial - 1) // 8})
        row[kind] = entry.filename
        row[f"{kind}_crc32"] = f"{entry.CRC:08x}"
    stems = {}
    for (person, trial), row in rows.items():
        row["label"] = INSTRUMENTS.index(Path(row["target"]).stem.split("_")[0])
        pair = tuple(sorted((row["target_crc32"], row["interferer_crc32"])))
        assert stems.setdefault(trial, pair) == pair
    assert len(set(stems.values())) == 16
    assert len({stem for pair in stems.values() for stem in pair}) == 32
    for people in SUBJECTS.values():
        labels = np.array([[rows[p, i]["label"] for i in range(1, 17)] for p in people])
        assert np.all(labels.sum(0) == 4)
        assert np.all(np.ptp(labels.reshape(8, 4, 4), axis=-1) == 0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "archive_trials.json").write_text(json.dumps(list(rows.values()), indent=2))
    return rows


def prepare_stems():
    envelope_cache = CACHE / "music_audio.npz"
    if envelope_cache.exists():
        return
    envelopes = []
    for trial in range(1, 17):
        pair = []
        for instrument in INSTRUMENTS:
            path = ROOT / "audio" / f"{instrument}_{trial:02}.wav"
            pair.append(stem_envelopes(path, seconds=120))
        envelopes.append(pair)
    save_features(envelope_cache, audio=np.array(envelopes, dtype=np.float32))


def stem_envelopes(source, seconds, tail_tolerance=.01):
    wave, rate = sf.read(source, always_2d=True)
    count = seconds * rate
    assert count - 2 <= len(wave) <= (seconds + tail_tolerance) * rate
    wave = np.pad(wave[:count], ((0, max(0, count - len(wave))), (0, 0)))
    wave = signal.resample_poly(wave.mean(axis=1), 12000, rate)
    features = []
    for edges in (None, (150, 500), (500, 1500), (1500, 4500)):
        band = wave if edges is None else bandpass(wave, 12000, edges)
        env = signal.resample_poly(np.abs(signal.hilbert(band)), 1, 12000 // RATE)
        features.append(bandpass(env, RATE)[:seconds * RATE])
    return features


def prepare_trials(rows, cohort):
    count = 0
    for person in SUBJECTS[cohort]:
        for trial in range(1, 17):
            destination = CACHE / f"{person}_{trial:02}.npz"
            if destination.exists():
                count += 1
                continue
            path = ROOT / rows[person, trial]["EEG"]
            if not path.exists():
                continue
            eeg, _, channels, triggers = edf_arrays(path)
            edges = triggers.get("TRIGGER", {}).get("first_edges_seconds", [])
            used_trigger = bool(edges and edges[0] < 1)
            ttl = edges[0] if used_trigger else 0.
            # The study reports a 50 ms wireless delay for CI. NH uses insert earphones.
            onset = round((ttl + (.05 if cohort == "CI" else 0.)) * 200)
            scalp = scalp_map(tuple(channels)) @ eeg
            filtered = bandpass(signal.resample_poly(scalp, 1, 8, axis=-1), RATE)
            t = np.arange(120 * RATE) + onset / 8
            aligned = np.stack([np.interp(t, np.arange(len(channel)), channel) for channel in filtered])
            assert aligned.shape == (19, 3000) and np.isfinite(aligned).all()
            save_features(destination, eeg=aligned.astype(np.float32), channels=channels,
                          ttl_seconds=ttl, used_trigger=used_trigger, shift_samples=onset / 8)
            count += 1
            print(f"Aligned {person} trial {trial:02} ({ttl:.4f} s TTL)", flush=True)
    return count


def load_music(cohort, subjects=None):
    rows = {(r["person"], r["trial"]): r for r in json.loads((OUT / "archive_trials.json").read_text())}
    with np.load(CACHE / "music_audio.npz") as data:
        envelopes = data["audio"]
    people, trials, labels, eeg, audio = [], [], [], [], []
    for person in SUBJECTS[cohort] if subjects is None else subjects:
        for trial in range(1, 17):
            path = CACHE / f"{person}_{trial:02}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            people.append(person)
            trials.append(trial - 1)
            labels.append(rows[person, trial]["label"])
            with np.load(path) as data:
                eeg.append(data["eeg"])
            audio.append(envelopes[trial - 1])
    x, y = standardize(np.stack(eeg), np.stack(audio))
    return Dataset(x, y, np.array(labels), np.array(people), np.array(trials), np.array(trials))


def load_dtu():
    root = REPO / "results/p16_dtu_tracking/data"
    manifest = json.loads((root / "manifest.json").read_text())
    assert tuple(s.upper() for s in manifest["channels"]) == CHANNELS
    meta = json.loads((root / "metadata.json").read_text())
    eeg = np.load(root / "eeg_25.npy")
    attended = np.load(root / "envelope_25.npy")
    other = np.load(root / "unattended_25.npy")
    audio = np.stack([attended, other], axis=1)[:, :, None, :]
    x, y = standardize(bandpass(eeg, RATE), bandpass(audio, RATE))
    subjects = np.array([r["subject"] for r in meta])
    groups = np.array([r["component"] for r in meta])
    trials = np.array([r["trial"] for r in meta])
    return Dataset(x, y, np.zeros(len(meta), dtype=int), subjects, groups, trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=SUBJECTS, nargs="+", required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    rows = write_inventory()
    prepare_stems()
    for cohort in args.cohort:
        while prepare_trials(rows, cohort) < 128 and args.wait:
            time.sleep(45)


if __name__ == "__main__":
    main()
