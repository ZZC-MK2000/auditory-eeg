"""Build reproducible rhythm and timbre targets from NMED-T or MUSIN-G stimulus audio."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from prepare_music_caption_alignment import SR, resample


FEATURES = ("dense_onsets", "bright_timbre", "bass_heavy", "wide_dynamics")


def signal_features(waveform):
    frame = SR // 50
    count = len(waveform) // frame
    rms = np.sqrt(np.mean(waveform[:count * frame].reshape(count, frame) ** 2, axis=1))
    log_rms = np.log(rms + 1e-5)
    onset_density = float((np.diff(log_rms) > 0.12).mean())
    spectrum = np.abs(np.fft.rfft(waveform)) ** 2
    frequencies = np.fft.rfftfreq(len(waveform), 1 / SR)
    brightness = float((spectrum * frequencies).sum() / (spectrum.sum() + 1e-12))
    bass_heavy = float(spectrum[frequencies < 200].sum() / (spectrum.sum() + 1e-12))
    dynamics = float(rms.std() / (rms.mean() + 1e-8))
    return np.array([onset_density, brightness, bass_heavy, dynamics], dtype=np.float32)


def musin_bpm(path):
    values = {}
    current = None
    blocks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*(\d+)\s+", line)
        if match is not None:
            current = int(match.group(1))
            blocks.append((current, [line[match.end():]]))
        elif current is not None:
            blocks[-1][1].append(line)
    for song, lines in blocks:
        text = " ".join(lines)
        match = re.search(r"(\d+)\s+(\d+)\s+\d+:\d+-\d+:\d+", text)
        if match is not None:
            values[song] = float(match.group(2))
            continue
        numbers = re.findall(r"\d+(?:\.\d+)?", re.sub(r"\d+:\d+-\d+:\d+", "", text))
        if len(numbers) >= 2:
            values[song] = float(numbers[-1])
    if set(values) != set(range(1, 13)) - {4}:
        raise ValueError(f"Incomplete MUSIN-G tempo metadata: {values}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    dataset = manifest["dataset"]
    songs = sorted({clip["song"] for clip in manifest["clips"]})
    window = int(manifest["window_seconds"])
    if dataset == "NMED-T":
        mapping = json.loads((args.data_root / "raw/dataset/NMED-T/song_mapping.json").read_text(encoding="utf-8"))
        paths = {song: args.data_root / "raw/dataset/NMED-T/Music" / mapping[str(song - 21)]["file"] for song in songs}
        bpm_by_song = {song: float(mapping[str(song - 21)]["target_bpm"]) for song in songs}
    elif dataset == "MUSIN-G":
        paths = {song: args.data_root / f"raw/dataset/musin-g/Code/ESongs/{song}.esh.wav" for song in songs}
        bpm_by_song = musin_bpm(args.data_root / "raw/dataset/musin-g/stimuli/Song_Description")
        if 4 not in bpm_by_song:
            waveform, rate = sf.read(paths[4], dtype="float32", always_2d=True)
            mono = resample(waveform.mean(axis=1), rate, SR)
            frame = SR // 50
            count = len(mono) // frame
            rms = np.sqrt(np.mean(mono[:count * frame].reshape(count, frame) ** 2, axis=1))
            onset = np.maximum(np.diff(np.log(rms + 1e-4), prepend=np.log(rms[0] + 1e-4)), 0)
            onset -= onset.mean()
            correlation = np.correlate(onset, onset, mode="full")[count - 1:]
            lags = np.arange(15, 51)
            bpm_by_song[4] = float(60 * 50 / lags[np.argmax(correlation[lags])])
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    clip_values = np.empty((len(manifest["clips"]), len(FEATURES)), dtype=np.float32)
    song_values = []
    bpm = []
    for song in songs:
        waveform, rate = sf.read(paths[song], dtype="float32", always_2d=True)
        mono = resample(waveform.mean(axis=1), rate, SR)
        indices = [index for index, clip in enumerate(manifest["clips"]) if clip["song"] == song]
        for index in indices:
            start = manifest["clips"][index]["start_s"]
            clip_values[index] = signal_features(mono[start * SR:(start + window) * SR])
        song_values.append(np.median(clip_values[indices], axis=0))
        bpm.append(bpm_by_song[song])
    song_values = np.stack(song_values)
    thresholds = np.median(song_values, axis=0)
    scales = song_values.std(axis=0).clip(1e-6)
    signal_labels = song_values >= thresholds
    fast_tempo = np.asarray(bpm) >= 100
    names = list(FEATURES) + ["fast_tempo"]
    song_labels = np.column_stack((signal_labels, fast_tempo)).astype(np.int8)
    song_index = {song: index for index, song in enumerate(songs)}
    clip_labels = np.stack([song_labels[song_index[clip["song"]]] for clip in manifest["clips"]])
    margins = np.column_stack(((song_values - thresholds) / scales, (np.asarray(bpm) - 100) / 25))
    np.savez(args.out, labels=clip_labels, song_labels=song_labels, names=np.asarray(names),
             song=np.asarray(songs), clip_values=clip_values, song_values=song_values,
             thresholds=thresholds, margins=margins, pulse_proxy=np.asarray([clip["pulse_proxy"] for clip in manifest["clips"]]))
    rows = []
    for index, song in enumerate(songs):
        rows.append({"song": song, "bpm": bpm[index], "values": dict(zip(FEATURES, song_values[index].tolist(), strict=True)),
                     "labels": dict(zip(names, song_labels[index].astype(bool).tolist(), strict=True))})
    args.out.with_suffix(".json").write_text(json.dumps({
        "definitions": {
            "dense_onsets": "Fraction of 20 ms RMS increases greater than 0.12 log units.",
            "bright_timbre": "Power-weighted spectral centroid in Hz.",
            "bass_heavy": "Fraction of spectral power below 200 Hz.",
            "wide_dynamics": "Coefficient of variation of 20 ms RMS.",
            "fast_tempo": f"{dataset} BPM >= 100; MUSIN-G song 4 uses onset autocorrelation because metadata is missing.",
        },
        "thresholds": dict(zip(FEATURES, thresholds.tolist(), strict=True)),
        "songs": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
