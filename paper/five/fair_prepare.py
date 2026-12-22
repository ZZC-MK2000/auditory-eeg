"""Corrected physical clocks and immutable inputs for fair experiments A/B."""

import sys, json, hashlib, os
from pathlib import Path
import numpy as np
from report import D

ROOT = D.parents[1]
sys.path.insert(0, str(ROOT / "code/auditory_encoder"))
from nmed_timing import audio_onsets

WORK = ROOT / "tmp/fair_ab"
OUT = D / "fair_ab"


def prepare():
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    base = Path(os.environ["NMED_SONGS"])
    records, audit = audio_onsets(base)
    old = ROOT / "tmp/music_caption/nmedt"
    m = json.loads((old / "manifest.json").read_text(encoding="utf8"))
    rows = np.load(old / "targets.npz")["rows"]
    clips = m["clips"]
    assert len(rows) == 9600
    dest = WORK / "eeg82_200.npy"
    x = np.lib.format.open_memmap(dest, mode="w+", dtype="f4", shape=(9600, 82, 1000))
    native = np.lib.format.open_memmap(
        WORK / "eeg128_125.npy", mode="w+", dtype="f4", shape=(9600, 128, 625)
    )
    sessions = {}
    labels = []
    for i, (p, c) in enumerate(rows):
        who = m["subjects"][p]
        clip = clips[c]
        song = clip["song"]
        sec = clip["start_s"]
        session, onset = records[who, song]
        if session not in sessions:
            sessions[session] = np.load(
                ROOT / "tmp/nmedt200"
                / (session + ".npy"),
                mmap_mode="r",
            )
        b = round(onset * 200) + sec * 200
        a = np.asarray(sessions[session][:, b : b + 1000])
        x[i] = a - a.mean(0, keepdims=True)
        raw = np.load(ROOT / f"tmp/five/nmed128/{int(who)}_{song}_1.npy", mmap_mode="r")
        native[i] = raw[:, sec * 125 : sec * 125 + 625]
        labels.append(
            dict(
                row=i,
                person=who,
                truth=song - 21,
                slot=(sec - 15) // 5,
                start_s=sec,
                session=session,
                onset_sample=round(onset * 1000),
            )
        )
    x.flush()
    native.flush()
    import pandas as pd

    pd.DataFrame(labels).to_csv(OUT / "nmed_windows.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "nmed_onsets.csv", index=False)
    info = dict(
        version=1,
        convention="First D128 timing click minus 1000 samples at 1000 Hz",
        source_timing_sha256=hashlib.sha256(json.dumps(audit,sort_keys=True).encode()).hexdigest(),
        windows=9600,
        people=20,
        seconds=5,
        rate_native=125,
        channels_native=128,
        legacy_rate=200,
        legacy_channels=82,
        input_hashes={
            p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
            for p in [dest, WORK / "eeg128_125.npy"]
        },
    )
    (OUT / "inputs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    assert np.isfinite(native).all() and np.isfinite(x).all()
    print(info, flush=True)


if __name__ == "__main__":
    prepare()
