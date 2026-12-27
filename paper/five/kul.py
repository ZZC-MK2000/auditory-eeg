"""KUL v2.0 (Zenodo 4004271). Eight non-repetition trials, ordered left/right.

Use the archived release time bases for EEG and dry stimuli; alignment is
approximate, not sample-exact. See REPRODUCE.md for the v2.1 timing update.
"""

import sys, json, hashlib, os
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
import pandas as pd, soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ci_transfer"))
from instrument_attacks import attacks
from attention_data import CHANNELS, bandpass
from instrument_spatial import BROAD
from probe_native_spatial import covariance_features
from p0_features import covariances, tracking

TMP = ROOT / "tmp/five"
SOURCE = Path(os.environ.get("KUL_EEG", "raw/KUL/official_4004271"))
AUDIO = Path(os.environ.get("KUL_AUDIO", "raw/KUL/audio_8k"))
MD5 = (
    "81a4ea96dc63f6acffb16405e071f27e",
    "69df6e89c29f5efd44c92bbc51a98359",
    "2fb8067dc26a5420377be480fdb80dc5",
    "dfe3268d21838ad7d773aa4558439a1e",
    "025953727a5b07797263210c34589700",
    "da7f4321266a5cf85067a04568e01f16",
    "0ae742f02b154897fd44a133e0aff30c",
    "bc926d599ce90f2e38d71b7a4bf72076",
    "f12716937c3d53bbdcedb1364018b2f7",
    "fffc929b1f71a9feb0aabc85504cd990",
    "cbe8aaf6e7075f07746e644f5adefedb",
    "d76e8526d83cb7f15420dd670957e0e2",
    "9c277eceb8070f58c8c4655918eb3beb",
    "7767b3cc8ee58f55abc4f30fd0bf2214",
    "d2d70041bd6317416e1c5266426e08d4",
    "8b244536d002ab35b72f5ed6664946f0",
)


def read_subject(j):
    name = f"S{j}"
    path = SOURCE / (name + ".mat")
    if not path.exists():
        path = path.with_suffix(".mat.download")
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == MD5[j - 1]
    trials = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["trials"])["trials"]
    trials = sorted([t for t in trials if t.repetition == 0], key=lambda r: r.TrialID)
    assert len(trials) == 8
    rows = []
    waves = []
    for t in trials:
        assert t.FileHeader.SampleRate == 128 and t.subject.lower() == name.lower()
        assert np.array_equal(t.RawData.Channels, np.arange(1, 65))
        ch = [c.Label.upper() for c in t.FileHeader.Channels]
        if waves:
            assert names == ch
        names = ch
        y = {"L": 0, "R": 1}[t.attended_ear.upper()]
        pair = [s.lower().replace("_hrtf", "_dry") for s in t.stimuli]
        assert pair[y] == f"part{t.part}_track{t.attended_track}_dry.wav"
        rows.append((name, t.TrialID, t.part, t.experiment, t.condition, *pair, y, t.attended_track))
        x = t.RawData.EegData[2 * 128 : 362 * 128, :64].reshape(72, 640, 64).transpose(0, 2, 1)
        waves.append(x.astype("f4"))
    assert sum(r[-2] for r in rows) == 4
    return rows, np.concatenate(waves), names


def prepare():
    TMP.mkdir(exist_ok=True, parents=True)
    bank = {}
    if not list(AUDIO.glob("part*_dry.wav")):
        with np.load(ROOT/"protocol/kul_flux.npz") as archive:
            bank = dict(archive)
    for path in sorted(AUDIO.glob("part*_dry.wav")):
        assert sf.info(path).duration >= 367
        bank[path.name] = attacks(path, None)[4:, : 367 * 25]
    assert len(bank) == 8
    allrows = []
    values = []
    for j in range(1, 17):
        rows, raw, names = read_subject(j)
        if allrows:
            assert names == channels
        channels = names
        allrows += rows
        np.save(TMP / f"kul_raw{j}.npy", raw)
        x = resample_poly(raw[:, [names.index(k) for k in CHANNELS]], 25, 32, axis=-1)
        x -= x.mean(1, keepdims=True)
        lateral, full = covariances(x)
        flux = np.stack([[bank[r[5]], bank[r[6]]] for r in rows])
        trial = np.arange(len(x)) // 72
        slot = np.arange(len(x)) % 72

        def timing(shift):
            return tracking(x, trial, slot, shift, flux).astype("f4")

        t = timing(0)
        plus = timing(5)
        ids = slot >= 63
        minus = tracking(x[ids], trial[ids], slot[ids], -5, flux).astype("f4")
        values.append(
            dict(
                raw=x,
                space=lateral,
                full=full,
                timing=t,
                plus=plus,
                minus=minus,
                label=np.repeat([r[-2] for r in rows], 72),
                slot=slot,
                trial=trial,
                person=np.repeat(f"S{j}", len(x)),
            )
        )
        print("EEG", j, flush=True)
    pd.DataFrame(
        allrows,
        columns="person trial_id part experiment condition left right label attended_track".split(),
    ).to_csv(HERE / "kul_trials.csv", index=False)
    (HERE / "kul_sources.json").write_text(
        json.dumps(
            dict(
                eeg_md5=MD5,
                channels=channels,
                flux_sha256={k: hashlib.sha256(bank[k].tobytes()).hexdigest() for k in bank},
            ),
            indent=2,
        )
    )
    np.savez(TMP / "kul.npz", **{k: np.concatenate([v[k] for v in values]) for k in values[0]})
    for j in range(1, 17):
        x = np.load(TMP / f"kul_raw{j}.npy").astype(float)
        x -= x.mean(1, keepdims=True)
        blocks = []
        for b in BROAD:
            v = bandpass(x, 128, b)
            v -= v.mean(-1, keepdims=True)
            blocks.append(covariance_features(v @ v.transpose(0, 2, 1)))
        np.save(TMP / f"kul_full{j}.npy", np.column_stack(blocks))
        print("C64", j, flush=True)


if __name__ == "__main__":
    prepare()
