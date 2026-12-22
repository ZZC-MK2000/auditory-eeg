"""Model instrument attention using actual spectral attacks extracted from the stems."""
import argparse

import numpy as np
from scipy import signal
import soundfile as sf

from attention_data import RATE, SUBJECTS, bandpass, load_music
from attention_experiment import eligible_ci, music_group
from evaluate import INSTRUMENTS, save_features
from fetch import ROOT
from instrument_encoding import AttentionHypotheses, Structure, blend, emit, summarize, write_csv
from instrument_spatial import calibration_draws

AUDIO_CACHE = ROOT / "instrument_wave_100" / "attack_features.npz"
BANDS = ((80, 300), (300, 900), (900, 2400), (2400, 5200))


def attacks(path, duration=120):
    rate = 12000
    wave, original = sf.read(path, always_2d=True)
    wave = signal.resample_poly(wave.mean(axis=1), rate, original)
    # A centered short-time spectrum at exactly the EEG stimulus feature rate.
    f, seconds, stft = signal.stft(wave, fs=rate, nperseg=960, noverlap=480)
    length = duration * RATE if duration is not None else int(len(wave) * RATE / rate)
    assert np.allclose(seconds[:length], np.arange(length) / RATE)
    power = np.abs(stft[:, :length]) ** 2
    envs, rising = [], []
    for left, right in BANDS:
        sub = power[(f >= left) & (f < right)]
        compressed = np.maximum(sub, 1e-7 * np.max(sub)) ** .25
        envs.append(np.sqrt(np.mean(sub, axis=0)) ** .60)
        change = compressed - np.roll(compressed, 2, axis=-1)
        change[:, :2] = 0
        rising.append(np.maximum(change, 0).mean(axis=0))
    features = bandpass(np.asarray(envs + rising), RATE, (1, 8))
    rectified = np.maximum(features[4:], 0)
    features = np.concatenate((features[:4], rectified), axis=0)
    features -= features.mean(axis=-1, keepdims=True)
    return features / np.maximum(np.sqrt(np.mean(features**2, axis=-1, keepdims=True)), 1e-8)


def prepare():
    if not AUDIO_CACHE.is_file():
        features = [[attacks(ROOT / "audio" / f"{name}_{trial:02}.wav") for name in INSTRUMENTS]
                    for trial in range(1, 17)]
        save_features(AUDIO_CACHE, features=np.array(features, dtype=np.float32))
    with np.load(AUDIO_CACHE) as archive:
        return archive["features"]


def evaluate(cohorts, variant, options):
    stem = prepare()
    columns = {"envelope": slice(0, 4), "flux": slice(4, 8), "both": slice(None)}[variant]
    structure = Structure(bands=4 if variant != "both" else 8, instrument=True,
                          precision=not options.unweighted)
    band = (1, 4) if options.delta else (2, 8)
    tasks = {}
    for cohort in set(cohorts) | {"NH"}:
        data = load_music(cohort)
        data.eeg = bandpass(data.eeg, RATE, band).astype(np.float32)
        tasks[cohort] = AttentionHypotheses(data, structure, acoustic=stem[data.trials, :, columns])
    rows, donors = [], {}
    for cohort in cohorts:
        task = tasks[cohort]
        data = task.data
        for person in SUBJECTS[cohort]:
            own = np.flatnonzero(data.people == person)
            for fold in range(4):
                held = own[music_group(data.trials[own]) == fold]
                for donor, source in tasks.items():
                    if cohort == "NH" and donor == "CI":
                        continue
                    key = (donor, person if cohort == donor else None, fold)
                    if key not in donors:
                        train = np.flatnonzero((source.data.people != person) & (music_group(source.data.trials) != fold))
                        donors[key] = source.moments(train)
                    prior = donors[key]
                    fields = dict(cohort=cohort, donor=donor, variant=variant, fold=fold)
                    rows.extend(emit(task, task.fit(prior), held, **fields, minutes=0,
                                     direction="both", draw="none", calibration=""))
                    for half, direction in enumerate(("forward", "reverse")):
                        test = held[data.trials[held] // 8 != half]
                        choices = eligible_ci(own, data, half, fold, True)
                        for budget in (4, 8):
                            for draw, local in calibration_draws(choices, budget // 4, True):
                                assert set(data.labels[local]) == {0, 1} and fold not in music_group(data.trials[local])
                                model = task.fit(blend(prior, task.moments(local), fraction=.30))
                                calibration = " ".join(map(str, data.trials[local] + 1))
                                rows.extend(emit(task, model, test, **fields, minutes=budget, direction=direction,
                                                 draw=draw, calibration=calibration))
            print(f"Spectral attacks {variant} · {cohort} · {person}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs="+", choices=SUBJECTS, default=list(SUBJECTS))
    parser.add_argument("--variant", choices=("flux", "envelope", "both"), default="flux")
    parser.add_argument("--delta", action="store_true")
    parser.add_argument("--unweighted", action="store_true")
    args = parser.parse_args()
    rows = evaluate(args.cohort, args.variant, args)
    name = f"attacks_{args.variant}" + ("_delta" if args.delta else "") + ("_unweighted" if args.unweighted else "")
    write_csv(f"{name}_predictions.csv", rows)
    write_csv(f"{name}_group.csv", summarize(rows))


if __name__ == "__main__":
    main()
