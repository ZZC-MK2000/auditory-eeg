"""Keep broadband scalp EEG for instrument-attention models."""
import argparse
import json

import numpy as np
from scipy import signal

from attention_data import CACHE, CHANNELS, OUT, SUBJECTS, bandpass, scalp_map
from evaluate import edf_arrays, save_features
from fetch import ROOT

WAVE_RATE = 100
WAVE_CACHE = CACHE.parent / "instrument_wave_100"


def build(cohort, archive=None):
    WAVE_CACHE.mkdir(parents=True, exist_ok=True)
    archive = archive or {(x["person"], x["trial"]): x for x in json.loads((OUT / "archive_trials.json").read_text())}
    for person in SUBJECTS[cohort]:
        for trial in range(1, 17):
            name = f"{person}_{trial:02}.npz"
            destination = WAVE_CACHE / name
            if destination.is_file():
                continue
            path = ROOT / archive[person, trial]["EEG"]
            eeg, _, labels, _ = edf_arrays(path)
            with np.load(CACHE / name) as reference:
                offset = float(reference["shift_samples"]) * WAVE_RATE / 25
            scalp = scalp_map(tuple(labels)) @ eeg
            scalp = bandpass(signal.resample_poly(scalp, 1, 2, axis=-1), WAVE_RATE, band=(.5, 45))
            idx = np.arange(120 * WAVE_RATE) + offset
            scalp = np.asarray([np.interp(idx, np.arange(len(channel)), channel) for channel in scalp])
            assert scalp.shape == (len(CHANNELS), 120 * WAVE_RATE) and np.isfinite(scalp).all()
            save_features(destination, eeg=scalp.astype(np.float32), offset_samples=offset)
        print(f"Prepared 100 Hz scalp EEG for {person}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=SUBJECTS, nargs="+", default=list(SUBJECTS))
    options = parser.parse_args()
    for cohort in options.cohort:
        build(cohort)
