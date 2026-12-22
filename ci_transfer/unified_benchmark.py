"""Shared branches, task heads and evaluation entry point."""
import argparse
from pathlib import Path

import numpy as np
from scipy import signal

import instrument_encoding as encoding
import instrument_hybrid as hybrid
from attention_data import bandpass
from instrument_spatial import BROAD, FULL, cov_features

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'results/unified_benchmark'
TMP = BASE / 'tmp/unified'
ARMS = {'hybrid': (0, 1), 'hybrid_pioneer': (0, 1, 2)}
ALL_BRANCH_PAIRS = {
    **ARMS,
    'acoustic_pioneer': (0, 2),
    'spatial_pioneer': (1, 2),
}


def weights(margins, all_pairs=False):
    gate, scale = hybrid.fit_gate(margins.reshape(-1, 3), ALL_BRANCH_PAIRS if all_pairs else ARMS)
    for col, name in enumerate(('acoustic_only', 'spatial_only', 'pioneer_only')):
        gate[name] = np.eye(3)[col] / scale
    return gate


def spatial(raw, rate, start, duration):
    wave = signal.resample_poly(raw, 100, rate, axis=-1)
    features = []
    for band in BROAD:
        x = bandpass(wave, 100, band)
        x -= x.mean(axis=1, keepdims=True)
        x = x[..., 100*start:100*(start+duration)]
        x = x.reshape(len(x), 19, max(1, duration//10), -1).swapaxes(1, 2)
        x -= x.mean(axis=-1, keepdims=True)
        cov = x @ x.swapaxes(-1, -2)
        cov /= np.maximum(np.trace(cov, axis1=-2, axis2=-1)[..., None, None]/19, 1e-12)
        features.append(cov_features(cov, FULL, 'lateral').mean(axis=1))
    return np.concatenate(features, axis=-1).astype('f4')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('duet', 'dtu', 'musin', 'nmedt'))
    args = parser.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    encoding.OUT = OUT
    if args.task == 'duet':
        for cohort in ('CI', 'NH'):
            rows = hybrid.evaluate('lateral_multiband', 'spectral_flux_delta', cohort, True)
            encoding.write_csv(f'duet_{cohort}_predictions.csv', rows)
            encoding.write_csv(f'duet_{cohort}_group.csv', encoding.summarize(rows))
    elif args.task == 'dtu':
        from unified_dtu import run
        run()
    else:
        from unified_music import run
        run(args.task)


if __name__ == '__main__':
    main()
