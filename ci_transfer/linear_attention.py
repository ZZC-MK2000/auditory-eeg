"""Lagged stimulus reconstruction, CCA, and forward TRF for two candidate streams."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, solve, svd

from attention_data import RATE

LAGS = (0, 1, 2, 3, 4, 6, 8, 10)
SHIFT = 5 * RATE


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def correlations(a, b):
    a, b = center(a), center(b)
    numerator = (a * b).sum(axis=-2)
    denominator = np.sqrt((a**2).sum(axis=-2) * (b**2).sum(axis=-2))
    return numerator / np.maximum(denominator, 1e-10)


def regularize(cov, alpha):
    return cov + (alpha * np.trace(cov) / len(cov) + 1e-8) * np.eye(len(cov))


def inv_sqrt(cov):
    values, vectors = eigh(cov)
    return (vectors / np.sqrt(values)) @ vectors.T


def time_indices(samples):
    seconds = samples // RATE
    starts = range(0, seconds, 60)
    ends = [min(start + 52, seconds - 7) for start in starts]
    return np.stack([np.arange((start + 2) * RATE, end * RATE)
                     for start, end in zip(starts, ends, strict=True)])


@dataclass
class Moments:
    xx: np.ndarray
    xy: np.ndarray
    yy: np.ndarray

    def average(self, indices):
        return tuple(array[indices].mean(axis=0, dtype=np.float64)
                     for array in (self.xx, self.xy, self.yy))


class LinearTask:
    def __init__(self, data, bands=1, lags=LAGS, forward=False, contrast=False, moments=True, times=None):
        self.data = data
        self.times = time_indices(data.eeg.shape[-1]) if times is None else times
        self.audio = data.audio[:, :, :bands]
        self.lags = np.asarray(lags)
        self.forward = forward
        self.contrast = contrast
        self.moments = self.compute_moments() if moments else None

    def design(self, row, shift=0):
        if self.forward:
            t = self.times[:, :, None] - self.lags
            stimulus = self.audio[row][:, :, t + shift]
            # Two candidates, followed by minute, time, lag, band.
            pair = stimulus.transpose(0, 2, 3, 4, 1).reshape(2, *self.times.shape, -1)
            eeg = self.data.eeg[row][:, self.times].transpose(1, 2, 0)
        else:
            t = self.times[:, :, None] + self.lags
            eeg = self.data.eeg[row][:, t].transpose(1, 2, 3, 0).reshape(*self.times.shape, -1)
            pair = self.audio[row][:, :, self.times + shift].transpose(0, 2, 3, 1)
        return eeg, pair

    def compute_moments(self):
        xx, xy, yy = [], [], []
        for row, label in enumerate(self.data.labels):
            eeg, pair = self.design(row)
            if self.forward:
                x = np.concatenate((pair[label], pair[1 - label]), axis=-1)
                y = eeg
            else:
                x, y = eeg, pair[label]
                if self.contrast:
                    y = y - pair[1 - label]
            x = center(x).reshape(-1, x.shape[-1])
            y = center(y).reshape(-1, y.shape[-1])
            n = len(x)
            xx.append(x.T @ x / n)
            xy.append(x.T @ y / n)
            yy.append(y.T @ y / n)
        return Moments(np.asarray(xx), np.asarray(xy), np.asarray(yy))

    def score(self, indices, model, shift=0, swap=False):
        model_type, weights, audio_weights = model
        decisions = []
        for row in indices:
            eeg, pair = self.design(row, shift)
            if swap:
                pair = pair[::-1]
            if model_type == "trf":
                both = np.concatenate((pair, pair[::-1]), axis=-1)
                estimated = both @ weights
                value = correlations(estimated, eeg).mean(-1)
            elif model_type == "cca":
                value = correlations(eeg @ weights, pair @ audio_weights).mean(-1)
            else:
                value = correlations(eeg @ weights, pair).mean(-1)
            decisions.append(value.T)
        return np.stack(decisions)


def fit(model, covariances, alpha=.1, components=2):
    xx, xy, yy = covariances
    xx = regularize(xx, alpha)
    if model != "cca":
        return model, solve(xx, xy, assume_a="pos"), None
    yy = regularize(yy, alpha)
    wx, wy = inv_sqrt(xx), inv_sqrt(yy)
    u, _, vh = svd(wx @ xy @ wy, full_matrices=False)
    return model, wx @ u[:, :components], wy @ vh.T[:, :components]


def blend(source, personal, weight=.5):
    if personal is None:
        return source
    if source is None:
        return personal
    return tuple(weight * a + (1 - weight) * b for a, b in zip(source, personal, strict=True))


def summarize_decisions(scores, labels):
    target = np.take_along_axis(scores, labels[:, None, None], axis=-1)[..., 0]
    other = np.take_along_axis(scores, (1 - labels)[:, None, None], axis=-1)[..., 0]
    margin = target - other
    correct = (margin > 0).astype(float) + .5 * (margin == 0)
    return correct, margin
