"""Compare candidate attention hypotheses with stimulus-conditioned forward models."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from attention_data import SUBJECTS, load_music
from attention_experiment import eligible_ci, music_group
from linear_attention import SHIFT, center, time_indices
from summarize_attention import group_rows, mean_interval

OUT = Path(__file__).resolve().parents[1] / "results/instrument_decoder"
LAGS = np.array((0, 1, 2, 3, 4, 5, 7, 9, 11))


@dataclass(frozen=True)
class Structure:
    bands: int = 1
    onset: bool = False
    instrument: bool = False
    routing: bool = False
    precision: bool = True


STRUCTURES = {
    "shared": Structure(),
    "instrument": Structure(instrument=True),
    "instrument_unweighted": Structure(instrument=True, precision=False),
    "routing": Structure(instrument=True, routing=True),
    "onsets": Structure(bands=4, onset=True, instrument=True),
}


def covariances(x, y):
    n = x.shape[0]
    return x.T @ x / n, x.T @ y / n, y.T @ y / n


class AttentionHypotheses:
    """Separate common acoustic response from the response that changes with attention."""

    def __init__(self, data, structure, acoustic=None, times=None, shift=SHIFT):
        self.data = data
        self.structure = structure
        self.time = time_indices(data.eeg.shape[-1]) if times is None else times
        audio = (data.audio if acoustic is None else acoustic)[:, :, :structure.bands]
        if structure.onset:
            onset = np.maximum(np.diff(audio, axis=-1, prepend=audio[..., :1]), 0)
            onset -= onset.mean(axis=-1, keepdims=True)
            onset /= np.maximum(np.sqrt((onset**2).mean(axis=-1, keepdims=True)), 1e-5)
            audio = np.concatenate((audio, onset), axis=2)
        self.audio = audio
        self.eeg = center(data.eeg[:, :, self.time].transpose(0, 2, 3, 1))
        self.designs = {offset: self.build(offset) for offset in (0, shift)}
        commons, differences = self.designs[0]
        self.n_common = commons.shape[-1]
        cov = []
        for c, d, y, label in zip(commons, differences, self.eeg, data.labels, strict=True):
            x = np.concatenate((c, (2 * label - 1) * d), axis=-1)
            cov.append(covariances(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])))
        self.xx, self.xy, self.yy = map(np.stack, zip(*cov, strict=True))

    def build(self, shift):
        t = (self.time[..., None] - LAGS + shift) % self.audio.shape[-1]
        pair = self.audio[..., t].transpose(0, 1, 3, 4, 5, 2)
        pair = pair.reshape(len(pair), 2, *self.time.shape, -1)
        total = center((pair[:, 1] + pair[:, 0]) / 2)
        contrast = center((pair[:, 1] - pair[:, 0]) / 2)
        common, diff = [total], [contrast]
        if self.structure.instrument:
            common.append(contrast)
            diff.append(total)
        if self.structure.routing:
            phase = (1 - 2 * (self.data.trials // 8))[:, None, None, None]
            common.extend((phase * total, phase * contrast))
            diff.extend((phase * contrast, phase * total))
        return np.concatenate(common, axis=-1), np.concatenate(diff, axis=-1)

    def moments(self, index):
        return tuple(m[index].mean(axis=0, dtype=np.float64) for m in (self.xx, self.xy, self.yy))

    def fit(self, moments, alpha=.3):
        xx, xy, yy = moments
        scale = max(float(np.trace(xx)) / len(xx), 1e-6)
        regularization = np.full(len(xx), alpha * scale)
        # The attention interaction has fewer effective repetitions than sound presence.
        regularization[self.n_common:] *= 2
        w = solve(xx + np.diag(regularization), xy, assume_a="pos")
        precision = np.eye(len(yy))
        if self.structure.precision:
            fitted = xy.T @ w
            residual = yy - fitted - fitted.T + w.T @ xx @ w
            diagonal = np.maximum(np.diag(residual), 1e-6)
            covariance = .65 * residual + .35 * np.diag(diagonal)
            precision = solve(covariance + 1e-5 * np.eye(len(yy)), precision, assume_a="pos")
        return w[:self.n_common], w[self.n_common:], precision

    def score(self, model, indices, shift=0):
        common, differential = self.designs[shift]
        w_common, w_diff, precision = model
        neutral = self.eeg[indices] - common[indices] @ w_common
        contrast = differential[indices] @ w_diff @ precision
        return np.mean(np.sum(neutral * contrast, axis=-1), axis=-1)


def blend(source, local, fraction=.5):
    if local is None:
        return source
    if source is None:
        return local
    return tuple((1 - fraction) * a + fraction * b for a, b in zip(source, local, strict=True))


def emit(task, model, test, **fields):
    raw = task.score(model, test)
    shifted = task.score(model, test, SHIFT)
    for j, row in enumerate(test):
        label = int(task.data.labels[row])
        for minute in range(raw.shape[1]):
            signed = float((2 * label - 1) * raw[j, minute])
            null = float((2 * label - 1) * shifted[j, minute])
            yield dict(**fields, person=task.data.people[row], trial=int(task.data.trials[row]),
                       minute=minute, label=label, correct=float(signed > 0) + .5 * (signed == 0),
                       shifted_correct=float(null > 0) + .5 * (null == 0), margin=signed, shifted_margin=null)


def evaluate(structure, nh, ci):
    shape = STRUCTURES[structure]
    tasks = {"NH": AttentionHypotheses(nh, shape), "CI": AttentionHypotheses(ci, shape)}
    rows = []
    for cohort, task in tasks.items():
        data = task.data
        donors = (cohort,) if cohort == "NH" else ("NH", "CI")
        for person in SUBJECTS[cohort]:
            own = np.flatnonzero(data.people == person)
            for fold in range(4):
                test_group = own[music_group(data.trials[own]) == fold]
                for donor in donors:
                    origin = tasks[donor]
                    train = np.flatnonzero((origin.data.people != person) & (music_group(origin.data.trials) != fold))
                    prior = origin.moments(train)
                    model = task.fit(prior)
                    rows.extend(emit(task, model, test_group, cohort=cohort, variant=structure,
                                     donor=donor, minutes=0, direction="both", fold=fold, draw="none"))
                    if cohort == "NH":
                        continue
                    for half in (0, 1):
                        event = "forward" if half == 0 else "reverse"
                        test = test_group[data.trials[test_group] // 8 != half]
                        blocks = eligible_ci(own, data, half, fold, True)
                        for minutes in (4, 8):
                            count = minutes // 4
                            # Carry the original earliest balanced split and its independently defined late counterpart.
                            for label, cal in (("early", np.r_[blocks[0][:count], blocks[1][:count]]),
                                               ("late", np.r_[blocks[0][-count:], blocks[1][-count:]])):
                                assert len(set(data.labels[cal])) == 2
                                assert fold not in music_group(data.trials[cal])
                                local = task.moments(cal)
                                arms = [(donor, task.fit(blend(prior, local)))]
                                if donor == "CI":
                                    arms.append(("personal", task.fit(local)))
                                for source, fitted in arms:
                                    rows.extend(emit(task, fitted, test, cohort=cohort, variant=structure,
                                                     donor=source, minutes=minutes, direction=event,
                                                     fold=fold, draw=label))
            print(f"{structure} · held out {person}", flush=True)
    return rows


def summarize(rows):
    reports = []
    rows = rows + [dict(r, direction="combined") for r in rows if r["direction"] != "both"]
    for fields, group in group_rows(rows, ("cohort", "variant", "donor", "minutes", "direction", "draw")):
        per_subject = [np.mean([[r["correct"], r["shifted_correct"], r["margin"] - r["shifted_margin"]]
                               for r in own], axis=0) for _, own in group_rows(group, ("person",))]
        measures = np.stack(per_subject)
        result = dict(**fields, listeners=len(measures), decisions=len(group))
        for metric, values in (("accuracy", measures[:, 0]), ("shifted", measures[:, 1]),
                               ("gap", measures[:, 0] - measures[:, 1]), ("margin_gap", measures[:, 2])):
            mean, lo, hi = mean_interval(values)
            result.update({metric: mean, f"{metric}_lo": lo, f"{metric}_hi": hi})
        reports.append(result)
    return reports


def write_csv(name, rows):
    import csv

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", choices=STRUCTURES, nargs="+", default=list(STRUCTURES))
    args = parser.parse_args()
    nh, ci = load_music("NH"), load_music("CI")
    for structure in args.variants:
        rows = evaluate(structure, nh, ci)
        write_csv(f"encoding_{structure}_predictions.csv", rows)
        write_csv(f"encoding_{structure}_group.csv", summarize(rows))


if __name__ == "__main__":
    main()
