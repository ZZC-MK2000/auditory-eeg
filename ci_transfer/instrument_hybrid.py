"""Combine scalp covariance, aligned acoustics, and frozen Pioneer MoE+CLAP scores."""
import argparse

import numpy as np
from scipy.optimize import nnls

from attention_data import RATE, SUBJECTS, bandpass, load_music
from attention_experiment import eligible_ci, music_group
from attention_fusion import content_scores
from instrument_attacks import prepare as attack_features
from instrument_encoding import AttentionHypotheses, STRUCTURES, Structure, blend, summarize, write_csv
from instrument_spatial import CONFIGS, calibration_draws, fit as fit_spatial, read_features
from linear_attention import SHIFT

ARMS = {
    "hybrid": (0, 1),
    "hybrid_pioneer": (0, 1, 2),
    "hybrid_random": (0, 1, 3),
}


def fit_gate(score, arms=ARMS):
    scale = np.maximum(np.sqrt(np.mean(score**2, axis=0)), 1e-8)
    weights = {}
    for arm, columns in arms.items():
        standard = score[:, columns] / scale[list(columns)]
        prior = .20 * np.sqrt(len(standard)) * np.eye(len(columns))
        result, _ = nnls(np.vstack((standard, prior)), np.r_[np.ones(len(standard)), np.zeros(len(columns))])
        weight = np.zeros(len(scale))
        weight[list(columns)] = result
        weights[arm] = weight / scale
    return weights, scale


class ExpertInputs:
    def __init__(self, data, spatial, acoustic):
        self.data = data
        self.spatial = read_features(data, spatial)
        self.relative = 1 - 2 * (data.trials // 8)
        self.sides = self.relative * (2 * data.labels - 1)
        self.calibration_fraction = .30 if acoustic == "spectral_flux_delta" else .50
        if acoustic == "spectral_flux_delta":
            audio = attack_features()[data.trials, :, 4:]
            data.eeg = bandpass(data.eeg, RATE, (1, 4)).astype(np.float32)
            self.acoustic = AttentionHypotheses(data, Structure(bands=4, instrument=True), acoustic=audio)
        else:
            self.acoustic = AttentionHypotheses(data, STRUCTURES[acoustic])
        content = content_scores(data)
        self.semantic = [tuple(value[..., 1] - value[..., 0] for value in content[kind])
                         for kind in ("trained", "random")]

    def reference(self, index):
        return self.spatial[index].mean(axis=1), self.sides[index], self.acoustic.moments(index)

    def fit(self, reference, local=None):
        x, y, moments = reference
        count = len(y)
        if local is not None:
            x_local, y_local, moments_local = self.reference(local)
            x, y = np.concatenate((x, x_local)), np.r_[y, y_local]
            moments = blend(moments, moments_local, fraction=self.calibration_fraction)
        return fit_spatial(x, y, count), self.acoustic.fit(moments)

    def scores(self, index, model, displace=False):
        (w, means, intercept), acoustic = model
        spatial = (self.spatial[index] - means) @ w + intercept
        audio = self.acoustic.score(acoustic, index, SHIFT if displace else 0)
        semantic = [options[int(displace)][index] for options in self.semantic]
        return np.stack([audio, spatial * self.relative[index, None], *semantic], axis=-1)

    def expert_weights(self, index, budget=0, half=0):
        predicts = []
        people = self.data.people[index]
        groups = music_group(self.data.trials[index])
        for person in np.unique(people):
            for group in np.unique(groups):
                held = index[(people == person) & (groups == group)]
                train = index[(people != person) & (groups != group)]
                prior = self.reference(train)
                draws = (None,)
                if budget:
                    held = held[self.data.trials[held] // 8 != half]
                    choices = eligible_ci(index[people == person], self.data, half, group, True)
                    draws = (cal for _, cal in calibration_draws(choices, budget // 4, True))
                for local in draws:
                    model = self.fit(prior, local)
                    score = self.scores(held, model)
                    signed = score * (2 * self.data.labels[held, None, None] - 1)
                    predicts.append(signed.reshape(-1, score.shape[-1]))
        return fit_gate(np.concatenate(predicts))


def all_weights(source, train, budget=0, half=0):
    weights, scale = source.expert_weights(train, budget, half)
    weights.update({name: np.eye(4)[i] / scale for i, name in enumerate(
        ("acoustic_only", "spatial_only", "pioneer_only", "random_only"))})
    return weights


def report(task, test, model, weights, **fields):
    actual = task.scores(test, model)
    displace = task.scores(test, model, displace=True)
    reversed_route = actual.copy()
    reversed_route[..., 1] *= -1
    for variant, w in weights.items():
        aligned, shifted, wrong_route = actual @ w, displace @ w, reversed_route @ w
        for pos, row in enumerate(test):
            label = int(task.data.labels[row])
            for minute in (0, 1):
                margin, wrong, route = [float((2 * label - 1) * r[pos, minute]) for r in (aligned, shifted, wrong_route)]
                yield dict(**fields, variant=variant, person=task.data.people[row], trial=int(task.data.trials[row]),
                           minute=minute, label=label, correct=float(margin > 0) + .5 * (margin == 0),
                           shifted_correct=float(wrong > 0) + .5 * (wrong == 0),
                           wrong_route_correct=float(route > 0) + .5 * (route == 0), margin=margin,
                           shifted_margin=wrong, weight_acoustic=w[0], weight_spatial=w[1],
                           weight_pioneer=w[2], weight_random=w[3])


def evaluate(spatial, acoustic, cohort, calibrated):
    tasks = {group: ExpertInputs(load_music(group), spatial, acoustic) for group in {"NH", cohort}}
    task = tasks[cohort]
    data = task.data
    fits, rows = {}, []
    for person in SUBJECTS[cohort]:
        own = np.flatnonzero(data.people == person)
        for fold in range(4):
            held = own[music_group(data.trials[own]) == fold]
            for donor, source in tasks.items():
                key = (donor, person if cohort == donor else None, fold)
                if key not in fits:
                    train = np.flatnonzero((source.data.people != person) & (music_group(source.data.trials) != fold))
                    prior = source.reference(train)
                    default = all_weights(source, train)
                    gates = {(half, budget): all_weights(source, train, budget, half) if calibrated else default
                             for half in (0, 1) for budget in (4, 8)}
                    fits[key] = prior, default, gates
                prior, default, gates = fits[key]
                fields = dict(cohort=cohort, donor=donor, fold=fold)
                rows.extend(report(task, held, task.fit(prior), default, **fields, minutes=0,
                                   direction="both", draw="none", calibration=""))
                for half, direction in enumerate(("forward", "reverse")):
                    test = held[data.trials[held] // 8 != half]
                    blocks = eligible_ci(own, data, half, fold, True)
                    for budget in (4, 8):
                        for draw, local in calibration_draws(blocks, budget // 4, True):
                            assert set(data.labels[local]) == {0, 1} and fold not in music_group(data.trials[local])
                            calibration = " ".join(map(str, data.trials[local] + 1))
                            if np.intersect1d(local, test).size:
                                raise ValueError("Calibration and testing overlap")
                            rows.extend(report(task, test, task.fit(prior, local), gates[half, budget], **fields, minutes=budget,
                                               direction=direction, draw=draw, calibration=calibration))
        print(f"Hybrid {spatial} + {acoustic} · {cohort} · {person}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=SUBJECTS)
    parser.add_argument("--spatial", choices=CONFIGS, required=True)
    parser.add_argument("--acoustic", choices=(*STRUCTURES, "spectral_flux_delta"), default="onsets")
    parser.add_argument("--calibrated-gate", action="store_true")
    args = parser.parse_args()
    rows = evaluate(args.spatial, args.acoustic, args.cohort, args.calibrated_gate)
    name = f"hybrid_{args.cohort}_{args.spatial}_{args.acoustic}" + ("_gated" if args.calibrated_gate else "")
    write_csv(f"{name}_predictions.csv", rows)
    write_csv(f"{name}_group.csv", summarize(rows))


if __name__ == "__main__":
    main()
