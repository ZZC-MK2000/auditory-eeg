"""Summarize participant-level ablations and pair unequal duet calibration budgets."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from summarize_attention import mean_interval

ROOT = Path(__file__).resolve().parents[1] / 'results'
OUT = ROOT / 'unified_benchmark'
BRANCHES = ('pioneer_only', 'acoustic_only', 'spatial_only', 'acoustic_pioneer',
            'spatial_pioneer', 'hybrid', 'hybrid_pioneer')
DECISION = ('person', 'fold', 'direction', 'trial', 'minute', 'label')


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    score, lo, hi = mean_interval(values)
    return dict(score=score, lo=lo, hi=hi)


def ablations():
    scores = defaultdict(list)
    for dataset in ('musin', 'nmedt'):
        path = OUT / f'ablation_{dataset}_listeners.csv'
        for row in read(path):
            metric = row['metric'].removesuffix('_top1')
            scores[dataset, metric, row['variant'], row['person']].append(float(row['score']))
        for row in read(OUT / f'{dataset}_original_protocol.csv'):
            if row['metric'] not in ('classifier_window_top1', 'classifier_trial_top1'):
                continue
            metric = row['metric'].split('_')[1]
            seed = int(row['seed'])
            for variant, column in [('pioneer_only', 'pioneer'), ('hybrid_pioneer', 'three_branch')]:
                values = [v[seed] for (d, m, arm, _), v in scores.items()
                          if (d, m, arm) == (dataset, metric, variant)]
                np.testing.assert_allclose(np.mean(values), float(row[column]), atol=1e-10)

    for dataset in ('dtu', 'NH', 'CI'):
        trials = defaultdict(list)
        replay = {}
        for row in read(OUT / f'ablation_{dataset}_predictions.csv'):
            person, arm = row['person'], row['variant']
            key = tuple(row[k] for k in ('person', 'trial', 'start', 'label', 'variant'))
            assert key not in replay
            replay[key] = float(row['correct'])
            if arm in BRANCHES:
                scores[dataset, 'window', arm, person].append(float(row['correct']))
                trials[arm, person, row['trial']].append(float(row['margin']))
        original_keys = set()
        for row in read(OUT / f'personal_{dataset}_predictions.csv'):
            key = tuple(row[k] for k in ('person', 'trial', 'start', 'label', 'variant'))
            assert key not in original_keys and replay[key] == float(row['correct'])
            original_keys.add(key)
        assert set(replay) - original_keys == {
            (*key[:-1], arm) for key in original_keys if key[-1] == 'hybrid_pioneer'
            for arm in ('acoustic_pioneer', 'spatial_pioneer')
        }
        for (arm, person, _), margins in trials.items():
            total = sum(margins)
            scores[dataset, 'trial', arm, person].append(float(total > 0) + .5 * (total == 0))
        for row in read(OUT / f'personal_{dataset}_group.csv'):
            arm, metric = row['variant'], row['metric']
            if arm in BRANCHES and metric in ('window', 'trial'):
                values = [np.mean(v) for (d, m, a, _), v in scores.items()
                          if (d, m, a) == (dataset, metric, arm)]
                np.testing.assert_allclose(np.mean(values), float(row['score']), atol=1e-10)

    listeners, group = [], []
    for dataset in ('nmedt', 'musin', 'dtu', 'NH', 'CI'):
        people = sorted({key[-1] for key in scores if key[0] == dataset})
        for metric in ('window', 'trial'):
            for arm in BRANCHES:
                result, differences, pioneer_differences = [], [], []
                for person in people:
                    score = np.mean(scores[dataset, metric, arm, person])
                    difference = np.mean(scores[dataset, metric, 'hybrid_pioneer', person]) - score
                    over_pioneer = score - np.mean(scores[dataset, metric, 'pioneer_only', person])
                    result.append(score)
                    differences.append(difference)
                    pioneer_differences.append(over_pioneer)
                    listeners.append(dict(dataset=dataset, metric=metric, variant=arm, person=person,
                                          score=score, full_minus_variant=difference, variant_minus_pioneer=over_pioneer))
                group.append(dict(dataset=dataset, metric=metric, variant=arm, listeners=len(people),
                                  **interval(result),
                                  **{f'full_minus_variant_{k}': v for k, v in interval(differences).items()},
                                  **{f'variant_minus_pioneer_{k}': v for k, v in interval(pioneer_differences).items()}))
    write('ablation_listeners.csv', listeners)
    write('ablation_group.csv', group)


def budget_scores(path, cohort, variant, budget):
    decisions = defaultdict(dict)
    for row in read(path):
        if (row['cohort'], row['donor'], row['variant'], int(row['minutes'])) != (cohort, cohort, variant, budget):
            continue
        key = tuple(row[name] for name in DECISION)
        clips = frozenset(int(trial) - 1 for trial in row['calibration'].split())
        assert len(clips) == budget // 2 and int(row['trial']) not in clips
        assert all(clip // 8 != int(row['trial']) // 8 for clip in clips)
        assert clips not in decisions[key]
        decisions[key][clips] = float(row['correct'])
    assert len(decisions) == 8 * 16 * 2
    assert all(len(draws) == 9 for draws in decisions.values())
    return decisions


def pair_budgets(first, second):
    assert set(first) == set(second)
    scores = defaultdict(list)
    for key, short in first.items():
        long = second[key]
        pairs = [(a, b) for a in short for b in long if a < b]
        # Each 4-minute draw is a subset of four 8-minute draws, and vice versa.
        assert Counter(a for a, _ in pairs) == dict.fromkeys(short, 4)
        assert Counter(b for _, b in pairs) == dict.fromkeys(long, 4)
        score = np.mean([(short[a], long[b]) for a, b in pairs], axis=0)
        person, _, direction, *_ = key
        scores[person, direction].append(score)
        scores[person, 'combined'].append(score)
    return scores


def calibration():
    listeners, group = [], []
    for cohort in ('NH', 'CI'):
        main = OUT / f'duet_{cohort}_predictions.csv'
        target = budget_scores(main, cohort, 'hybrid_pioneer', 4)
        baselines = [
            ('lateral_multiband', main, 'spatial_only'),
            ('temporal_spatial', main, 'hybrid'),
        ]
        if cohort == 'CI':
            for name in ('tangent_posterior', 'lateral_centered'):
                path = ROOT / 'instrument_decoder' / f'spatial_{name}_all_predictions.csv'
                baselines.append((name, path, name))
        for name, path, variant in baselines:
            paired = pair_budgets(target, budget_scores(path, cohort, variant, 8))
            for direction in ('combined', 'forward', 'reverse'):
                subset = [(person, np.mean(values, axis=0)) for (person, dr), values in paired.items()
                          if dr == direction]
                delta = []
                for person, (short, long) in subset:
                    delta.append(short-long)
                    listeners.append(dict(cohort=cohort, baseline=name, direction=direction, person=person,
                                          full_4=short, baseline_8=long, difference=short-long))
                short, long = np.mean([scores for _, scores in subset], axis=0)
                group.append(dict(cohort=cohort, baseline=name, direction=direction, listeners=len(subset),
                                  full_4=short, baseline_8=long, **interval(delta)))
    write('calibration_4v8_listeners.csv', listeners)
    write('calibration_4v8_group.csv', group)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', choices=('all', 'ablation', 'calibration'), nargs='?', default='all')
    args = parser.parse_args()
    if args.analysis in ('all', 'ablation'):
        ablations()
    if args.analysis in ('all', 'calibration'):
        calibration()
