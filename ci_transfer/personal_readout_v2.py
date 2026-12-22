"""Personal readout v2: validation-refit support, recency weighting and both-side duet calibration.

Differences from known_listener_rich_readout.py:
  * --support-validation refits the personal classifier on support + validation
    windows after the readout configuration has been selected on validation.
  * --recency weights support windows by temporal proximity to each query slot
    (music protocol only, where support and query share a playback).
  * --duet-direction both removes the opposite-ear restriction of the strict
    duet calibration; test recordings stay fully held out.

All reported test windows have already been used for development selection in
earlier runs; this script does not create a new blind test.
"""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

import instrument_encoding as encoding
from joint_known_listeners import DESTINATION, KnownListenerDecoder, checkpoint_splits, native_features
from joint_adaptation import prepare_residual
from joint_four_train import DATA, DEVICE, MUSIC, NAMES, features
from known_listener_rich_readout import BLOCKS, MIXTURES, extract, scores


def standardize(train, other):
    mean = train.mean(0)
    variance = train.var(0)
    scale = np.sqrt(variance + .1 * variance.mean() + 1e-8)
    return (train - mean) / scale, (other - mean) / scale


def kernels(x_support, x_query, bandwidths):
    linear = x_support @ x_support.T
    cross = x_query @ x_support.T
    result = []
    if any(bandwidths):
        energy_support = np.sum(x_support ** 2, axis=1)
        energy_query = np.sum(x_query ** 2, axis=1)
        distance = np.maximum(energy_support[:, None] + energy_support[None, :] - 2 * linear, 0.)
        query_distance = np.maximum(energy_query[:, None] + energy_support[None, :] - 2 * cross, 0.)
    for bandwidth in bandwidths:
        if bandwidth:
            result.append((np.exp(-distance / bandwidth), np.exp(-query_distance / bandwidth)))
        else:
            result.append((linear, cross))
    return result


def solve_many(kernel, query_kernel, target, bias, alphas, root_weights):
    """One eigendecomposition per weighted support set, reused for every ridge penalty."""
    if root_weights is not None:
        kernel = kernel * np.outer(root_weights, root_weights)
        query_kernel = query_kernel * root_weights[None, :]
        target = target * root_weights[:, None]
    eigen, basis = eigh(kernel, check_finite=False)
    left = query_kernel @ basis
    right = basis.T @ target
    for alpha in alphas:
        yield alpha, left @ (right / (eigen[:, None] + alpha)) + bias


def query_groups(query_slots, support_slots, taus):
    for tau in taus:
        if tau is None:
            yield tau, [(np.arange(len(query_slots)), None)]
            continue
        for slot in np.unique(query_slots):
            rows = np.flatnonzero(query_slots == slot)
            yield tau, [(rows, np.sqrt(np.exp(-(slot - support_slots) / tau)))]


def plain_grid(values, support, labels, query, support_slots, query_slots, classes, bandwidths, taus, alphas):
    x_support, x_query = standardize(values[support], values[query])
    target = np.eye(classes)[labels]
    bias = target.mean(0)
    for bandwidth, (kernel, query_kernel) in zip(bandwidths, kernels(x_support, x_query, bandwidths)):
        for tau, groups in query_groups(query_slots, support_slots, taus):
            predictions = {alpha: np.zeros((len(query), classes)) for alpha in alphas}
            for rows, root_weights in groups:
                for alpha, block in solve_many(kernel, query_kernel[rows], target - bias, bias, alphas, root_weights):
                    predictions[alpha][rows] = block
            for alpha in alphas:
                yield bandwidth, tau, alpha, predictions[alpha]


def balanced_grid(features, support, labels, query, support_slots, query_slots, classes, mixtures, bandwidths, taus, alphas):
    blocks = {}
    for name in BLOCKS:
        x_support, x_query = standardize(features[name][support], features[name][query])
        energy = max(float(np.sum(x_support ** 2, axis=1).mean()), 1e-8)
        blocks[name] = kernels(x_support / np.sqrt(energy), x_query / np.sqrt(energy), bandwidths)
    target = np.eye(classes)[labels]
    bias = target.mean(0)
    for mixture in mixtures:
        weights = np.asarray(MIXTURES[mixture], dtype=float)
        weights /= weights.sum()
        combined = []
        for index in range(len(bandwidths)):
            support_kernel = sum(weight * blocks[name][index][0] for name, weight in zip(BLOCKS, weights) if weight)
            query_kernel = sum(weight * blocks[name][index][1] for name, weight in zip(BLOCKS, weights) if weight)
            combined.append((support_kernel, query_kernel))
        for bandwidth, (kernel, query_kernel) in zip(bandwidths, combined):
            for tau, groups in query_groups(query_slots, support_slots, taus):
                predictions = {alpha: np.zeros((len(query), classes)) for alpha in alphas}
                for rows, root_weights in groups:
                    for alpha, block in solve_many(kernel, query_kernel[rows], target - bias, bias, alphas, root_weights):
                        predictions[alpha][rows] = block
                for alpha in alphas:
                    yield mixture, bandwidth, tau, alpha, predictions[alpha]


def combined_grid(blocks, weightings, support, labels, query, support_slots, query_slots, classes, bandwidths, taus, alphas):
    """Sum unit-energy kernels of several representations before the ridge solve."""
    per_block = {}
    for name, values in blocks.items():
        x_support, x_query = standardize(values[support], values[query])
        energy = max(float(np.sum(x_support ** 2, axis=1).mean()), 1e-8)
        per_block[name] = kernels(x_support / np.sqrt(energy), x_query / np.sqrt(energy), bandwidths)
    target = np.eye(classes)[labels]
    bias = target.mean(0)
    for label, weights in weightings.items():
        for index, bandwidth in enumerate(bandwidths):
            kernel = sum(weight * per_block[name][index][0] for name, weight in weights.items())
            query_kernel = sum(weight * per_block[name][index][1] for name, weight in weights.items())
            for tau, groups in query_groups(query_slots, support_slots, taus):
                predictions = {alpha: np.zeros((len(query), classes)) for alpha in alphas}
                for rows, root_weights in groups:
                    for alpha, block in solve_many(kernel, query_kernel[rows], target - bias, bias, alphas, root_weights):
                        predictions[alpha][rows] = block
                for alpha in alphas:
                    yield label, bandwidth, tau, alpha, predictions[alpha]


def mixture_weightings(available):
    subsets = (('spectral_token', 'native_covariance'),
               ('spectral_token', 'native_covariance', 'learned'),
               ('spectral_token', 'native_covariance', 'tracking_mean', 'learned'),
               ('all_branches', 'native_covariance'),
               ('spectral_token', 'tracking_mean'),
               ('native_covariance', 'learned'),
               ('all_branches', 'complete_spatial'),
               ('all_branches', 'complete_spatial', 'learned'),
               ('complete_spatial', 'learned'))
    weightings = {}
    for subset in subsets:
        if all(name in available for name in subset):
            weightings['mix:' + '+'.join(subset)] = {name: 1. / len(subset) for name in subset}
    return weightings


def load_model(destination, args):
    state = torch.load(destination / 'model.pt', map_location=DEVICE, weights_only=True)
    assert bool(state.get('native_pioneer', False)) == args.native_pioneer
    data = {}
    for name in NAMES:
        with np.load(DATA / f'{name}.npz') as cache:
            data[name] = {key: cache[key] for key in cache.files}
    splits = checkpoint_splits(state, data)
    decoder = KnownListenerDecoder
    extra = dict(separate_attention=state.get('separate_attention', False))
    if state.get('complete_spatial', False):
        from complete_spatial_model import CompleteSpatialDecoder, prepare_full_features
        decoder = CompleteSpatialDecoder
    if state.get('native_geometry', False):
        from native_geometry_model import NativeGeometryDecoder, prepare_native_geometry
        decoder = NativeGeometryDecoder
    model = decoder(state['model']['encoder.spatial_filters'], native=args.native_pioneer, **extra).to(DEVICE)
    feature_data = data
    if state.get('canonical_ear', False):
        from joint_cross_ear_training import canonical_ear_data
        feature_data = canonical_ear_data(data)
    feat = features(model, feature_data, splits)
    prepare_residual(data, feat, splits, model)
    if args.native_pioneer:
        native_features(model, feat)
    if state.get('complete_spatial', False):
        prepare_full_features(data, feat, splits, model)
    if state.get('native_geometry', False):
        prepare_native_geometry(data, feat, splits, model)
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    return state, data, splits, model, feat


def tracking_summaries(timing):
    """Compact EEG-to-candidate-audio tracking features for single-stream music.

    timing has shape (windows, candidates, channels * lags * bands); every summary
    keeps one value per candidate so the classifier works in candidate space.
    """
    windows, candidates, width = timing.shape
    grid = timing.reshape(windows, candidates, 19, 9, 4)
    result = {
        'tracking_mean': grid.mean(axis=(2, 3, 4)),
        'tracking_max': grid.max(axis=(2, 3, 4)),
        'tracking_band': grid.mean(axis=(2, 3)).reshape(windows, -1),
        'tracking_channel': grid.mean(axis=(3, 4)).reshape(windows, -1),
        'tracking_absmean': np.abs(grid).mean(axis=(2, 3, 4)),
    }
    result['tracking_mean_max'] = np.column_stack((result['tracking_mean'], result['tracking_max']))
    return {key: np.ascontiguousarray(value, dtype='float64') for key, value in result.items()}


def listener_interval(values):
    array = np.asarray(values, dtype=float)
    draws = np.random.default_rng(418).choice(array, (10000, len(array)), replace=True).mean(1)
    return dict(mean=float(array.mean()), low=float(np.quantile(draws, .025)), high=float(np.quantile(draws, .975)),
                listeners=len(array))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint-directory', type=Path, required=True)
    parser.add_argument('--native-pioneer', action='store_true')
    parser.add_argument('--nonlinear', action='store_true')
    parser.add_argument('--balanced-blocks', action='store_true')
    parser.add_argument('--native-spatial', action='store_true')
    parser.add_argument('--support-validation', action='store_true')
    parser.add_argument('--recency', action='store_true')
    parser.add_argument('--kernel-mixture', action='store_true')
    parser.add_argument('--duet-direction', choices=('split', 'both'), default='split')
    parser.add_argument('--datasets', nargs='+', choices=NAMES, default=list(NAMES))
    parser.add_argument('--selection-draws', type=int, default=3)
    parser.add_argument('--prefix', default='v2')
    args = parser.parse_args()
    destination = args.checkpoint_directory
    torch.set_num_threads(2)
    state, data, splits, model, feat = load_model(destination, args)
    bandwidths = (0., .5, 2.) if args.nonlinear else (0.,)
    alphas = (.01, .1, 1., 10.)
    rows = []
    summary = {}
    for name in args.datasets:
        d = data[name]
        x = extract(model, name, feat, grouped=args.balanced_blocks)
        if args.native_spatial and name in (*MUSIC, 'dtu'):
            from probe_native_spatial import prepare
            native = prepare(name, d)['native_csp' if name in MUSIC else 'native_full']
            if args.balanced_blocks:
                x['spatial'] = np.column_stack((x['spatial'], native))
            else:
                x['native_covariance'] = native
                x['native_spatial_fusion'] = np.column_stack((x['all_branches'], native))
        if name in MUSIC:
            x.update(tracking_summaries(d['timing']))
        weightings = mixture_weightings(x) if args.kernel_mixture else {}
        train, valid, test = splits[name]
        y = d['label']
        classes = int(y.max()) + 1
        taus = (None, 10., 5., 2.) if args.recency else (None,)
        held_recordings = state.get('duet_both_sides', False) or state.get('duet_held_group') is not None
        directions = ((0, 1) if state.get('duet_both_sides', False) and name in ('NH', 'CI')
                      and args.duet_direction == 'split' else (-1,))
        cases = []
        pooled = defaultdict(list)
        for person, half in ((p, h) for p in np.unique(d['person']) for h in directions):
            early = train[d['person'][train] == person]
            validation = valid[d['person'][valid] == person]
            query = test[d['person'][test] == person]
            if half != -1:
                early = early[d['trial'][early] // 8 == half]
                validation = validation[d['trial'][validation] // 8 != half]
                query = query[d['trial'][query] // 8 != half]
            if held_recordings and name in ('NH', 'CI'):
                assert not set(d['trial'][np.r_[early, validation]]) & set(d['trial'][query])
            for draw in [-1, *range(10)]:
                if draw == -1:
                    support = early
                else:
                    rng = np.random.default_rng(3127 + draw)
                    labels = rng.permutation(np.unique(y[early]))
                    support = np.concatenate([rng.choice(early[y[early] == c], 48 // len(labels) + int(i < 48 % len(labels)), False)
                                              for i, c in enumerate(labels)])
                select = draw == -1 or draw < args.selection_draws
                local = {}
                best = None
                if select:
                    if args.balanced_blocks:
                        grid = balanced_grid(x, support, y[support], validation, d['slot'][support], d['slot'][validation],
                                             classes, MIXTURES, bandwidths, taus, alphas)
                    else:
                        grid = ((kind, bandwidth, tau, alpha, prediction)
                                for kind, values in x.items()
                                for bandwidth, tau, alpha, prediction in plain_grid(
                                    values, support, y[support], validation, d['slot'][support], d['slot'][validation],
                                    classes, bandwidths, taus, alphas))
                        if weightings:
                            grid = itertools.chain(grid, combined_grid(
                                x, weightings, support, y[support], validation, d['slot'][support], d['slot'][validation],
                                classes, bandwidths, taus, alphas))
                    for item in grid:
                        kind, bandwidth, tau, alpha, probability = item
                        performance = scores(probability, y[validation], d['trial'][validation])
                        key = (kind, bandwidth, tau, alpha)
                        local[key] = performance
                        pooled[draw == -1, key].append(performance)
                        if best is None or performance > best[0]:
                            best = (performance, key)
                cases.append((person, half, draw, support, validation, query, best, local))
        choices = {}
        for full in (False, True):
            candidates = [key[1] for key in pooled if key[0] == full]
            choices[full] = max(candidates, key=lambda k: tuple(np.mean(pooled[full, k], axis=0))) if candidates else None
        for person, half, draw, support, validation, query, best, local in cases:
            full = draw == -1
            key = choices[full] if choices[full] is not None else best[1]
            performance = local.get(key, (float('nan'), float('nan')))
            final = np.concatenate((support, validation)) if args.support_validation else support
            assert not np.intersect1d(final, query).size
            if args.balanced_blocks:
                _, _, _, _, prediction = next(balanced_grid(x, final, y[final], query, d['slot'][final], d['slot'][query],
                                                           classes, (key[0],), (key[1],), (key[2],), (key[3],)))
            elif str(key[0]).startswith('mix:'):
                _, _, _, _, prediction = next(combined_grid(x, {key[0]: weightings[key[0]]}, final, y[final], query,
                                                           d['slot'][final], d['slot'][query], classes, (key[1],), (key[2],), (key[3],)))
            else:
                _, _, _, prediction = next(plain_grid(x[key[0]], final, y[final], query, d['slot'][final], d['slot'][query],
                                                     classes, (key[1],), (key[2],), (key[3],)))
            window, recording = scores(prediction, y[query], d['trial'][query])
            rows.append(dict(dataset=name, person=person, direction=half, draw=draw,
                             support_windows=len(support), fitted_windows=len(final),
                             validation_windows=len(validation), query_windows=len(query),
                             kind=key[0], bandwidth=key[1], tau=key[2], alpha=key[3],
                             validation=performance[0], window=window, recording=recording,
                             support_hash=hashlib.sha256(support.astype('<i8').tobytes()).hexdigest(),
                             fitted_hash=hashlib.sha256(final.astype('<i8').tobytes()).hexdigest(),
                             query_hash=hashlib.sha256(query.astype('<i8').tobytes()).hexdigest()))
        for budget, full in (('four_minute', False), ('full_early', True)):
            selected = [r for r in rows if r['dataset'] == name and (r['draw'] == -1) == full]
            per_listener = defaultdict(list)
            for r in selected:
                per_listener[r['person'], r['direction']].append(r)
            summary[f'{name}_{budget}'] = dict(
                window=listener_interval([np.mean([r['window'] for r in group]) for group in per_listener.values()]),
                recording=listener_interval([np.mean([r['recording'] for r in group]) for group in per_listener.values()]),
                support_windows=int(np.mean([r['support_windows'] for r in selected])),
                fitted_windows=int(np.mean([r['fitted_windows'] for r in selected])),
                validation_windows=int(np.mean([r['validation_windows'] for r in selected])),
                query_windows=int(np.mean([r['query_windows'] for r in selected])))
        print(name, json.dumps({k: v for k, v in summary.items() if k.startswith(name)}, indent=1), flush=True)
        encoding.OUT = destination
        encoding.write_csv(f'{args.prefix}_{name}_readouts.csv', [r for r in rows if r['dataset'] == name])
    (destination / f'{args.prefix}_summary.json').write_text(json.dumps(dict(
        epoch=state['epoch'], checkpoint_sha256=hashlib.sha256((destination / 'model.pt').read_bytes()).hexdigest(),
        options=dict(nonlinear=args.nonlinear, balanced_blocks=args.balanced_blocks, native_spatial=args.native_spatial,
                     support_validation=args.support_validation, recency=args.recency,
                     duet_direction=args.duet_direction, selection_draws=args.selection_draws,
                     kernel_mixture=args.kernel_mixture),
        note='Personal classifier configuration selected on each listener validation windows, then pooled per dataset and budget.',
        tasks=summary), indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
