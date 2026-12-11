"""Generate post-sensing data, compare Bot 3 and Bot 4, and train predictors."""

import argparse
import json
from pathlib import Path

import numpy as np

from episodeData import generateData
from models import (Standardizer, auc, grid_batch, logisticFit, logisticPredict, pcaFit,
                    quadratic, regressionMetrics, ridgeFit, ridgePredict, stateFeatures)
from ship import generateShip

FEATURE_NAMES = ('open cells', 'entropy', 'normalized entropy', 'effective support',
                 'peak probability', 'expected BFS distance', 'BFS distance spread',
                 'BFS distance second moment', 'mass within 2', 'mass within 5',
                 'mass within 8', 'distance to peak', 'local degree', 'mass at probability ≥ .01')


def save_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_data(folder):
    with np.load(folder / 'episodes.npz', allow_pickle=False) as archive:
        return dict(archive)


def split_layouts(masks):
    _, groups = np.unique(masks.reshape(len(masks), -1), axis=0, return_inverse=True)
    count = int(groups.max()) + 1
    if count < 10:
        raise ValueError('Use at least ten distinct ship layouts for training and evaluation.')
    order = np.random.default_rng(440312).permutation(count)
    split = np.empty(count, dtype=np.uint8)
    for part, ids in enumerate(np.split(order, [int(.6 * count), int(.8 * count)])):
        split[ids] = part
    return split[groups], groups


def interval(values, groups):
    """Resample whole layouts, preserving all paired observations within each."""
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=values)
    samples = np.random.default_rng(712).integers(len(counts), size=(3000, len(counts)))
    means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return [float(np.mean(values)), *np.quantile(means, [.025, .975]).tolist()]


def group_episodes(data):
    pairs = data['pairId']
    labels = (data['bot'] == 'improved').astype(np.uint8)
    keys = 2 * pairs + labels
    order = np.argsort(keys, kind='stable')
    edges = np.r_[0, np.cumsum(np.bincount(keys, minlength=2 * len(data['shipMasks'])))]
    return [order[start:end] for start, end in zip(edges[:-1], edges[1:])]


def fit_classifier(x, labels, splits, selected, holdout_sets, groups):
    train = selected[splits[selected] == 0]
    val = selected[splits[selected] == 1]
    scale = Standardizer().fit(x[train])
    z = scale.transform(x)
    best_auc = -np.inf
    for strength in (.0001, .001, .01, .1, 1):
        weights = logisticFit(z[train], labels[train], penalty=strength * len(train))
        score = auc(labels[val], logisticPredict(z[val], weights))
        if score > best_auc:
            best_auc, best_strength, best_weights = score, strength, weights
    scores = logisticPredict(z, best_weights)
    report = {'penalty_per_sample': best_strength, 'validation_auc': best_auc}
    for name, rows in holdout_sets.items():
        correct = ((scores[rows] >= .5) == labels[rows]).astype(float)
        report[name] = {'frames': len(rows), 'auc': auc(labels[rows], scores[rows]),
                        'accuracy_ci': interval(correct, groups[rows])}
    return report


def compare_states(data, features, episodes, splits, groups):
    rng = np.random.default_rng(131)
    # Hold out decision 0, whose paired beliefs should match exactly, and
    # index 5 for a comparison at equal decision depth.
    selected = []
    for rows in episodes:
        eligible = rows[~np.isin(data['decision'][rows], [0, 5])]
        selected.extend(rng.choice(eligible, min(len(eligible), 6), replace=False))
    selected = np.array(selected, dtype=int)
    initial, depth5 = [], []
    for base, improved in zip(episodes[::2], episodes[1::2]):
        if len(base) and len(improved) and splits[base[0]] == 2:
            initial.extend([base[0], improved[0]])
            if min(len(base), len(improved)) > 5:
                depth5.extend([base[5], improved[5]])
    all_rows = np.r_[selected, initial, depth5].astype(int)
    idx = np.arange(len(selected))
    holdouts = {'sampled': idx[splits[selected] == 2],
                'first_decision': np.arange(len(selected), len(selected) + len(initial)),
                'decision_5': np.arange(len(all_rows) - len(depth5), len(all_rows))}
    if any(len(rows) == 0 for rows in holdouts.values()):
        raise ValueError('Insufficient paired decision frames. Generate additional layouts.')
    label = (data['bot'][all_rows] == 'improved').astype(np.uint8)
    x = features[all_rows]
    raw = grid_batch(data, all_rows)
    fit_rows = idx[splits[selected] == 0]
    # Balance the contribution of the three grid channels using training data only.
    channel_scale = np.sqrt(np.mean(raw[fit_rows] ** 2, axis=(0, 2, 3)))
    raw /= np.maximum(channel_scale, 1e-7)[None, :, None, None]
    flat = raw.reshape(len(all_rows), -1)
    center, axes, singular, total = pcaFit(flat[fit_rows], components=32)
    pca = (flat - center) @ axes
    results = {name: fit_classifier(representation, label, splits[all_rows], idx, holdouts, groups[all_rows])
               for name, representation in [('engineered', x), ('grid_pca', pca),
                                            ('combined', np.column_stack((x, pca)))]}
    results['pca_variance_fraction'] = float(np.sum(singular ** 2) / total)
    base, improved = np.array(depth5).reshape(-1, 2).T
    results['depth5_features'] = {
        FEATURE_NAMES[i]: {'bot3_mean': float(features[base, i].mean()),
                           'bot4_mean': float(features[improved, i].mean()),
                           'bot4_minus_bot3_ci': interval(features[improved, i] - features[base, i], groups[base])}
        for i in (2, 4, 5, 10, 11)
    }
    return results


def ridge_input(features, mean, scale, use_quadratic):
    z = np.clip((features - mean) / scale, -8, 8)
    return quadratic(z) if use_quadratic else z


def fit_regression(features, target, sets, results):
    train, val, test = sets
    scaler = Standardizer().fit(features[train])
    fits = {}
    predictions = {
        'train_mean': np.full(len(test), target[train].mean()),
        'random_draw': np.random.default_rng(321).choice(target[train], len(test)),
    }
    for name, use_quadratic in [('ridge', False), ('quadratic_ridge', True)]:
        z = ridge_input(features, scaler.mean, scaler.scale, use_quadratic)
        best = None
        for penalty in (.00001, .0001, .001, .01, .1, 1.):
            weights = ridgeFit(z[train], target[train], penalty * len(train))
            val_rmse = float(np.sqrt(np.mean((np.maximum(ridgePredict(z[val], weights), 0) - target[val]) ** 2)))
            if best is None or val_rmse < best['validation_rmse']:
                best = {'validation_rmse': val_rmse, 'penalty_per_sample': penalty, 'weights': weights}
        fits[name] = best
        predictions[name] = np.maximum(ridgePredict(z[test], best['weights']), 0)
    chosen = min(fits, key=lambda name: fits[name]['validation_rmse'])
    np.savez(results / 'ridge_model.npz', mean=scaler.mean, scale=scaler.scale,
             use_quadratic=chosen == 'quadratic_ridge', weights=fits[chosen]['weights'])
    details = {name: {key: value for key, value in fit.items() if key != 'weights'} for name, fit in fits.items()}
    return predictions, chosen, details


def compare_lengths(summary, groups):
    report = {}
    for metric in ('Moves', 'Readings', 'Cost'):
        base, improved = [np.array([row[name + metric] if metric != 'Cost' else
                                    row[name + 'Moves'] + .5 * row[name + 'Readings']
                                    for row in summary]) for name in ('baseline', 'improved')]
        difference = base - improved
        report[metric.lower()] = {'bot3_mean': float(base.mean()), 'bot4_mean': float(improved.mean()),
                                  'bot4_saved_ci': interval(difference, groups),
                                  'percent_saved': float(100 * difference.mean() / base.mean()),
                                  'bot4_win_tie_loss': [int((difference > 0).sum()), int((difference == 0).sum()),
                                                        int((difference < 0).sum())]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--pairs', type=int, default=1000)
    parser.add_argument('--size', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--generate-only', action='store_true')
    parser.add_argument('--skip-cnn', action='store_true')
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    episode_path = args.data / 'episodes.npz'
    summary_path = args.data / 'episode_totals.json'
    if episode_path.exists() and summary_path.exists():
        if args.generate_only:
            return
        data = load_data(args.data)
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
    else:
        data, summary = generateData(pairs=args.pairs, size=args.size, shipFactory=generateShip)
        temporary = args.data / 'episodes.pending.npz'
        np.savez_compressed(temporary, **data)
        save_json(summary_path, summary)
        temporary.replace(episode_path)
    if args.generate_only:
        return
    split, layout_groups = split_layouts(data['shipMasks'])
    np.save(args.results / 'layout_split.npy', split)
    splits, groups = split[data['pairId']], layout_groups[data['pairId']]
    features = stateFeatures(data, np.arange(len(splits)))
    episodes = group_episodes(data)
    classification = compare_states(data, features, episodes, splits, groups)
    print('Episode and state comparisons finished.', flush=True)
    sets = tuple(np.flatnonzero((splits == part) & (data['bot'] == 'improved')) for part in range(3))
    target = data['movesRemaining']
    predictions, chosen, details = fit_regression(features, target, sets, args.results)
    cnn_details = None
    if not args.skip_cnn:
        from cnnModel import train_cnn
        predictions['cnn'], cnn_details = train_cnn(data, features, target, sets, args.results,
                                                    epochs=args.epochs, threads=args.threads)
    test = sets[2]
    np.savez_compressed(args.results / 'test_predictions.npz', row=test, pair=data['pairId'][test],
                        actual=target[test], **predictions)
    comparison = {name: regressionMetrics(target[test], pred) for name, pred in predictions.items()}
    changes = {name: interval(np.abs(predictions['train_mean'] - target[test]) - np.abs(prediction - target[test]),
                              groups[test]) for name, prediction in predictions.items() if name != 'train_mean'}
    if 'cnn' in predictions:
        changes['cnn_vs_selected_ridge'] = interval(np.abs(predictions[chosen] - target[test]) -
                                                    np.abs(predictions['cnn'] - target[test]), groups[test])
    save_json(args.results / 'metrics.json', {
        'pairs': len(summary), 'distinct_layouts': int(len(np.unique(layout_groups))),
        'layout_counts': [int(len(np.unique(layout_groups[split == part]))) for part in range(3)],
        'frames_by_bot': {name: int((data['bot'] == name).sum()) for name in ('baseline', 'improved')},
        'length': compare_lengths(summary, layout_groups), 'classification': classification,
        'regression': {'frames': [len(rows) for rows in sets], 'selected_ridge': chosen,
                       'ridge_validation': details, 'cnn_training': cnn_details,
                       'test': comparison, 'mae_improvement_ci': changes},
    })
    print('Saved metrics, fitted models, and held-out predictions.', flush=True)


if __name__ == '__main__':
    main()
