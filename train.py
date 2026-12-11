"""Train and evaluate the post-sensing models."""

import argparse
import json
from pathlib import Path

import numpy as np

from episodeData import generateData
from models import (Standardizer, grid_batch, logisticFit, logisticPredict, pcaFit,
                    regressionMetrics, ridgeFit, ridgePredict, stateFeatures)
from ship import generateShip

FEATURE_NAMES = ('open cells', 'entropy', 'peak probability', 'expected BFS distance',
                 'BFS distance standard deviation', 'distance to peak', 'mass within 5')
FIFTH_DECISION = 4


def save_json(path, result):
    # write the experiment results as json
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_data(folder):
    # load arrays from the saved episode archive
    with np.load(folder / 'episodes.npz', allow_pickle=False) as archive:
        return dict(archive)


def load_or_generate(folder):
    # reuse a complete dataset or record a fresh batch of games
    folder.mkdir(parents=True, exist_ok=True)
    episode_path = folder / 'episodes.npz'
    summary_path = folder / 'episode_totals.json'
    if episode_path.exists() and summary_path.exists():
        return load_data(folder), json.loads(summary_path.read_text(encoding='utf-8'))
    data, summary = generateData(shipFactory=generateShip)
    temporary = folder / 'episodes.pending.npz'
    np.savez_compressed(temporary, **data)
    save_json(summary_path, summary)
    temporary.replace(episode_path)
    return data, summary


def split_layouts(masks):
    # keep matching ship masks together in one split
    _, groups = np.unique(masks.reshape(len(masks), -1), axis=0, return_inverse=True)
    count = int(groups.max()) + 1
    if count < 10:
        raise ValueError('Use at least ten distinct ship layouts for training and evaluation.')
    order = np.random.default_rng(440312).permutation(count)
    split = np.empty(count, dtype=np.uint8)
    for part, ids in enumerate(np.split(order, [int(.6 * count), int(.8 * count)])):
        split[ids] = part
    return split[groups], groups


def group_episodes(data):
    # group frame indices by pair and bot, in decision order
    pairs = data['pairId']
    labels = (data['bot'] == 'improved').astype(np.uint8)
    keys = 2 * pairs + labels
    order = np.argsort(keys, kind='stable')
    edges = np.r_[0, np.cumsum(np.bincount(keys, minlength=2 * len(data['shipMasks'])))]
    return [order[start:end] for start, end in zip(edges[:-1], edges[1:])]


def compare_lengths(summary):
    # compare movement, detector use, and the combined search cost
    report = {}
    for metric in ('Moves', 'Readings', 'Cost'):
        bot3, bot4 = [
            np.array([row[name + metric] if metric != 'Cost'
                      else row[name + 'Moves'] + .5 * row[name + 'Readings'] for row in summary])
            for name in ('baseline', 'improved')
        ]
        report[metric.lower()] = {
            'bot3_mean': float(bot3.mean()), 'bot3_std': float(bot3.std()),
            'bot4_mean': float(bot4.mean()), 'bot4_std': float(bot4.std()),
            'percent_saved': float(100 * (bot3.mean() - bot4.mean()) / bot3.mean()),
        }
    return report


def fit_classifier(x, labels, train, validation, test, fifth):
    # choose the penalty by validation accuracy and score held-out states
    scaled = Standardizer().fit(x[train]).transform(x)
    best_accuracy = -1
    for penalty in (.0001, .01, .1):
        weights = logisticFit(scaled[train], labels[train], penalty * len(train))
        predicted = logisticPredict(scaled[validation], weights) >= .5
        accuracy = float(np.mean(predicted == labels[validation]))
        if accuracy > best_accuracy:
            best_accuracy, best_penalty, best_weights = accuracy, penalty, weights
    predictions = logisticPredict(scaled, best_weights) >= .5
    return {
        'penalty_per_sample': best_penalty, 'validation_accuracy': best_accuracy,
        'test_accuracy': float(np.mean(predictions[test] == labels[test])),
        'fifth_decision_accuracy': float(np.mean(predictions[fifth] == labels[fifth])) if len(fifth) else None,
    }


def compare_states(data, features, episodes, splits):
    # sample equally from both bots in each pair and reserve the fifth decision
    rng = np.random.default_rng(131)
    sampled, fifth = [], []
    for bot3, bot4 in zip(episodes[::2], episodes[1::2]):
        initial = [bot3[0], bot4[0]]
        for field in ('position', 'probability', 'distanceMap'):
            if not np.array_equal(*data[field][initial]):
                raise ValueError('Matched starting states differ.')
        eligible = [rows[~np.isin(data['decision'][rows], [0, FIFTH_DECISION])] for rows in (bot3, bot4)]
        count = min(6, *(len(rows) for rows in eligible))
        for rows in eligible:
            sampled.extend(rng.choice(rows, count, replace=False))
        if splits[bot3[0]] == 2 and min(len(bot3), len(bot4)) > FIFTH_DECISION:
            fifth.extend((bot3[FIFTH_DECISION], bot4[FIFTH_DECISION]))

    rows = np.array(sampled + fifth, dtype=int)
    labels = data['bot'][rows] == 'improved'
    train, validation, test = [np.flatnonzero(splits[rows[:len(sampled)]] == part) for part in range(3)]
    fifth_indices = np.arange(len(sampled), len(rows))
    grids = grid_batch(data, rows)
    # fit channel scaling and pca on training frames only
    scale = np.sqrt(np.mean(grids[train] ** 2, axis=(0, 2, 3)))
    grids /= np.maximum(scale, 1e-7)[None, :, None, None]
    flat = grids.reshape(len(rows), -1)
    center, axes = pcaFit(flat[train])
    result = {
        name: fit_classifier(inputs, labels, train, validation, test, fifth_indices)
        for name, inputs in [('engineered', features[rows]), ('grid_pca', (flat - center) @ axes)]
    }
    result['test_frames_per_bot'] = len(test) // 2
    result['fifth_decision_pairs'] = len(fifth) // 2
    bot3, bot4 = np.array(fifth, dtype=int).reshape(-1, 2).T
    result['fifth_decision_features'] = {
        name: {'bot3_mean': float(features[bot3, i].mean()), 'bot4_mean': float(features[bot4, i].mean())}
        for i, name in enumerate(FEATURE_NAMES)
    } if len(fifth) else {}
    return result


def ridge_input(features, mean, scale):
    # use the training means and scales for new inputs
    return np.clip((features - mean) / scale, -8, 8)


def fit_regression(features, target, sets, results):
    # fit ridge and build the two state-blind baselines
    train, validation, test = sets
    scaler = Standardizer().fit(features[train])
    scaled = ridge_input(features, scaler.mean, scaler.scale)
    best_rmse = float('inf')
    for penalty in (.001, .01, .1):
        weights = ridgeFit(scaled[train], target[train], penalty * len(train))
        predictions = np.maximum(ridgePredict(scaled[validation], weights), 0)
        rmse = float(np.sqrt(np.mean((target[validation] - predictions) ** 2)))
        if rmse < best_rmse:
            best_rmse, best_penalty, best_weights = rmse, penalty, weights
    np.savez(results / 'ridge_model.npz', mean=scaler.mean, scale=scaler.scale, weights=best_weights)
    predictions = {
        'train_mean': np.full(len(test), target[train].mean()),
        'random_draw': np.random.default_rng(321).choice(target[train], len(test)),
        'ridge': np.maximum(ridgePredict(scaled[test], best_weights), 0),
    }
    return predictions, {'penalty_per_sample': best_penalty, 'validation_rmse': best_rmse}


def main():
    # run the episode comparisons and train the moves predictors
    from cnnModel import train_cnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    data, summary = load_or_generate(args.data)
    split, layout_groups = split_layouts(data['shipMasks'])
    splits = split[data['pairId']]
    features = stateFeatures(data, np.arange(len(splits)))
    episodes = group_episodes(data)
    classification = compare_states(data, features, episodes, splits)
    print('Episode and state comparisons finished.', flush=True)
    sets = tuple(np.flatnonzero((splits == part) & (data['bot'] == 'improved')) for part in range(3))
    target = data['movesRemaining']
    predictions, details = fit_regression(features, target, sets, args.results)
    predictions['cnn'], cnn_details = train_cnn(data, features, target, sets, args.results)
    test = sets[2]
    np.savez_compressed(args.results / 'test_predictions.npz', row=test, pair=data['pairId'][test],
                        actual=target[test], **predictions)
    comparison = {name: regressionMetrics(target[test], pred) for name, pred in predictions.items()}
    save_json(args.results / 'metrics.json', {
        'pairs': len(summary), 'distinct_layouts': int(len(np.unique(layout_groups))),
        'layout_counts': [int(len(np.unique(layout_groups[split == part]))) for part in range(3)],
        'frames_by_bot': {name: int((data['bot'] == name).sum()) for name in ('baseline', 'improved')},
        'length': compare_lengths(summary), 'classification': classification,
        'regression': {'frames': [len(rows) for rows in sets],
                       'ridge_validation': details, 'cnn_training': cnn_details,
                       'test': comparison},
    })
    print('Saved metrics, fitted models, and held-out predictions.', flush=True)


if __name__ == '__main__':
    main()
