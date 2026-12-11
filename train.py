"""Train and evaluate the post-sensing models."""

import argparse
from pathlib import Path

import numpy as np

from evaluation import compare_lengths, interval, regressionMetrics
from experiment_data import group_episodes, load_data, load_or_generate, save_json, split_layouts
from ridge import fit_regression, ridge_input
from state_classification import FEATURE_NAMES, compare_states, fit_classifier
from state_features import grid_batch, stateFeatures


def main():
    # run the episode comparisons and train the moves predictors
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
    args.results.mkdir(parents=True, exist_ok=True)
    data, summary = load_or_generate(args.data, args.pairs, args.size, args.generate_only)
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
