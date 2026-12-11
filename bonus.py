"""Compare value-guided and original Bot 4 moves on held-out layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evaluation import interval
from experiment_data import group_episodes, load_data, save_json, split_layouts
from lookahead import ALPHA, Layout, score_actions
from rollouts import new_bot, rollout, verify_full_episode, verify_one_step


def main():
    # run and summarize both paired bonus experiments
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--rollouts', type=int, default=64)
    args = parser.parse_args()
    if args.rollouts < 2:
        parser.error('--rollouts must be at least 2')
    with np.load(args.results / 'ridge_model.npz', allow_pickle=False) as archive:
        model = dict(archive)
    data = load_data(args.data)
    split, groups = split_layouts(data['shipMasks'])
    holdout = np.flatnonzero(split == 2)
    _, first = np.unique(groups[holdout], return_index=True)
    order = np.random.default_rng(1773).permutation(holdout[first])
    if len(order) < 2:
        parser.error('bonus requires at least two distinct held-out layouts')
    half = len(order) // 2
    one_step, complete = order[:half], order[half:]
    episodes = group_episodes(data)
    jobs = []
    for pair in one_step:
        depth = int(np.random.default_rng(271 + pair).choice([0, 4, 9, 14]))
        rows = episodes[2 * pair + 1]
        if depth < len(rows):
            row = rows[depth]
            jobs.append((int(pair), depth, data['shipMasks'][pair], data['position'][row],
                         data['probability'][row], model, args.rollouts))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        local = list(pool.map(verify_one_step, jobs))
        print(f'Completed paired one-step rollouts on {len(local)} states.', flush=True)
        full = list(pool.map(verify_full_episode, [(int(i), data['shipMasks'][i], model) for i in complete]))
        print(f'Completed {len(full)} paired full episodes.', flush=True)
    changed = [row for row in local if row['predicted_moves_saved'] > 0]
    local_gains = np.array([row['rollout_moves_saved'] for row in local])
    full_gains = np.array([row['moves_saved'] for row in full])
    save_json(args.results / 'bonus.json', {
        'evaluation_model': 'validation-selected ridge', 'one_step_eligible': len(local),
        'one_step_assigned_layouts': len(one_step), 'one_step_changed': len(changed),
        'rollouts_per_action': args.rollouts,
        'one_step_saved_ci': interval(local_gains, [row['pair'] for row in local]) if local else None,
        'changed_only_saved_ci': interval(np.array([row['rollout_moves_saved'] for row in changed]),
                                          [row['pair'] for row in changed]) if changed else None,
        'changed_mean_predicted_saved': float(np.mean([row['predicted_moves_saved'] for row in changed])) if changed else None,
        'full_bot4_mean': float(np.mean([row['bot4_moves'] for row in full])),
        'full_guided_mean': float(np.mean([row['guided_moves'] for row in full])),
        'full_moves_saved_ci': interval(full_gains, [row['pair'] for row in full]),
        'full_win_tie_loss': [int((full_gains > 0).sum()), int((full_gains == 0).sum()), int((full_gains < 0).sum())],
        'one_step': local, 'full_episode': full,
    })


if __name__ == '__main__':
    main()
