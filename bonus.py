"""Compare value-guided and original Bot 4 moves on held-out layouts."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import random

import numpy as np

from Bot4 import ImprovedB
from models import ridgePredict, stateFeatures
from ship import Ship
from train import group_episodes, interval, load_data, ridge_input, save_json, split_layouts

ALPHA = .1
ROLLOUTS = 64


class Layout:
    def __init__(self, mask):
        # index the open cells and set up caches for this ship
        self.mask = mask
        self.cells = [tuple(map(int, point)) for point in np.argwhere(mask)]
        self.ship = Ship(self.cells, mask.shape, mask.shape[0])
        self.point = tuple(np.array(self.cells).T)
        self.lookup = {cell: index for index, cell in enumerate(self.cells)}
        self.neighbors = {cell: self.ship.openNeighbors(cell) for cell in self.cells}
        self.cache = {}
        self.distance_maps = {}
        self.likelihood_cache = {}
        coordinates = np.asarray(self.cells)
        self.coordinates = coordinates

    def distances(self, start):
        # cache bfs walking distances from a cell
        if start not in self.cache:
            distances = {start: 0}
            queue = deque([start])
            while queue:
                cell = queue.popleft()
                depth = distances[cell] + 1
                for neighbor in self.neighbors[cell]:
                    if neighbor not in distances:
                        distances[neighbor] = depth
                        queue.append(neighbor)
            self.cache[start] = distances
        return self.cache[start]

    def distance_map(self, start):
        # put walking distances from one cell on a grid
        if start not in self.distance_maps:
            grid = np.zeros_like(self.mask, dtype=np.uint16)
            grid[self.point] = [self.distances(start)[cell] for cell in self.cells]
            self.distance_maps[start] = grid
        return self.distance_maps[start]

    def likelihoods(self, action):
        # compute ping and miss chances for a possible reading location
        if action not in self.likelihood_cache:
            offsets = self.coordinates - action
            radius = np.hypot(offsets[:, 0], offsets[:, 1])
            log_ping = -ALPHA * (np.maximum(radius, 1) - 1)
            ping, no_ping = np.exp(log_ping), -np.expm1(log_ping)
            ping[self.lookup[action]] = 0
            self.likelihood_cache[action] = (ping, no_ping)
        return self.likelihood_cache[action]


def score_actions(layout, current, prior, natural, model):
    # rank destinations by travel plus expected moves after sensing
    available = np.flatnonzero(prior > 0)
    distance_map = layout.distance_map(current)
    distances = distance_map[layout.point]
    highest = available[np.argsort(-prior[available], kind='stable')[:6]]
    rate = prior / (distances + .5)
    best_rate = available[np.argsort(-rate[available], kind='stable')[:6]]
    candidates = np.unique(np.r_[highest, best_rate, layout.lookup[natural]])
    values = distances[candidates].astype(float)
    beliefs, maps, positions, destinations, branch_weights = [], [], [], [], []
    for i, index in enumerate(candidates):
        action = layout.cells[index]
        for likelihood in layout.likelihoods(action):
            joint = prior * likelihood
            weight = float(joint.sum())
            if weight > 0:
                grid = np.zeros_like(layout.mask, dtype=np.float32)
                grid[layout.point] = joint / weight
                beliefs.append(grid)
                maps.append(layout.distance_map(action))
                positions.append(action)
                destinations.append(i)
                branch_weights.append(weight)
        # The remaining outcome is Found, with zero continuation moves.
    if beliefs:
        branches = {'shipMasks': layout.mask[None], 'pairId': np.zeros(len(beliefs), dtype=int),
                    'probability': np.asarray(beliefs), 'distanceMap': np.asarray(maps),
                    'position': np.asarray(positions)}
        features = stateFeatures(branches, np.arange(len(beliefs)))
        design = ridge_input(features, model['mean'], model['scale'], bool(model['use_quadratic']))
        continuation = np.maximum(ridgePredict(design, model['weights']), 0)
        np.add.at(values, destinations, continuation * branch_weights)
    best = int(np.argmin(values))
    original = float(values[candidates == layout.lookup[natural]][0])
    gain = original - float(values[best])
    return (layout.cells[candidates[best]], gain) if gain > 1e-8 else (natural, 0.0)


def new_bot(layout, start, seed, posterior=None):
    # start bot 4 with its usual belief or a saved posterior
    bot = ImprovedB(layout.ship, start, alpha=ALPHA, rng=random.Random(seed))
    if posterior is not None:
        bot.logProbabilities = {layout.cells[i]: math.log(float(posterior[i]))
                                for i in np.flatnonzero(posterior > 0)}
    return bot


def rollout(bot, layout, lost, sensor_seed, model=None):
    # finish a search and count moves and policy overrides
    sensor = random.Random(sensor_seed)
    moves = changes = 0
    while True:
        reading = bot.detector.sense(bot.position, lost, sensor)
        if reading == 'Found':
            return moves, changes
        bot.updateKnowledge(reading)
        travel = layout.distances(bot.position)
        target = bot.chooseTarget(travel)
        if model is not None:
            belief = np.zeros(len(layout.cells))
            for cell, value in bot.logProbabilities.items():
                belief[layout.lookup[cell]] = math.exp(value)
            chosen, _ = score_actions(layout, bot.position, belief, target, model)
            changes += chosen != target
            target = chosen
        moves += travel[target]
        bot.position = target


def verify_one_step(job):
    # compare two first moves and let bot 4 finish both searches
    pair, depth, mask, position, belief, model, replications = job
    layout = Layout(mask)
    position = tuple(map(int, position))
    posterior = belief[layout.point].astype(float)
    posterior /= posterior.sum()
    seed = 4400700 + pair
    bot = new_bot(layout, position, seed, posterior)
    travel = layout.distances(position)
    natural = bot.chooseTarget(travel)
    proposal, gain = score_actions(layout, position, posterior, natural, model)
    result = {'pair': pair, 'decision': depth, 'natural': natural, 'proposal': proposal,
              'predicted_moves_saved': gain, 'rollout_moves_saved': 0.0}
    if proposal == natural:
        return result
    rng = np.random.default_rng(seed)
    particles = rng.choice(len(posterior), replications, p=posterior)
    seeds = rng.integers(1, 2**32, replications)
    prior = bot.logProbabilities
    samples = []
    for particle, seed in zip(particles, seeds):
        counts = []
        for action in (natural, proposal):
            bot.position = action
            bot.logProbabilities = prior
            bot.rng.seed(int(seed))
            moves, _ = rollout(bot, layout, layout.cells[particle], int(seed) + 2**32)
            counts.append(travel[action] + moves)
        samples.append(counts[0] - counts[1])
    result.update(rollout_moves_saved=float(np.mean(samples)),
                  rollout_standard_error=float(np.std(samples, ddof=1) / np.sqrt(replications)))
    return result


def verify_full_episode(job):
    # compare both policies from a fresh setup with paired seeds
    pair, mask, model = job
    layout = Layout(mask)
    setup = random.Random(4400900 + pair)
    start, lost = setup.sample(layout.cells, 2)
    tie_seed, sensor_seed = setup.getrandbits(64), setup.getrandbits(64)
    bot4, _ = rollout(new_bot(layout, start, tie_seed), layout, lost, sensor_seed)
    guided, changes = rollout(new_bot(layout, start, tie_seed), layout, lost, sensor_seed, model)
    return {'pair': pair, 'bot4_moves': bot4, 'guided_moves': guided, 'changes': changes,
            'moves_saved': bot4 - guided}


def main():
    # run and summarize both paired bonus experiments
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    with np.load(args.results / 'ridge_model.npz', allow_pickle=False) as archive:
        model = dict(archive)
    data = load_data(args.data)
    split, groups = split_layouts(data['shipMasks'])
    holdout = np.flatnonzero(split == 2)
    _, first = np.unique(groups[holdout], return_index=True)
    order = np.random.default_rng(1773).permutation(holdout[first])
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
                         data['probability'][row], model, ROLLOUTS))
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
        'rollouts_per_action': ROLLOUTS,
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
