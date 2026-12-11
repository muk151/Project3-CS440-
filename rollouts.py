import math
import random

import numpy as np

from Bot4 import ImprovedB
from lookahead import ALPHA, Layout, score_actions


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
