from collections import deque

import numpy as np

from models import ridgePredict
from ridge import ridge_input
from ship import Ship
from state_features import stateFeatures

ALPHA = .1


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
