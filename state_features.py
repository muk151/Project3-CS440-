import numpy as np


def grid_batch(data, rows, use_distance=False):
    # encode the ship, belief, and bot position as grid channels
    masks = data['shipMasks'][data['pairId'][rows]]
    n, h, w = masks.shape
    grid = np.zeros((n, 3 + use_distance, h, w), dtype=np.float32)
    grid[:, 0] = masks
    grid[:, 1] = np.sqrt(data['probability'][rows])
    r, c = data['position'][rows].T
    grid[np.arange(n), 2, r, c] = 1
    if use_distance:
        grid[:, 3] = data['distanceMap'][rows] / (h + w)
    return grid


def stateFeatures(data, indices):
    # summarize the posterior and walking distances for each state
    features = []
    for index in indices:
        mask = data["shipMasks"][data["pairId"][index]].astype(bool)
        p = data["probability"][index][mask].astype(float)
        d = data["distanceMap"][index][mask].astype(float)
        row, col = map(int, data["position"][index])
        gridP = data["probability"][index]
        gridD = data["distanceMap"][index]
        positive = p[p > 0]
        entropy = -np.sum(positive * np.log(positive))
        normalizedEntropy = entropy / np.log(len(p)) if len(p) > 1 else 0.0
        effective = 1 / np.sum(p * p)
        expected = np.dot(p, d)
        spread = np.sqrt(np.dot(p, (d - expected) ** 2))
        maxCell = np.unravel_index(np.argmax(gridP), gridP.shape)
        neighborDegree = sum(mask[r, c] for r, c in (
            (row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1])
        features.append([
            len(p), entropy, normalizedEntropy, effective, p.max(), expected, spread,
            np.dot(p, d * d), p[d <= 2].sum(), p[d <= 5].sum(), p[d <= 8].sum(),
            gridD[maxCell], neighborDegree, p[p >= .01].sum(),
        ])
    return np.asarray(features, dtype=float)


def recordsToDataset(states, shipMasks, size):
    # pack the recorded fields into arrays
    schema = {
        "pairId": (np.int32, (-1,)), "bot": (None, (-1,)), "position": (np.int16, (-1, 2)),
        "probability": (np.float32, (-1, size, size)), "distanceMap": (np.uint16, (-1, size, size)),
        "movesSoFar": (np.int32, (-1,)), "decision": (np.int32, (-1,)), "movesRemaining": (np.int32, (-1,)),
    }
    dataset = {key: np.asarray([state[key] for state in states], dtype=dtype).reshape(shape)
               for key, (dtype, shape) in schema.items()}
    dataset["shipMasks"] = np.asarray(shipMasks, dtype=np.uint8).reshape((-1, size, size))
    return dataset
