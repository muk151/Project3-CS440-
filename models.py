import numpy as np

class Standardizer:
    def fit(self, x):
        # learn the feature means and scales from training data
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-10] = 1
        return self

    def transform(self, x):
        # apply the fitted feature scaling
        return (x - self.mean) / self.scale


def quadratic(x):
    # add feature squares and selected pairwise interactions
    columns = [x, x * x]
    key = [1, 3, 4, 5, 8, 9, 11]
    columns.extend((x[:, a:a + 1] * x[:, b:b + 1]
                    for i, a in enumerate(key) for b in key[i + 1:]))
    return np.column_stack(columns)


def ridgeFit(x, y, penalty):
    # solve ridge regression without penalizing the intercept
    design = np.column_stack([np.ones(len(x)), x])
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0
    return np.linalg.solve(design.T @ design + regularizer, design.T @ y)


def ridgePredict(x, weights):
    # predict with the fitted intercept and weights
    return np.column_stack([np.ones(len(x)), x]) @ weights


def logisticFit(x, y, penalty=1.0, steps=300):
    # fit penalized logistic weights with newton steps
    design = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(design.shape[1])
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0
    for _ in range(steps):
        scores = np.clip(design @ weights, -30, 30)
        probabilities = 1 / (1 + np.exp(-scores))
        gradient = design.T @ (probabilities - y) + regularizer @ weights
        curvature = probabilities * (1 - probabilities)
        hessian = design.T @ (design * curvature[:, None]) + regularizer
        change = np.linalg.solve(hessian, gradient)
        weights -= change
        if np.max(np.abs(change)) < 1e-7:
            break
    return weights


def logisticPredict(x, weights):
    # turn logistic scores into class probabilities
    scores = np.clip(np.column_stack([np.ones(len(x)), x]) @ weights, -30, 30)
    return 1 / (1 + np.exp(-scores))


def pcaFit(x, components=20, seed=7):
    # find the top components with randomized pca
    mean = x.mean(axis=0)
    centered = x - mean
    width = min(components + 10, min(centered.shape))
    rng = np.random.default_rng(seed)
    sketch = centered @ rng.standard_normal((centered.shape[1], width), dtype=centered.dtype)
    for _ in range(2):
        orthogonal, _ = np.linalg.qr(sketch, mode="reduced")
        sketch = centered @ (centered.T @ orthogonal)
    orthogonal, _ = np.linalg.qr(sketch, mode="reduced")
    small = orthogonal.T @ centered
    _, singular, right = np.linalg.svd(small, full_matrices=False)
    total = np.einsum('ij,ij->', centered, centered, dtype=np.float64)
    return mean, right[:components].T, singular[:components], total


def auc(y, score):
    # score the ranking and give tied scores half credit
    score = np.round(score, decimals=13)
    order = np.argsort(score, kind="stable")
    _, starts, counts = np.unique(score[order], return_index=True, return_counts=True)
    ranks = np.repeat(starts + (counts + 1) / 2, counts)
    positives = int(np.count_nonzero(y))
    return float((ranks[y[order] == 1].sum() - positives * (positives + 1) / 2)
                 / (positives * (len(y) - positives)))


def regressionMetrics(y, prediction):
    # measure prediction error in moves and explained variance
    error = y - prediction
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "r2": float(1 - np.sum(error * error) / np.sum((y - y.mean()) ** 2)),
    }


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
