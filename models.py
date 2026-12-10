import numpy as np

def stateFeatures(data, indices):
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
        features.append([len(p), entropy, normalizedEntropy, effective, p.max(), expected, spread, np.dot(p, d * d), p[d <= 2].sum(), p[d <= 5].sum(), p[d <= 8].sum(), gridD[maxCell], neighborDegree, np.sum(p[p >= 0.01]),])
    return np.asarray(features, dtype=float)

class Standardizer:
    def fit(self, x):
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-10] = 1
        return self

    def transform(self, x):
        return (x - self.mean) / self.scale

def quadratic(x):
    columns = [x, x * x]
    key = [1, 3, 4, 5, 8, 9, 11]
    columns.extend((x[:, a:a + 1] * x[:, b:b + 1]
                    for i, a in enumerate(key) for b in key[i + 1:]))
    return np.column_stack(columns)

def ridgeFit(x, y, penalty):
    design = np.column_stack([np.ones(len(x)), x])
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0
    return np.linalg.solve(design.T @ design + regularizer, design.T @ y)

def ridgePredict(x, weights):
    return np.column_stack([np.ones(len(x)), x]) @ weights

def logisticFit(x, y, penalty=1.0, steps=300):
    # Newton updates for L2-regularized logistic regression.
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
    scores = np.clip(np.column_stack([np.ones(len(x)), x]) @ weights, -30, 30)
    return 1 / (1 + np.exp(-scores))

def pcaFit(x, components=20, seed=7):
    mean = x.mean(axis=0)
    centered = x - mean
    width = min(components + 10, min(centered.shape))
    rng = np.random.default_rng(seed)
    sketch = centered @ rng.normal(size=(centered.shape[1], width))
    for _ in range(2):
        sketch = centered @ (centered.T @ sketch)
    orthogonal, _ = np.linalg.qr(sketch, mode="reduced")
    small = orthogonal.T @ centered
    _, singular, right = np.linalg.svd(small, full_matrices=False)
    total = np.sum(centered * centered)
    return mean, right[:components].T, singular[:components], total

def auc(y, score):
    positive = score[y == 1]
    negative = score[y == 0]
    return float(np.mean((positive[:, None] > negative[None, :]) + 0.5 * (positive[:, None] == negative[None, :])))

def regressionMetrics(y, prediction):
    error = y - prediction
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error * error))), "r2": float(1 - np.sum(error * error) / np.sum((y - y.mean()) ** 2))}