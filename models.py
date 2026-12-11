import numpy as np

from evaluation import regressionMetrics
from state_features import grid_batch, stateFeatures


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
