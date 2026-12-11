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


def pcaFit(x, components=32):
    # the top eigenvectors of the centered covariance give the pca axes
    mean = x.mean(axis=0)
    centered = x - mean
    covariance = centered.T @ centered / (len(centered) - 1)
    _, axes = np.linalg.eigh(covariance)
    return mean, axes[:, -components:][:, ::-1]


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
    # summarize the belief and how far the bot would have to walk
    features = []
    for index in indices:
        mask = data['shipMasks'][data['pairId'][index]].astype(bool)
        probability = data['probability'][index][mask].astype(float)
        distances = data['distanceMap'][index][mask].astype(float)
        positive = probability[probability > 0]
        entropy = -np.sum(positive * np.log(positive))
        expected = probability @ distances
        spread = np.sqrt(probability @ (distances - expected) ** 2)
        peak = probability.argmax()
        features.append([len(probability), entropy, probability[peak], expected,
                         spread, distances[peak], probability[distances <= 5].sum()])
    return np.asarray(features, dtype=float)
