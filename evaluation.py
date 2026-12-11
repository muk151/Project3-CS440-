import numpy as np


def interval(values, groups):
    # resample whole layouts for a paired confidence interval
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=values)
    samples = np.random.default_rng(712).integers(len(counts), size=(3000, len(counts)))
    means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return [float(np.mean(values)), *np.quantile(means, [.025, .975]).tolist()]


def regressionMetrics(y, prediction):
    # measure prediction error in moves and explained variance
    error = y - prediction
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "r2": float(1 - np.sum(error * error) / np.sum((y - y.mean()) ** 2)),
    }


def compare_lengths(summary, groups):
    # compare the bots on moves, readings, and combined cost
    report = {}
    for metric in ('Moves', 'Readings', 'Cost'):
        base, improved = [np.array([row[name + metric] if metric != 'Cost' else
                                    row[name + 'Moves'] + .5 * row[name + 'Readings']
                                    for row in summary]) for name in ('baseline', 'improved')]
        difference = base - improved
        report[metric.lower()] = {'bot3_mean': float(base.mean()), 'bot4_mean': float(improved.mean()),
                                  'bot4_saved_ci': interval(difference, groups),
                                  'percent_saved': float(100 * difference.mean() / base.mean()),
                                  'bot4_win_tie_loss': [int((difference > 0).sum()), int((difference == 0).sum()),
                                                        int((difference < 0).sum())]}
    return report
