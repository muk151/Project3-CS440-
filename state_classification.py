import numpy as np

from evaluation import interval
from models import Standardizer, auc, logisticFit, logisticPredict, pcaFit
from state_features import grid_batch


FEATURE_NAMES = ('open cells', 'entropy', 'normalized entropy', 'effective support',
                 'peak probability', 'expected BFS distance', 'BFS distance spread',
                 'BFS distance second moment', 'mass within 2', 'mass within 5',
                 'mass within 8', 'distance to peak', 'local degree', 'mass at probability ≥ .01')


def fit_classifier(x, labels, splits, selected, holdout_sets, groups):
    # select the logistic penalty and score unseen layouts
    train = selected[splits[selected] == 0]
    val = selected[splits[selected] == 1]
    scale = Standardizer().fit(x[train])
    z = scale.transform(x)
    best_auc = -np.inf
    for strength in (.0001, .001, .01, .1, 1):
        weights = logisticFit(z[train], labels[train], penalty=strength * len(train))
        score = auc(labels[val], logisticPredict(z[val], weights))
        if score > best_auc:
            best_auc, best_strength, best_weights = score, strength, weights
    scores = logisticPredict(z, best_weights)
    report = {'penalty_per_sample': best_strength, 'validation_auc': best_auc}
    for name, rows in holdout_sets.items():
        correct = ((scores[rows] >= .5) == labels[rows]).astype(float)
        report[name] = {'frames': len(rows), 'auc': auc(labels[rows], scores[rows]),
                        'accuracy_ci': interval(correct, groups[rows])}
    return report


def compare_states(data, features, episodes, splits, groups):
    # compare engineered features, pca grids, and both together
    rng = np.random.default_rng(131)
    # Hold out decision 0, whose paired beliefs should match exactly, and
    # index 5 for a comparison at equal decision depth.
    selected = []
    for rows in episodes:
        eligible = rows[~np.isin(data['decision'][rows], [0, 5])]
        selected.extend(rng.choice(eligible, min(len(eligible), 6), replace=False))
    selected = np.array(selected, dtype=int)
    initial, depth5 = [], []
    for base, improved in zip(episodes[::2], episodes[1::2]):
        if len(base) and len(improved) and splits[base[0]] == 2:
            initial.extend([base[0], improved[0]])
            if min(len(base), len(improved)) > 5:
                depth5.extend([base[5], improved[5]])
    all_rows = np.r_[selected, initial, depth5].astype(int)
    idx = np.arange(len(selected))
    holdouts = {'sampled': idx[splits[selected] == 2],
                'first_decision': np.arange(len(selected), len(selected) + len(initial)),
                'decision_5': np.arange(len(all_rows) - len(depth5), len(all_rows))}
    if any(len(rows) == 0 for rows in holdouts.values()):
        raise ValueError('Insufficient paired decision frames. Generate additional layouts.')
    label = (data['bot'][all_rows] == 'improved').astype(np.uint8)
    x = features[all_rows]
    raw = grid_batch(data, all_rows)
    fit_rows = idx[splits[selected] == 0]
    # Balance the contribution of the three grid channels using training data only.
    channel_scale = np.sqrt(np.mean(raw[fit_rows] ** 2, axis=(0, 2, 3)))
    raw /= np.maximum(channel_scale, 1e-7)[None, :, None, None]
    flat = raw.reshape(len(all_rows), -1)
    center, axes, singular, total = pcaFit(flat[fit_rows], components=32)
    pca = (flat - center) @ axes
    results = {name: fit_classifier(representation, label, splits[all_rows], idx, holdouts, groups[all_rows])
               for name, representation in [('engineered', x), ('grid_pca', pca),
                                            ('combined', np.column_stack((x, pca)))]}
    results['pca_variance_fraction'] = float(np.sum(singular ** 2) / total)
    base, improved = np.array(depth5).reshape(-1, 2).T
    results['depth5_features'] = {
        FEATURE_NAMES[i]: {'bot3_mean': float(features[base, i].mean()),
                           'bot4_mean': float(features[improved, i].mean()),
                           'bot4_minus_bot3_ci': interval(features[improved, i] - features[base, i], groups[base])}
        for i in (2, 4, 5, 10, 11)
    }
    return results
