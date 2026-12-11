import numpy as np

from models import Standardizer, quadratic, ridgeFit, ridgePredict


def ridge_input(features, mean, scale, use_quadratic):
    # scale features and add quadratic terms when selected
    z = np.clip((features - mean) / scale, -8, 8)
    return quadratic(z) if use_quadratic else z


def fit_regression(features, target, sets, results):
    # fit both ridge models and choose the best on validation data
    train, val, test = sets
    scaler = Standardizer().fit(features[train])
    fits = {}
    predictions = {
        'train_mean': np.full(len(test), target[train].mean()),
        'random_draw': np.random.default_rng(321).choice(target[train], len(test)),
    }
    for name, use_quadratic in [('ridge', False), ('quadratic_ridge', True)]:
        z = ridge_input(features, scaler.mean, scaler.scale, use_quadratic)
        best = None
        for penalty in (.00001, .0001, .001, .01, .1, 1.):
            weights = ridgeFit(z[train], target[train], penalty * len(train))
            val_rmse = float(np.sqrt(np.mean((np.maximum(ridgePredict(z[val], weights), 0) - target[val]) ** 2)))
            if best is None or val_rmse < best['validation_rmse']:
                best = {'validation_rmse': val_rmse, 'penalty_per_sample': penalty, 'weights': weights}
        fits[name] = best
        predictions[name] = np.maximum(ridgePredict(z[test], best['weights']), 0)
    chosen = min(fits, key=lambda name: fits[name]['validation_rmse'])
    np.savez(results / 'ridge_model.npz', mean=scaler.mean, scale=scaler.scale,
             use_quadratic=chosen == 'quadratic_ridge', weights=fits[chosen]['weights'])
    details = {name: {key: value for key, value in fit.items() if key != 'weights'} for name, fit in fits.items()}
    return predictions, chosen, details
