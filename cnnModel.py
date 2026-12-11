"""PyTorch regression on the same post-sensing rows as the ridge models."""

import copy

import numpy as np
import torch
from torch import nn

from models import Standardizer
from state_features import grid_batch


class RemainingMovesCNN(nn.Module):
    def __init__(self, feature_count):
        # build the grid encoder and remaining-moves predictor
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(4, 12, 3, padding=1, stride=2), nn.ReLU(),
            nn.Conv2d(12, 24, 3, padding=1, stride=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, padding=1, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(32 * 9 + feature_count, 64), nn.ReLU(),
                                  nn.Dropout(.1), nn.Linear(64, 1))

    def forward(self, grid, features):
        # combine the grid encoding and hand-built features
        return self.head(torch.cat((self.spatial(grid), features), dim=1)).squeeze(1)


def train_cnn(data, features, target, sets, results, *, epochs, threads):
    # train on bot 4 states and keep the best validation checkpoint
    if epochs < 1 or threads < 1:
        raise ValueError('epochs and threads must be positive.')
    torch.set_num_threads(threads)
    torch.manual_seed(72317)
    rng = np.random.default_rng(72317)
    train, valid, test = sets
    standardized = Standardizer().fit(features[train])
    x = np.clip(standardized.transform(features), -8, 8).astype(np.float32)
    target_mean = float(target[train].mean())
    target_std = max(float(target[train].std()), 1.)
    y = ((target - target_mean) / target_std).astype(np.float32)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RemainingMovesCNN(features.shape[1]).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    batch_size, patience = 128, 5
    history = []
    best_rmse = float('inf')

    def batches(rows):
        # build grid and feature tensors one batch at a time
        for start in range(0, len(rows), batch_size):
            ids = rows[start:start + batch_size]
            grid = torch.from_numpy(grid_batch(data, ids, use_distance=True))
            yield (grid.to(device=device, memory_format=torch.channels_last),
                   torch.from_numpy(x[ids]).to(device), torch.from_numpy(y[ids]).to(device))

    @torch.inference_mode()
    def evaluate(rows):
        # predict moves in their original units
        model.eval()
        prediction = np.concatenate([model(grid, aux).cpu().numpy() for grid, aux, _ in batches(rows)])
        return np.maximum(prediction * target_std + target_mean, 0)

    for epoch in range(1, epochs + 1):
        model.train()
        training_error = 0.0
        for grid, aux, expected in batches(rng.permutation(train)):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(grid, aux), expected)
            loss.backward()
            optimizer.step()
            training_error += float(loss.detach()) * len(expected)
        validation_rmse = float(np.sqrt(np.mean((evaluate(valid) - target[valid]) ** 2)))
        train_rmse = float(np.sqrt(training_error / len(train)) * target_std)
        history.append({'epoch': epoch, 'training_rmse': train_rmse, 'validation_rmse': validation_rmse})
        print(f'CNN epoch {epoch:02d}  train RMSE {train_rmse:.2f}  validation RMSE {validation_rmse:.2f}', flush=True)
        if validation_rmse < best_rmse:
            best_rmse, best_epoch = validation_rmse, epoch
            checkpoint = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(checkpoint)
    predictions = evaluate(test)
    torch.save({'model_state': model.cpu().state_dict(), 'feature_count': features.shape[1],
                'feature_mean': torch.from_numpy(standardized.mean),
                'feature_scale': torch.from_numpy(standardized.scale),
                'target_mean': target_mean, 'target_std': target_std}, results / 'cnn_model.pt')
    return predictions, {'device': device.type, 'torch_version': str(torch.__version__),
                         'best_epoch': best_epoch, 'validation_rmse': best_rmse, 'epochs': history}
