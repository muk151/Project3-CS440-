import json

import numpy as np

from episodeData import generateData
from ship import generateShip


def save_json(path, result):
    # write the experiment results as json
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_data(folder):
    # load arrays from the saved episode archive
    with np.load(folder / 'episodes.npz', allow_pickle=False) as archive:
        return dict(archive)


def load_or_generate(folder, pairs, size, generate_only):
    # reuse a complete dataset or record a fresh batch of games
    folder.mkdir(parents=True, exist_ok=True)
    episode_path = folder / 'episodes.npz'
    summary_path = folder / 'episode_totals.json'
    if episode_path.exists() and summary_path.exists():
        if generate_only:
            return None, None
        return load_data(folder), json.loads(summary_path.read_text(encoding='utf-8'))
    data, summary = generateData(pairs=pairs, size=size, shipFactory=generateShip)
    temporary = folder / 'episodes.pending.npz'
    np.savez_compressed(temporary, **data)
    save_json(summary_path, summary)
    temporary.replace(episode_path)
    return data, summary


def split_layouts(masks):
    # keep matching ship masks together in one split
    _, groups = np.unique(masks.reshape(len(masks), -1), axis=0, return_inverse=True)
    count = int(groups.max()) + 1
    if count < 10:
        raise ValueError('Use at least ten distinct ship layouts for training and evaluation.')
    order = np.random.default_rng(440312).permutation(count)
    split = np.empty(count, dtype=np.uint8)
    for part, ids in enumerate(np.split(order, [int(.6 * count), int(.8 * count)])):
        split[ids] = part
    return split[groups], groups


def group_episodes(data):
    # group frame indices by pair and bot, in decision order
    pairs = data['pairId']
    labels = (data['bot'] == 'improved').astype(np.uint8)
    keys = 2 * pairs + labels
    order = np.argsort(keys, kind='stable')
    edges = np.r_[0, np.cumsum(np.bincount(keys, minlength=2 * len(data['shipMasks'])))]
    return [order[start:end] for start, end in zip(edges[:-1], edges[1:])]
