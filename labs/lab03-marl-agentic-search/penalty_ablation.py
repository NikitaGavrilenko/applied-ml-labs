"""Retrain the validation-selected family with zero search cost in its training reward."""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from algorithms import MARL
from environment import SearchEnvironment
from experiment import RESULTS, episode, evaluate, load, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=RESULTS)
    out = parser.parse_args().results_dir
    selection = json.loads((out / 'selection.json').read_text(encoding='utf-8'))
    method = selection['winner']
    torch.set_num_threads(1)
    train_rows, train_labels = load('train')
    trained = {}
    timings = []
    for seed in selection['seeds']:
        start = time.perf_counter()
        model = MARL(method, 2, SearchEnvironment.OBS, SearchEnvironment.ACTIONS, seed, hidden=32)
        order = list(train_rows)
        random.Random(seed).shuffle(order)
        for row in order:
            episode(model, row, train_labels.get(row['qid'], {}), training=True, cost=0.0)
        trained[seed] = model
        timings.append({'seed': seed, 'training_seconds': time.perf_counter() - start})

    # Keep the original evaluation price and evaluate every seed without further selection.
    cases = []
    for split in ('test', 'application'):
        rows, labels = load(split)
        for seed, model in trained.items():
            cases.extend({'method': method, 'seed': seed, 'case': split, **row}
                         for row in evaluate(model, rows, labels))
    write_csv(out / 'penalty_ablation_predictions.csv', cases)
    write_csv(out / 'penalty_ablation_training.csv', timings)


if __name__ == '__main__':
    main()
