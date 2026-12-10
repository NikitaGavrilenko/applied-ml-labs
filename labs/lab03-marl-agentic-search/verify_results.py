"""Recompute evaluation metrics from evidence IDs and qrels without importing the experiment."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import t

ROOT = Path(__file__).resolve().parent
METRICS = ('recall', 'hit', 'precision', 'searches')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(data):
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
    timing = json.loads((data / 'retrieval_full/timing.json').read_text(encoding='utf-8'))
    all_qids, all_texts = set(), set()
    splits = {}
    for path, expected in manifest['output_sha256'].items():
        assert digest(data / path) == expected, path
    for split, expected in zip(('train', 'validation', 'test', 'application'), (400, 100, 150, 100)):
        path = data / 'retrieval_full' / f'{split}.jsonl'
        assert digest(path) == timing['splits'][split]['sha256'], split
        topics = {r['qid']: r['query'] for r in jsonl(data / f'{split}.jsonl')}
        texts = {' '.join(query.casefold().split()) for query in topics.values()}
        assert len(topics) == expected and not all_qids.intersection(topics), split
        assert not all_texts.intersection(texts), split
        all_qids.update(topics)
        all_texts.update(texts)
        retrieval = jsonl(path)
        assert topics == {r['qid']: r['query'] for r in retrieval}, split
        labels = {qid: set() for qid in topics}
        for row in jsonl(data / f'{split}_qrels.jsonl'):
            if row['rel'] > 0:
                labels[row['qid']].add(row['docid'])
        splits[split] = (labels, retrieval)
    return splits


def check_predictions(rows, splits):
    groups, seen = defaultdict(list), defaultdict(set)
    candidate_sets = {}
    for split, (_, retrieval) in splits.items():
        for stress in (False, True):
            candidate_sets[split, stress] = {
                row['qid']: {h['id'] for v in row['variants'] for h in v['hits'][::2 if stress else 1]}
                for row in retrieval
            }
    for row in rows:
        method, case, seed, qid = (row[k] for k in ('method', 'case', 'seed', 'qid'))
        key = method, case, int(seed)
        split = 'test' if case.startswith('test') else case
        positives = splits[split][0][qid]
        evidence = row['evidence_ids'].split('|') if row['evidence_ids'] else []
        found = len(positives.intersection(evidence))
        searches, duplicates = int(row['searches']), int(row['duplicate_searches'])
        assert qid not in seen[key], (key, qid)
        seen[key].add(qid)
        assert len(set(evidence)) == len(evidence) <= searches <= 4, (key, qid)
        assert set(evidence) <= candidate_sets[split, case == 'test_stress'][qid], (key, qid)
        assert 0 <= duplicates <= searches // 2, (key, qid)
        expected = {'recall': found / max(1, len(positives)), 'hit': int(found > 0),
                    'precision': found / max(1, len(evidence)), 'searches': searches,
                    'selected': len(evidence), 'duplicate_searches': duplicates,
                    'reward': found - .02 * searches, 'invalid_actions': 0, 'mask_checks': 8}
        for field, value in expected.items():
            assert math.isclose(value, float(row[field]), abs_tol=1e-12), (key, qid, field)
        groups[key].append(expected)
    output = {}
    for key, records in groups.items():
        split = 'test' if key[1].startswith('test') else key[1]
        assert seen[key] == set(splits[split][0]), key
        output[key] = {'queries': len(records), **{
            f: (sum if f in ('invalid_actions', 'mask_checks') else statistics.mean)(r[f] for r in records)
            for f in records[0]
        }}
    return output


def describe(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    half = t.ppf(.975, len(values) - 1) * sd / math.sqrt(len(values)) if sd is not None else None
    return {'mean': mean, 'seed_sd': sd, 'ci95_low': mean - half if half is not None else None,
            'ci95_high': mean + half if half is not None else None}


def compare_replay(results, replay):
    for name in ('learning.csv', 'validation.csv', 'metrics.csv', 'predictions.csv',
                 'penalty_ablation_predictions.csv'):
        left, right = (csv_rows(d / name) for d in (results, replay))
        ignore = {'training_seconds', 'evaluation_seconds'}
        left_values, right_values = (
            [{k: v for k, v in row.items() if k not in ignore} for row in rows]
            for rows in (left, right)
        )
        assert left_values == right_values, name
    assert digest(results / 'selection.json') == digest(replay / 'selection.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--replay-dir', type=Path)
    parser.add_argument('--recreated-data', type=Path)
    args = parser.parse_args()
    results = args.results_dir
    data = ROOT / 'data'
    splits = load_data(data)
    selection = json.loads((results / 'selection.json').read_text(encoding='utf-8'))
    seeds = set(selection['seeds'])
    marls = {'reinforce', 'ia2c', 'ippo', 'iql', 'vdn', 'qmix', 'mappo', 'coma'}
    validation = defaultdict(dict)
    for row in csv_rows(results / 'validation.csv'):
        method, seed = row['method'], int(row['seed'])
        score = float(row['recall']) - .02 * float(row['searches'])
        assert seed not in validation[method] and math.isclose(score, float(row['selection_score']), abs_tol=1e-12)
        validation[method][seed] = score
    assert validation.keys() == marls | {'single_ppo'} and all(set(v) == seeds for v in validation.values())
    scores = {m: statistics.mean(v.values()) for m, v in validation.items()}
    winner = max(marls, key=scores.get)
    assert winner == selection['winner']

    predictions = csv_rows(results / 'predictions.csv')
    groups = check_predictions(predictions, splits)
    main_cases = {(m, c, s) for m in validation for c in ('test', 'application') for s in seeds}
    controls = {('equal_allocation', c, 0) for c in ('test', 'application')}
    sensitivity = {(winner, c, s) for c in ('test_no_communication', 'test_stress') for s in seeds}
    assert groups.keys() == main_cases | controls | sensitivity
    stored = {(r['method'], r['case'], int(r['seed'])): r for r in csv_rows(results / 'metrics.csv')}
    assert stored.keys() == groups.keys()
    for key, metrics in groups.items():
        for f, v in metrics.items():
            assert math.isclose(v, float(stored[key][f]), abs_tol=1e-12), (key, f)
    for row in csv_rows(results / 'summary_ci.csv'):
        group = [v for (m, c, _), v in groups.items() if (m, c) == (row['method'], row['case'])]
        if row['metric'] == 'evaluation_seconds':
            continue
        assert int(row['seed_count']) == len(group)
        assert int(row['queries_min']) == int(row['queries_max']) == group[0]['queries']
        for f, v in describe([r[row['metric']] for r in group]).items():
            assert (not row[f]) if v is None else math.isclose(v, float(row[f]), abs_tol=1e-12), (row, f)

    penalty_rows = csv_rows(results / 'penalty_ablation_predictions.csv')
    penalty = check_predictions(penalty_rows, splits)
    assert penalty.keys() == {(winner, c, s) for c in ('test', 'application') for s in seeds}
    stability = {}
    for label, base, alternative, case in (
        ('no_communication', 'test', groups, 'test_no_communication'),
        ('stress', 'test', groups, 'test_stress'),
        ('no_penalty_test', 'test', penalty, 'test'),
        ('no_penalty_application', 'application', penalty, 'application'),
    ):
        stability[label] = {}
        for metric in METRICS:
            values = [alternative[winner, case, seed][metric] for seed in sorted(seeds)]
            paired = [value - groups[winner, base, seed][metric] for value, seed in zip(values, sorted(seeds))]
            stability[label][metric] = {'absolute': describe(values), 'delta': describe(paired)}
    if args.replay_dir:
        compare_replay(results, args.replay_dir)
    recreated = None
    if args.recreated_data:
        other = load_data(args.recreated_data)
        a, b = [json.loads((d / 'retrieval_full/timing.json').read_text(encoding='utf-8'))
                for d in (data, args.recreated_data)]
        assert a['index_sha256'] == b['index_sha256'], 'index SHA-256'
        recreated = {}
        for split, (labels, retrieval) in splits.items():
            rerun_labels, rerun_retrieval = other[split]
            assert labels == rerun_labels and len(retrieval) == len(rerun_retrieval)
            for rows in (retrieval, rerun_retrieval):
                for row in rows:
                    for variant in row['variants']:
                        variant.pop('latency_s', None)
            assert retrieval == rerun_retrieval, split
            recreated[split] = len(retrieval)
    audit = {'winner': winner, 'validation_scores': scores, 'predictions_checked': len(predictions),
             'penalty_predictions_checked': len(penalty_rows), 'evaluation_groups': len(groups),
             'mask_checks': sum(r['mask_checks'] for r in groups.values()),
             'invalid_actions': sum(r['invalid_actions'] for r in groups.values()),
             'max_searches': max(int(r['searches']) for r in predictions + penalty_rows),
             'isolated_training_reproduced': bool(args.replay_dir),
             'recreated_queries_from_index': recreated, 'sensitivity': stability}
    (results / 'independent_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(f'Checked {len(predictions)} main and {len(penalty_rows)} penalty predictions; winner: {winner}.')


if __name__ == '__main__':
    main()
