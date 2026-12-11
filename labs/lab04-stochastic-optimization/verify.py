"""Independent arithmetic and correspondence checks against the saved pair predictions."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from itertools import product
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import t
from sklearn.metrics import f1_score, ndcg_score

from prepare import CFG, ROOT, build, json_rows, save, sha

R = ROOT / "results"


def read(path):
    with (R / path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def group(rows, *columns):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[c] for c in columns)].append(row)
    return result


def near(value, expected, tolerance=1e-10):
    assert np.isclose(float(value), float(expected), rtol=0, atol=tolerance), (value, expected)


def keys(rows):
    return {(r["qid"], d["id"]): d["rel"] for r in rows for d in r["docs"]}


def datasets():
    root = ROOT / "data"
    before = json.loads((root / "passport.json").read_text(encoding="utf-8"))
    split_rows = {}
    for split, digest in before["split_sha256"].items():
        name = f"{split}.jsonl.gz"
        assert sha(root / name) == digest
        with gzip.open(root / name, "rt", encoding="utf-8") as stream:
            split_rows[split] = [json.loads(row) for row in stream]
        rows = split_rows[split]
        assert len({r["qid"] for r in rows}) == before["stats"][split]["queries"] == len(rows)
        pairs = keys(rows)
        assert len(pairs) == before["stats"][split]["pairs"]
        assert Counter(str(x) for x in pairs.values()) == before["stats"][split]["classes"]
    with tempfile.TemporaryDirectory(prefix="lab04-data-replay-") as directory:
        rebuilt = Path(directory)
        build(rebuilt)
        assert sha(rebuilt / "passport.json") == sha(root / "passport.json")
        for split, digest in before["split_sha256"].items():
            assert sha(rebuilt / f"{split}.jsonl.gz") == digest
    return split_rows


def classifier(sets):
    pair_truth = keys(sets["test"])
    by_run = group(read("test_pairs.csv"), "method", "seed")
    logged = {(r["method"], r["seed"]): r for r in read("test_runs.csv")}
    c = CFG["main"]
    expected = {(m, str(s)) for m, s in product(c["methods"], c["seeds"])}
    assert set(by_run) == set(logged) == expected
    values = defaultdict(list)
    for key, rows in by_run.items():
        assert {(r["qid"],r["docid"]): int(r["label"]) for r in rows} == pair_truth
        v = f1_score([int(r["label"]) for r in rows], [float(r["logit"]) >= 0 for r in rows],
                     average="macro")
        near(v, logged[key]["test_f1"])
        values[key[0]].append(v)
    for row in read("comparison.csv"):
        method = row["method"]
        vals = values[method]
        mean, sd = np.mean(vals), np.std(vals, ddof=1)
        w = t.ppf(.975, len(vals)-1) * sd / np.sqrt(len(vals))
        for field, v in (("mean",mean),("sd",sd),("low",mean-w),("high",mean+w)):
            near(row[field],v)
        matched = [r for (m, _), r in logged.items() if m == method]
        hit = [r for r in matched if r["threshold_step"]]
        assert len(hit) == int(row["reached"])
        assert sum(r["unstable"] == "True" for r in matched) == int(row["unstable"])
        if hit:
            for field, src in (("steps_to_target", "threshold_step"), ("seconds_to_target", "threshold_seconds")):
                near(row[field], np.median([float(r[src]) for r in hit]))
        for field, src in (("train_seconds","train_seconds"), ("rss_mib","rss_observed_peak_mib"),
                           ("state_kib","tensor_state_kib")):
            near(row[field], np.median([float(r[src]) for r in matched]))
    all_runs = read("runs.csv")
    combinations = group(all_runs, "method", "variant", "lr", "batch", "decay", "regime")
    assert len(combinations) == 112 and len(all_runs) == 560
    assert all({int(row["seed"]) for row in rows} == set(c["seeds"]) for rows in combinations.values())
    assert all(int(r["steps"]) == c["steps"] for r in all_runs if r["validation_f1"])
    selection = json.loads((R / "selection.json").read_text(encoding="utf-8"))
    for m in c["methods"]:
        grid = [r for r in read("lr_grid.csv") if r["method"] == m and int(r["unstable"]) <= 1]
        optimum = max(grid, key=lambda a: (float(a["mean"]), -float(a["lr"])))
        near(optimum["lr"], selection["validation"][m]["lr"])
        near(optimum["mean"], selection["validation"][m]["mean"])
    validations = selection["validation"]
    best_mean = max(v["mean"] for v in validations.values())
    approved = [v for v in validations.values() if best_mean-v["mean"] <= c["quality_margin"]]
    optimum = min(approved, key=lambda v: (v["penalized_steps"],v["sd"],v["train_seconds"],v["state_kib"],v["method"]))
    assert optimum["method"] == selection["selected_method"]
    return len(by_run)


def transfer(sets):
    metrics = ["ndcg5","recall5","recall10","mrr10"]
    report = read("transfer/comparison.csv")
    scored = group(read("transfer/test_pairs.csv"),"method","seed","qid")
    logged = {(r["method"],r["seed"],r["qid"]): r for r in read("transfer/test_queries.csv")}
    assert set(scored) == set(logged)
    grouping = group(read("transfer/test_pairs.csv"),"method","seed")
    assert len(grouping) == 2*len(CFG["transfer"]["seeds"])
    for pairs in grouping.values():
        assert {(r["qid"],r["docid"]): int(r["label"]) for r in pairs} == keys(sets["test"])
    all_scores = {}
    for key, rows in scored.items():
        ranked = sorted(rows, key=lambda r: (-float(r["score"]),r["docid"]))
        y = np.array([int(r["label"]) for r in ranked])
        n = len(y)
        values = [ndcg_score(y[None,:],np.arange(n,0,-1)[None,:],k=5),
                  float(y[:5].sum()/y.sum()),float(y[:10].sum()/y.sum()),
                  1/(np.argmax(y[:10])+1) if y[:10].any() else 0.]
        all_scores[key] = dict(zip(metrics, values))
        for m,v in zip(metrics,values):
            near(logged[key][m],v)
    qids = sorted(row["qid"] for row in sets["test"])
    seeds = list(map(str,CFG["transfer"]["seeds"]))
    selection = json.loads((R / "transfer/selection.json").read_text(encoding="utf-8"))
    winners = {}
    c = CFG["transfer"]
    tuning_runs = read("transfer/lr_tuning_runs.csv")
    tune_keys = {(m,str(lr),str(seed)) for m, lr, seed in
                 product(selection["lr"],c["lr"],c["tune_seeds"])}
    tuning_by_query = group(read("transfer/lr_tuning_queries.csv"),"method","lr","seed")
    tuning_by_run = {(r["method"],r["lr"],r["seed"]):r for r in tuning_runs}
    assert set(tuning_by_run) == set(tuning_by_query) == tune_keys
    pair_manifest = json.loads((R / "transfer/pair_manifest.json").read_text(encoding="utf-8"))
    tune_ids = {r["qid"] for r in pair_manifest["validation"]}
    assert len(tune_ids) == CFG["data"]["transfer_validation_queries"]
    for key, rows in tuning_by_query.items():
        assert {r["qid"] for r in rows} == tune_ids and len(rows) == len(tune_ids)
        for metric in metrics:
            near(tuning_by_run[key][metric], np.mean([float(r[metric]) for r in rows]))
    train, val, test = (keys(sets[s]) for s in ("train","validation","test"))
    assert {(r["qid"],r["docid"]): r["label"] for r in pair_manifest["validation"]}.items() <= val.items()
    for seed, rows in pair_manifest["training"].items():
        assert int(seed) in c["seeds"]+c["tune_seeds"]
        assert len(rows) == c["steps"]*c["batch"]
        train_keys = {(r["qid"],r["docid"]):r["label"] for r in rows}
        assert train_keys.items() <= train.items()
        assert train_keys.keys().isdisjoint(test.keys())
    test_logs = group(read("transfer/training_steps.csv"),"method","seed")
    assert set(test_logs) == set(grouping)
    for (method, seed), rows in test_logs.items():
        assert [int(r["step"]) for r in rows] == list(range(1,c["steps"]+1))
        for index,row in enumerate(rows):
            batch = pair_manifest["training"][seed][index*c["batch"]:(index+1)*c["batch"]]
            assert int(row["examples"]) == len(batch)
            assert int(row["tokens"]) == sum(x["input_tokens"] for x in batch)
            near(row["lr"],selection["lr"][method])
    for (method,), rows in group(tuning_runs, "method").items():
        local = group(rows,"lr")
        best = max(local, key=lambda key: (np.mean([float(r["ndcg5"]) for r in local[key]]), -float(key[0])))
        winners[method] = float(best[0])
    assert selection["lr"] == winners
    rng = np.random.default_rng(20261210)
    reps = CFG["transfer"]["bootstrap"]
    bs = rng.integers(len(seeds), size=(reps,len(seeds)))
    bq = rng.integers(len(qids), size=(reps,len(qids)))
    for row in report:
        m = row["metric"]
        winner, control = row["selected"],row["baseline"]
        w = np.array([[all_scores[winner,s,q][m] for q in qids] for s in seeds])
        b = np.array([[all_scores[control,s,q][m] for q in qids] for s in seeds])
        delta = w-b
        effect = [delta[np.ix_(bs[i],bq[i])].mean() for i in range(reps)]
        lo, hi = np.percentile(effect, [2.5,97.5])
        for k,v in (("selected_mean",w.mean()),("baseline_mean",b.mean()),("delta",delta.mean()),("low",lo),("high",hi)):
            near(row[k],v)
    return len(scored)


def near_validation_sensitivity():
    """Repeat the LR selection after omitting the two near-matching validation queries."""
    from experiment import features, grouped_summary, run
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    c = CFG["main"]
    audit = json.loads((R / "data_audit.json").read_text(encoding="utf-8"))
    suspicious = {p["right"] for p in audit["examples"]["train:validation"]["queries"]}
    arrays, lengths = features(ROOT / "data")
    validation = json_rows(ROOT / "data/validation.jsonl.gz")
    keep = torch.tensor([r["qid"] not in suspicious for r in validation for d in r["docs"]])
    arrays["validation"] = tuple(a[keep] for a in arrays["validation"])
    recovered = []
    for method, lr, seed in product(c["methods"], c["lr"], c["seeds"]):
        row, *_ = run(arrays, lengths, method, seed, lr, c["batch"], c["decay"], "clean_validation")
        recovered.append(row)
    summaries = grouped_summary(recovered, "validation_f1")
    original = json.loads((R / "selection.json").read_text(encoding="utf-8"))
    transfer_manifest = json.loads((R / "transfer/pair_manifest.json").read_text(encoding="utf-8"))
    clean = {m: max((r for r in summaries if r["method"] == m and r["unstable"] <= 1),
                    key=lambda r: (r["mean"], -r["lr"])) for m in c["methods"]}
    best = max(v["mean"] for v in clean.values())
    shortlist = [v for v in clean.values() if best-v["mean"] <= c["quality_margin"]]
    selected = min(shortlist, key=lambda v: (v["penalized_steps"],v["sd"],v["train_seconds"],
                                             v["state_kib"],v["method"]))
    result = dict(omitted_queries=sorted(suspicious), omitted_pairs=int((~keep).sum()),
                  overlaps_transfer_validation=len(suspicious & {r["qid"] for r in transfer_manifest["validation"]}),
                  repeated_runs=len(recovered), original_method=original["selected_method"],
                  clean_method=selected["method"], original_lr=original["selected_lr"], clean_lr=selected["lr"],
                  validation={m: dict(original_lr=original["validation"][m]["lr"],
                                      clean_lr=clean[m]["lr"], clean_f1=clean[m]["mean"]) for m in c["methods"]})
    save(R / "near_validation_check.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--near-validation", action="store_true")
    args = parser.parse_args()
    if args.near_validation:
        near_validation_sensitivity()
    else:
        data = datasets()
        main_n, transfer_n = classifier(data), transfer(data)
        artifact = dict(rebuilt_split_hashes=True, independently_scored_classifier_runs=main_n,
                        independently_scored_transfer_query_seed_method_cells=transfer_n,
                        verified_test_means_and_intervals=True, verified_validation_selections=True)
        save(R / "independent_checks.json", artifact)
        print(artifact)

