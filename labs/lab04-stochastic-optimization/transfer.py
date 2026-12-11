"""Paired LoRA optimizer transfer to the unchanged lab 1 model and task."""
import argparse
import csv
from collections import defaultdict
import gc
import gzip
import importlib.metadata
import json
import math
import os
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimizers import optimizer_for
from prepare import CFG, LAB1, ROOT, json_rows, order_key, save, sha

# Keep lab 1 prompt, token budgeting, label logits, and training pair rule verbatim.
sys.path.insert(0, str(LAB1 / "src"))
from peft_experiment import batch_tensor, encode_pair, logits, pairs, select_train

C = CFG["transfer"]
DEVICE = torch.device("cuda")
MODEL_PATH = LAB1 / "models/Qwen2.5-0.5B-Instruct"
METRICS = ("ndcg5", "recall5", "recall10", "mrr10")


def per_query(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["qid"]].append(r)
    result = []
    for qid, rows in sorted(groups.items()):
        y = [r["label"] for r in sorted(rows, key=lambda x: (-x["score"], x["docid"]))]
        positives = sum(y)
        assert positives
        dcg = sum(rel / math.log2(rank+2) for rank, rel in enumerate(y[:5]))
        ideal = sum(1 / math.log2(rank+2) for rank in range(min(5, positives)))
        rr = next((1/(rank+1) for rank, rel in enumerate(y[:10]) if rel), 0.)
        result.append(dict(qid=qid, ndcg5=dcg/ideal, recall5=sum(y[:5])/positives,
                           recall10=sum(y[:10])/positives, mrr10=rr))
    return result


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def identify(items):
    return [{k: d[k] for k in ("qid", "docid", "label", "input_tokens", "passage_truncated")} for d in items]


def score(model, tokenizer, items, label_ids):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(items), C["eval_batch"]):
            batch = items[start:start+C["eval_batch"]]
            binary = logits(model, batch_tensor(batch, tokenizer, DEVICE), label_ids)
            margins = (binary[:, 1] - binary[:, 0]).cpu().tolist()
            if not all(math.isfinite(x) for x in margins):
                raise FloatingPointError("Nonfinite relevance scores")
            result.extend(dict(row, score=margin) for row, margin in zip(identify(batch), margins))
    return result, per_query(result)


def train(model, tokenizer, items, method, lr, seed, label_ids):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wrapped = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8,
                             lora_alpha=16, lora_dropout=0., target_modules=["q_proj", "v_proj"], bias="none"))
    wrapped.train()
    params = [p for p in wrapped.parameters() if p.requires_grad]
    optimizer = optimizer_for(method, params, lr, C["decay"])
    torch.cuda.reset_peak_memory_stats()
    initial_rss = torch.cuda.memory_allocated()
    training = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(C["steps"]):
        batch = items[i*C["batch"]:(i+1)*C["batch"]]
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits(wrapped, batch_tensor(batch, tokenizer, DEVICE), label_ids),
                               torch.tensor([x["label"] for x in batch], device=DEVICE))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        training.append(dict(step=i+1, loss=float(loss.detach()), grad_norm=float(grad),
                             examples=len(batch), tokens=sum(x["input_tokens"] for x in batch)))
    torch.cuda.synchronize()
    runtime = dict(train_seconds=time.perf_counter()-start,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   initial_allocated_mib=initial_rss/2**20,
                   trainable_parameters=sum(p.numel() for p in params))
    return wrapped, training, runtime


def bootstrap(final, winner, baseline):
    by_run = {(r["method"], r["seed"]): r["queries"] for r in final}
    qids = [r["qid"] for r in by_run[winner, C["seeds"][0]]]
    for v in by_run.values():
        assert [x["qid"] for x in v] == qids
    shape = len(C["seeds"]), len(qids)
    rng = np.random.default_rng(20261210)
    seed_ind = rng.integers(shape[0], size=(C["bootstrap"], shape[0], 1))
    query_ind = rng.integers(shape[1], size=(C["bootstrap"], 1, shape[1]))
    report = []
    for metric in METRICS:
        picked = np.array([[x[metric] for x in by_run[winner, s]] for s in C["seeds"]])
        control = np.array([[x[metric] for x in by_run[baseline, s]] for s in C["seeds"]])
        delta = picked-control
        sampling = delta[seed_ind, query_ind].mean(axis=(1, 2))
        low, high = map(float, np.quantile(sampling, [.025,.975]))
        report.append(dict(metric=metric, selected=winner, baseline=baseline, selected_mean=float(picked.mean()),
                           baseline_mean=float(control.mean()), delta=float(delta.mean()), low=low, high=high,
                           selected_seed_sd=float(picked.mean(axis=1).std(ddof=1)),
                           baseline_seed_sd=float(control.mean(axis=1).std(ddof=1)),
                           queries=shape[1], seeds=shape[0]))
    return report


def transfer(out, comparison, resume=False):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available()
    out.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data"
    manifest = json.loads((data / "passport.json").read_text(encoding="utf-8"))
    for s, digest in manifest["split_sha256"].items():
        assert sha(data / f"{s}.jsonl.gz") == digest
    excluded = set(manifest["transfer_train_excluded_qids"])
    train_rows = [r for r in json_rows(data / "train.jsonl.gz") if r["qid"] not in excluded]
    vali_rows = sorted(json_rows(data / "validation.jsonl.gz"),
                       key=lambda r: order_key(r["qid"], "lab04-transfer-validation"))[:CFG["data"]["transfer_validation_queries"]]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    tokenizer.padding_side = "left"
    label_ids = [tokenizer.encode(c, add_special_tokens=False) for c in "01"]
    assert all(len(x) == 1 for x in label_ids)
    label_ids = [x[0] for x in label_ids]

    def encode(raw):
        return [encode_pair(tokenizer, p, C["max_tokens"]) for p in raw]

    train_sets = {}
    for seed in sorted(set(C["seeds"] + C["tune_seeds"])):
        n_queries = C["steps"] * C["batch"] // 2
        fixed_queries = random.Random(seed).sample(train_rows, n_queries)
        train_sets[seed] = encode(select_train(fixed_queries, seed))
        assert len(train_sets[seed]) == C["steps"] * C["batch"]
    validation = encode(pairs(vali_rows))
    validation.sort(key=lambda x: (x["input_tokens"], x["qid"], x["docid"]))
    save(out / "pair_manifest.json", dict(training={seed: identify(items) for seed, items in train_sets.items()},
                                          validation=identify(validation)))
    print("Transfer validation prepared", len(vali_rows), len(validation), flush=True)

    while not comparison.is_file():
        time.sleep(2)
    comparison_data = json.loads(comparison.read_text(encoding="utf-8"))
    winner = comparison_data["selected_method"]
    baseline = "AdamW"
    if winner == baseline:
        candidates = [m for m in comparison_data["validation"] if m != winner]
        baseline = max(candidates, key=lambda m: (comparison_data["validation"][m]["mean"], m))
    model_hash = sha(MODEL_PATH / "model.safetensors")
    assert model_hash == "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
    cfg1 = json.loads((LAB1 / "configs/peft.json").read_text(encoding="utf-8"))
    metadata = dict(model=cfg1["model_id"], revision=cfg1["revision"], weight_sha256=model_hash,
                                   tokenizer_sha256=sha(MODEL_PATH / "tokenizer.json"),
                                   python=sys.version, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                                   label_ids=label_ids, comparison_sha256=sha(comparison),
                                   config_sha256=sha(ROOT / "protocol.json"), precision="float32, SDPA, deterministic",
                                   packages={k: importlib.metadata.version(k) for k in
                                             ("torch","transformers","peft","accelerate","numpy")})
    if resume:
        assert json.loads((out / "runtime.json").read_text(encoding="utf-8")) == metadata
    else:
        save(out / "runtime.json", metadata)

    def prior_rows(name):
        path = out / name
        if resume and path.is_file():
            with path.open(newline="", encoding="utf-8") as file:
                return list(csv.DictReader(file))
        return []

    previous = {(r["method"], int(r["seed"])): r
                for name in ("test_runs.csv", "recovery_reference.csv") for r in prior_rows(name)}
    checkpoints = out / ".checkpoints"
    checkpoints.mkdir(exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, local_files_only=True,
              torch_dtype=torch.float32, attn_implementation="sdpa").to(DEVICE)
    model.config.use_cache = False

    def frozen_parameters():
        return {name: (id(p), p._version) for name, p in model.named_parameters()}

    frozen = frozen_parameters()

    def execute(method, lr, seed, eval_items, stage):
        model.eval()
        wrapped, training, runtime = train(model, tokenizer, train_sets[seed], method, lr, seed, label_ids)
        predictions, queries = score(wrapped, tokenizer, eval_items, label_ids)
        model_id = wrapped.unload()
        assert model_id is model and frozen_parameters() == frozen
        if hasattr(model, "peft_config"):
            del model.peft_config
        del wrapped
        gc.collect()
        outrow = dict(method=method, lr=lr, seed=seed, stage=stage, **runtime,
                      **{k: float(np.mean([x[k] for x in queries])) for k in METRICS})
        print(stage, method, lr, seed, round(outrow["ndcg5"], 5), round(runtime["train_seconds"], 1), flush=True)
        return outrow, training, predictions, queries

    tuning, tune_queries, logs = [], [], []
    if resume:
        tuning = [dict(r, lr=float(r["lr"]), seed=int(r["seed"]), ndcg5=float(r["ndcg5"]))
                  for r in prior_rows("lr_tuning_runs.csv")]
        expected = {(m, lr, s) for m in (winner, baseline) for lr in C["lr"] for s in C["tune_seeds"]}
        assert {(r["method"], r["lr"], r["seed"]) for r in tuning} == expected
        assert len(tuning) == len(expected)
    else:
        for method in (winner, baseline):
            for lr in C["lr"]:
                for seed in C["tune_seeds"]:
                    row, training, _, queries = execute(method, lr, seed, validation, "validation")
                    tuning.append(row)
                    tune_queries.extend(dict(method=method, lr=lr, seed=seed, **q) for q in queries)
                    logs.extend(dict(method=method, lr=lr, seed=seed, stage="validation", **x) for x in training)
        write_csv(out / "lr_tuning_runs.csv", tuning)
        write_csv(out / "lr_tuning_queries.csv", tune_queries)
        write_csv(out / "validation_training_steps.csv", logs)
    logs = []
    search = {method: [{"lr": lr, "mean_ndcg5": float(np.mean([r["ndcg5"] for r in tuning
                        if r["method"] == method and r["lr"] == lr]))} for lr in C["lr"]]
              for method in (winner, baseline)}
    choices = {method: max(rows, key=lambda r: (r["mean_ndcg5"], -r["lr"]))["lr"] for method, rows in search.items()}
    selection = dict(selected_method=winner, baseline=baseline, lr=choices,
                     scoring="mean validation nDCG@5", historical_baseline="AdamW", grid=search)
    if resume:
        assert json.loads((out / "selection.json").read_text(encoding="utf-8")) == selection
    else:
        save(out / "selection.json", selection)
    test = encode(pairs(json_rows(data / "test.jsonl.gz")))
    test.sort(key=lambda x: (x["input_tokens"], x["qid"], x["docid"]))
    test_manifest = identify(test)
    if resume:
        assert json.loads((out / "test_input_manifest.json").read_text(encoding="utf-8")) == test_manifest
    else:
        save(out / "test_input_manifest.json", test_manifest)
    fingerprint = dict(runtime=metadata, selection=selection, input_hash=sha(out / "test_input_manifest.json"),
                       training_hash=sha(out / "pair_manifest.json"))
    final, test_pairs, test_queries = [], [], []
    reproduced = 0
    example = None
    for seed in C["seeds"]:
        # Alternate order to distribute run-order effects equally within each pair.
        methods = (winner, baseline) if C["seeds"].index(seed) % 2 == 0 else (baseline, winner)
        for method in methods:
            checkpoint = checkpoints / f"{method}-{seed}.json.gz"
            if resume and checkpoint.is_file():
                with gzip.open(checkpoint, "rt", encoding="utf-8") as stream:
                    saved = json.load(stream)
                assert saved["fingerprint"] == fingerprint
                row, training, pred, queries = saved["run"]
            else:
                row, training, pred, queries = execute(method, choices[method], seed, test, "test")
                tmp = checkpoint.with_suffix(".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8") as stream:
                    json.dump(dict(fingerprint=fingerprint, run=(row, training, pred, queries)), stream, allow_nan=False)
                tmp.replace(checkpoint)
            if (method, seed) in previous:
                assert all(abs(row[k]-float(previous[method, seed][k])) <= 1e-10 for k in METRICS)
                reproduced += 1
            final.append(dict(row, queries=queries))
            test_pairs.extend(dict(method=method, seed=seed, **x) for x in pred)
            test_queries.extend(dict(method=method, seed=seed, **x) for x in queries)
            logs.extend(dict(method=method, lr=choices[method], seed=seed, stage="test", **x) for x in training)
            if example is None:
                example = training, pred
        write_csv(out / "test_runs.csv", [{k: v for k, v in r.items() if k != "queries"} for r in final])
    write_csv(out / "training_steps.csv", logs)
    write_csv(out / "test_pairs.csv", test_pairs)
    write_csv(out / "test_queries.csv", test_queries)
    write_csv(out / "comparison.csv", bootstrap(final, winner, baseline))
    _, training, pred, _ = execute(winner, choices[winner], C["seeds"][0], test, "replay")
    loss_diff = float(np.max(np.abs(np.array([x["loss"] for x in example[0]]) - [x["loss"] for x in training])))
    score_diff = float(np.max(np.abs(np.array([x["score"] for x in example[1]]) - [x["score"] for x in pred])))
    assert loss_diff <= 1e-6 and score_diff <= 1e-5, (loss_diff, score_diff)
    save(out / "checks.json", dict(tuning_runs=len(tuning), test_runs=len(final), base_model_weights_checked=True,
                                  test_pairs=len(test), test_queries=len(final[0]["queries"]),
                                  truncated_pair_fraction=float(np.mean([x["passage_truncated"] for x in test])),
                                  replay_max_abs_loss_error=loss_diff, replay_max_abs_score_error=score_diff,
                                  numeric_matches_with_saved_test_summaries=reproduced))
    for row in final:
        (checkpoints / f"{row['method']}-{row['seed']}.json.gz").unlink()
    if not any(checkpoints.iterdir()):
        checkpoints.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=ROOT / "results/transfer", type=type(ROOT))
    parser.add_argument("--main-selection", default=ROOT / "results/selection.json", type=type(ROOT))
    parser.add_argument("--resume", action="store_true", help="Reuse a verified complete LR tuning and recover test runs.")
    arguments = parser.parse_args()
    transfer(arguments.out, arguments.main_selection, arguments.resume)

