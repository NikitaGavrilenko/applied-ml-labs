"""Controlled compact classifier experiment. Validation choices precede test scoring."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import math
import platform
import sys
import time

import numpy as np
import psutil
from scipy import stats
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from optimizers import optimizer_for
from prepare import CFG, ROOT, WORD, json_rows, norm, save, sha

C = CFG["main"]
PROC = psutil.Process()
MIB = 1024**2


def csv_rows(path, rows):
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            out = csv.DictWriter(stream, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)


def f1(y, logits):
    pred = np.asarray(logits) >= 0
    return float(np.mean([2 * np.sum((y == k) & (pred == k)) /
                          max(1, np.sum(y == k) + np.sum(pred == k)) for k in (0, 1)]))


def mean_ci(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    n = len(a)
    if n == 0:
        return dict(n=0, mean=None, sd=None, low=None, high=None)
    avg = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else None
    half = float(stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
    return dict(n=n, mean=avg, sd=sd, low=avg-half if half is not None else None,
                high=avg+half if half is not None else None)


def flatten(rows):
    return [(r["qid"], d["id"], r["query"], d["title"], d["text"], d["rel"])
            for r in rows for d in r["docs"]]


def lexical(query, title, passage):
    qwords, twords, pwords = [WORD.findall(norm(s)) for s in (query, title, passage)]
    q, t, p = map(set, (qwords, twords, pwords))
    st, sp = len(q & t), len(q & p)
    nq = max(1, len(q))
    qprefix = {x[:4] for x in q if len(x) >= 4}
    pprefix = {x[:4] for x in p if len(x) >= 4}
    tprefix = {x[:4] for x in t if len(x) >= 4}
    qnums = {x for x in q if x.isdecimal()}
    pnums = {x for x in p if x.isdecimal()}
    starts = set(pwords[:30])
    return [math.log1p(len(qwords)), math.log1p(len(twords)), math.log1p(len(pwords)),
            math.log1p(len(p)), st/nq, sp/nq, st/max(1, len(t)), sp/max(1, len(p)),
            len(qprefix & pprefix)/max(1, len(qprefix)), len(qprefix & tprefix)/max(1, len(qprefix)),
            len(qnums & pnums), len(pnums), len(q & starts)/nq, float(norm(query).rstrip("?") in norm(passage))]


def features(data_dir):
    arrays = {}
    train_rows = flatten(json_rows(data_dir / "train.jsonl.gz"))
    docs = {d: (t, p) for _, d, _, t, p, _ in train_rows}
    texts = list(dict.fromkeys(q for _, _, q, _, _, _ in train_rows)) + [t + " " + p for t, p in docs.values()]
    vects = [
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000, dtype=np.float32),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000, dtype=np.float32),
    ]
    for v in vects:
        v.fit(texts)
    scaler = StandardScaler()
    lengths = None
    for s in ("train", "validation", "test"):
        rows = train_rows if s == "train" else flatten(json_rows(data_dir / f"{s}.jsonl.gz"))
        _, _, q, t, p, y = zip(*rows)
        columns = []
        for v in vects:
            qmat = v.transform(q)
            for view in (t, p, [a + " " + b for a, b in zip(t, p)]):
                columns.append(np.asarray(qmat.multiply(v.transform(view)).sum(axis=1)).ravel())
        numerical = np.asarray([lexical(a, b, c) for a, b, c in zip(q, t, p)])
        x = np.column_stack([*columns, numerical])
        x = scaler.fit_transform(x) if s == "train" else scaler.transform(x)
        arrays[s] = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        if s == "train":
            lengths = np.asarray([len(WORD.findall(text)) for text in p])
        print("features", s, x.shape, flush=True)
    return arrays, lengths


def batches(seed, size, batch, steps, regime, lengths):
    rng = np.random.default_rng(seed + 10000)
    if regime == "shuffle":
        order = np.empty(0, dtype=np.int64)
        for _ in range(steps):
            if len(order) < batch:
                order = np.concatenate((order, rng.permutation(size)))
            idx, order = order[:batch], order[batch:]
            yield idx, None
        return
    groups = (np.flatnonzero(lengths < np.median(lengths)), np.flatnonzero(lengths >= np.median(lengths)))
    state_rng = np.random.default_rng(seed + 20000)
    stay = .5 if regime == "iid_mixture" else C["markov_stay"]
    state = int(state_rng.integers(2))
    for step in range(steps):
        if step and state_rng.random() >= stay:
            state = 1 - state
        n_long = round(batch * (C["markov_high"] if state else C["markov_low"]))
        idx = np.concatenate([rng.choice(groups[0], batch-n_long), rng.choice(groups[1], n_long)])
        yield rng.permutation(idx), state


def model_for(n):
    return nn.Sequential(nn.Linear(n, 64), nn.GELU(approximate="tanh"), nn.Dropout(C["dropout"]),
                         nn.Linear(64, 32), nn.GELU(approximate="tanh"), nn.Linear(32, 1), nn.Flatten(0))


def grad_probe(model, loss_for, train, lengths, seed, batch, regime, step):
    x, y = train
    model.eval()
    grads, shares = [], []
    for idx, _ in batches(seed+30000, len(y), batch, C["probe_batches"], regime, lengths):
        g = torch.autograd.grad(loss_for(model(x[idx]), y[idx]), tuple(model.parameters()))
        grads.append(torch.cat([p.detach().flatten() for p in g]).numpy())
        shares.append(float(np.mean(lengths[idx] >= np.median(lengths))))
    model.train()
    a = np.asarray(grads, dtype=np.float64)
    mean = a.mean(axis=0)
    signal = float(mean @ mean)
    var = float(np.sum((a - mean)**2)/(len(a)-1))
    # For dependent probes this is a descriptive lag statistic and signal proxy.
    centered = a - mean
    lag = float(np.sum(centered[1:] * centered[:-1]) /
                max(1e-20, np.sqrt(np.sum(centered[1:]**2)*np.sum(centered[:-1]**2))))
    adjusted_signal = signal - var/len(a) if regime == "iid_mixture" else signal
    return dict(step=step, sample_batches=len(a), trace_cov=var, mean_grad_norm_sq=signal,
                noise_over_signal=var/adjusted_signal if adjusted_signal > 0 else None,
                vector_lag1=lag, batch_long_sd=float(np.std(shares, ddof=1)))


def evaluate(model, dataset):
    model.eval()
    with torch.inference_mode():
        x, y = dataset
        logits = torch.cat([model(xb) for xb in x.split(4096)]).numpy()
    model.train()
    finite = bool(np.isfinite(logits).all())
    return f1(y.numpy(), logits) if finite else None, logits


def memory(model, opt):
    tensors = list(model.parameters()) + [p.grad for p in model.parameters() if p.grad is not None]
    tensors += [v for state in opt.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
    return sum(t.numel()*t.element_size() for t in tensors)


def run(arrays, lengths, method, seed, lr, batch, decay, variant, regime="shuffle", probe=False):
    x, y = arrays["train"]
    torch.manual_seed(seed)
    model = model_for(x.shape[1])
    opt = optimizer_for(method, model.parameters(), lr, decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, C["steps"], eta_min=lr*.1)
    loss_for = nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    points, noise, logs = [], [], []
    elapsed, reason = 0., ""
    rss0 = peak_rss = PROC.memory_info().rss
    bytes_peak = 0
    median_len = np.median(lengths)
    tag = dict(variant=variant, method=method, seed=seed, lr=lr, batch=batch, decay=decay, regime=regime)
    at_zero, _ = evaluate(model, arrays["validation"])
    points.append(dict(tag, step=0, train_seconds=0., validation_f1=at_zero))
    if probe:
        noise.append(dict(tag, **grad_probe(model, loss_for, (x, y), lengths, seed, batch, regime, 0)))
    for step, (idx, state) in enumerate(batches(seed, len(y), batch, C["steps"], regime, lengths), 1):
        a = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = loss_for(model(x[idx]), y[idx])
        loss.backward()
        norm_g = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()]))
        loss_value, gradient = float(loss.detach()), float(norm_g)
        actual_lr = opt.param_groups[0]["lr"]
        if not (math.isfinite(loss_value) and math.isfinite(gradient)):
            reason = "nonfinite_loss_or_gradient"
        else:
            opt.step()
            sched.step()
        elapsed += time.perf_counter()-a
        logs.append(dict(tag, step=step, step_lr=actual_lr,
                         loss=loss_value if math.isfinite(loss_value) else None,
                         grad_norm=gradient if math.isfinite(gradient) else None, state=state,
                         long_share=float(np.mean(lengths[idx] >= median_len)), train_seconds=elapsed))
        if reason:
            break
        if step % C["eval_every"] == 0:
            val, _ = evaluate(model, arrays["validation"])
            points.append(dict(tag, step=step, train_seconds=elapsed, validation_f1=val))
            peak_rss = max(peak_rss, PROC.memory_info().rss)
            bytes_peak = max(bytes_peak, memory(model, opt))
            if val is None:
                reason = "nonfinite_validation_logits"
                break
        if probe and step in C["probe_steps"]:
            noise.append(dict(tag, **grad_probe(model, loss_for, (x, y), lengths, seed, batch, regime, step)))
    last = points[-1]["validation_f1"] if not reason else None
    if not reason and max(p["validation_f1"] for p in points) - last >= .05:
        reason = "validation_drop_ge_0.05"
    hit = next((p for p in points if p["validation_f1"] is not None and
                p["validation_f1"] >= C["threshold"]), None)
    shares = np.array([r["long_share"] for r in logs])
    lag = float(np.corrcoef(shares[1:], shares[:-1])[0, 1]) if len(shares)>2 and shares.std()>1e-10 else None
    record = dict(tag, steps=len(logs), validation_f1=last,
                  threshold_step=hit["step"] if hit else None, threshold_seconds=hit["train_seconds"] if hit else None,
                  train_seconds=elapsed, rss_observed_peak_mib=peak_rss/MIB, rss_start_mib=rss0/MIB,
                  tensor_state_kib=bytes_peak/1024, unstable=bool(reason), reason=reason,
                  mean_long_share=float(shares.mean()), long_share_lag1=lag)
    return record, points, noise, logs, model.state_dict()


def grouped_summary(rows, metric):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["variant"], r["method"], r["lr"], r["batch"], r["decay"], r["regime"])].append(r)
    result = []
    for key, group in groups.items():
        score = mean_ci([r[metric] for r in group])
        hit = [r for r in group if r["threshold_step"] is not None]
        penalty = C["steps"] + C["eval_every"]
        result.append(dict(zip(("variant","method","lr","batch","decay","regime"), key), **score,
                           reached=len(hit), runs=len(group), unstable=sum(r["unstable"] for r in group),
                           steps_to_target=float(np.median([r["threshold_step"] for r in hit])) if hit else None,
                           seconds_to_target=float(np.median([r["threshold_seconds"] for r in hit])) if hit else None,
                           penalized_steps=float(np.mean([r["threshold_step"] if r["threshold_step"] is not None
                                                          else penalty for r in group])),
                           train_seconds=float(np.median([r["train_seconds"] for r in group])),
                           rss_mib=float(np.median([r["rss_observed_peak_mib"] for r in group])),
                           state_kib=float(np.median([r["tensor_state_kib"] for r in group]))))
    return result


def same_values(actual, exemplar):
    for k in ("steps", "validation_f1", "threshold_step", "unstable", "reason", "mean_long_share"):
        assert actual[k] == exemplar[k], (k, actual[k], exemplar[k])


def main(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    arrays, lengths = features(ROOT / "data")
    save(out / "runtime.json", dict(python=sys.version, platform=platform.platform(), cpu=platform.processor(),
                                   torch=torch.__version__, sklearn=sklearn_version, numpy=np.__version__,
                                   scipy=sys.modules["scipy"].__version__, cpu_threads=torch.get_num_threads(),
                                   protocol_sha256=sha(ROOT / "protocol.json"), data_sha256=sha(ROOT / "data/passport.json"),
                                   feature_count=arrays["train"][0].shape[1], median_train_passage_words=float(np.median(lengths))))
    all_runs, all_points, all_noise, all_steps = [], [], [], []
    weights = {}

    def record(*args, **kwargs):
        r, points, noise, steps, state = run(arrays, lengths, *args, **kwargs)
        all_runs.append(r)
        all_points.extend(points)
        all_noise.extend(noise)
        all_steps.extend(steps)
        return r, state

    for method, lr, seed in product(C["methods"], C["lr"], C["seeds"]):
        r, state = record(method, seed, lr, C["batch"], C["decay"], "grid")
        weights[method, lr, seed] = state
        if seed == C["seeds"][-1]:
            print("grid", method, lr, flush=True)
    grid = grouped_summary(all_runs, "validation_f1")
    per_method = {}
    for method in C["methods"]:
        stable = [r for r in grid if r["method"] == method and r["unstable"] <= 1 and r["mean"] is not None]
        if not stable:
            raise RuntimeError(f"No valid LR for {method}")
        per_method[method] = max(stable, key=lambda r: (r["mean"], -r["lr"]))
    ceiling = max(r["mean"] for r in per_method.values())
    shortlist = [r for r in per_method.values() if ceiling-r["mean"] <= C["quality_margin"]]
    selected = min(shortlist, key=lambda r: (r["penalized_steps"], r["sd"], r["train_seconds"],
                                              r["state_kib"], r["method"]))
    save(out / "selection.json", dict(selected_method=selected["method"], selected_lr=selected["lr"],
                                     shortlist=[r["method"] for r in shortlist], validation=per_method))
    csv_rows(out / "lr_grid.csv", grid)
    print("selected", selected["method"], selected["lr"], flush=True)
    test_rows, test_pairs = [], []
    test_data = arrays["test"]
    pair_ids = flatten(json_rows(ROOT / "data/test.jsonl.gz"))
    for method, seed in product(C["methods"], C["seeds"]):
        lr = per_method[method]["lr"]
        row = next(r for r in all_runs if r["method"] == method and r["seed"] == seed and r["lr"] == lr)
        m = model_for(test_data[0].shape[1])
        m.load_state_dict(weights[method, lr, seed])
        val, logits = evaluate(m, test_data)
        if row["validation_f1"] is None:
            val = None
        else:
            for (qid, docid, _, _, _, label), logit in zip(pair_ids, logits):
                test_pairs.append(dict(method=method, seed=seed, qid=qid, docid=docid, label=label, logit=float(logit)))
        test_rows.append(dict(row, test_f1=val))
        r2, pts, probes, logs, state = run(arrays, lengths, method, seed, lr, C["batch"], C["decay"],
                                           "selected_grid_replay", probe=True)
        same_values(r2, row)
        assert all(torch.equal(value, state[k]) for k, value in weights[method, lr, seed].items())
        all_noise.extend(probes)
    csv_rows(out / "test_runs.csv", test_rows)
    csv_rows(out / "test_pairs.csv", test_pairs)
    summaries = grouped_summary(test_rows, "test_f1")
    baseline = {r["seed"]: r["test_f1"] for r in test_rows if r["method"] == "AdamW"}
    for row in summaries:
        method = row["method"]
        deltas = [r["test_f1"]-baseline[r["seed"]] for r in test_rows if r["method"] == method
                  and r["test_f1"] is not None and baseline[r["seed"]] is not None]
        row.update({f"delta_adamw_{k}": v for k, v in mean_ci(deltas).items()})
        row["validation_mean"] = per_method[method]["mean"]
        row["validation_sd"] = per_method[method]["sd"]
    csv_rows(out / "comparison.csv", summaries)
    for method in C["methods"]:
        lr = per_method[method]["lr"]
        scenarios = [("lr_x_third", lr*C["sensitivity_lr_factors"][0], C["batch"], C["decay"], "shuffle"),
                     ("lr_x3", lr*C["sensitivity_lr_factors"][1], C["batch"], C["decay"], "shuffle"),
                     *[(f"batch_{b}", lr, b, C["decay"], "shuffle") for b in C["sensitivity_batches"]],
                     *[(f"decay_{d}", lr, C["batch"], d, "shuffle") for d in C["sensitivity_decay"]],
                     *[(s, lr, C["batch"], C["decay"], s) for s in ("iid_mixture", "markov")]]
        for (variant, step_lr, batch, decay, regime), seed in product(scenarios, C["seeds"]):
            record(method, seed, step_lr, batch, decay, variant, regime, probe=regime != "shuffle")
        print("sensitivity and scenarios", method, flush=True)
    baseline_v = {(r["method"],r["seed"]): r["validation_f1"] for r in test_rows}
    for r in all_runs:
        base = baseline_v[r["method"], r["seed"]]
        r["delta_vs_shuffle"] = r["validation_f1"]-base if base is not None and r["validation_f1"] is not None else None
    extra = [r for r in all_runs if r["variant"] != "grid"]
    sens = grouped_summary(extra, "validation_f1")
    grouped = defaultdict(list)
    iid = {(r["method"], r["seed"]): r["validation_f1"] for r in extra if r["variant"] == "iid_mixture"}
    for r in extra:
        grouped[r["method"], r["variant"]].append(r)
    for s in sens:
        group = grouped[s["method"], s["variant"]]
        s.update({f"delta_{k}": v for k, v in mean_ci([r["delta_vs_shuffle"] for r in group]).items()})
        s["avg_long_share"] = float(np.mean([r["mean_long_share"] for r in group]))
        s["avg_lag1"] = float(np.mean([r["long_share_lag1"] for r in group if r["long_share_lag1"] is not None]))
        s["delta_iid_mean"], s["delta_iid_low"], s["delta_iid_high"] = None, None, None
        if s["variant"] == "markov":
            ci = mean_ci([r["validation_f1"]-iid[r["method"],r["seed"]] for r in group
                          if r["validation_f1"] is not None and iid[r["method"],r["seed"]] is not None])
            s.update({f"delta_iid_{k}": ci[k] for k in ("mean","low","high")})
    csv_rows(out / "sensitivity.csv", sens)
    csv_rows(out / "runs.csv", all_runs)
    csv_rows(out / "convergence.csv", all_points)
    csv_rows(out / "gradient_probes.csv", all_noise)
    csv_rows(out / "training_steps.csv", all_steps)
    csv_rows(out / "instability.csv", [r for r in all_runs if r["unstable"]])
    save(out / "checks.json", dict(deterministic_replays=len(test_rows), main_grid_runs=len(grid)*len(C["seeds"]),
                                   sensitivity_and_stress_runs=len(extra), complete_runs=len(all_runs),
                                   finite_final_runs=sum(r["validation_f1"] is not None for r in all_runs),
                                   unstable_runs=sum(r["unstable"] for r in all_runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=ROOT / "results", type=type(ROOT))
    main(parser.parse_args().out)

