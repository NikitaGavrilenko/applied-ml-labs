"""Build the grouped, deduplicated MIRACL-RU pair dataset from pinned lab 1 inputs."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parent
LAB1 = ROOT.parent / "lab01-llm-miracl"
VKR = ROOT.parent.parent.parent / "vkr-agentic-search"
CFG = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
SPLITS = ("test", "validation", "train")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha_stream(stream)


def sha_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def json_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def signature(s):
    return hashlib.sha256(norm(s).encode()).hexdigest()


def order_key(qid, salt=None):
    salt = salt or CFG["data"]["split_salt"]
    return hashlib.sha256(f"{salt}:{qid}".encode()).hexdigest()


def length_stats(values):
    return dict(zip(("min", "p25", "median", "p75", "p95", "max"),
                    np.quantile(values, [0, .25, .5, .75, .95, 1]).tolist()),
                mean=float(np.mean(values)))


def summary(rows):
    docs = [doc for row in rows for doc in row["docs"]]
    classes = Counter(str(d["rel"]) for d in docs)
    return dict(queries=len(rows), pairs=len(docs), classes=dict(classes),
                positive_fraction=classes["1"]/len(docs),
                unique_passage_ids=len({d["id"] for d in docs}),
                unique_passage_texts=len({signature(d["text"]) for d in docs}),
                query_words=length_stats([len(WORD.findall(row["query"])) for row in rows]),
                candidates_per_query=length_stats([len(row["docs"]) for row in rows]),
                passage_words={k: length_stats([len(WORD.findall(d["text"])) for d in docs if str(d["rel"]) == k])
                               for k in ("0", "1")},
                empty_titles=sum(not d["title"].strip() for d in docs))


def ingest(raw, corpus):
    counters = Counter()
    groups = {}
    stats = {}
    for part in ("train", "dev"):
        topics = dict(line.split("\t", 1) for line in
                      (raw / f"topics.miracl-v1.0-ru-{part}.tsv").read_text(encoding="utf-8").splitlines() if line)
        judgments = defaultdict(lambda: defaultdict(set))
        for line in (raw / f"qrels.miracl-v1.0-ru-{part}.tsv").read_text(encoding="utf-8").splitlines():
            q, _, docid, label = line.split()
            assert label in {"0", "1"}
            counters["repeated_identical_qrel_rows"] += int(label in judgments[q][docid])
            judgments[q][docid].add(label)
        stats[part] = dict(topics=len(topics), judged_queries=len(judgments))
        for q, docs in judgments.items():
            text_groups = defaultdict(list)
            for docid, labels in sorted(docs.items()):
                if docid not in corpus or not norm(corpus[docid]["text"]):
                    counters["missing_or_empty_passage"] += 1
                    continue
                text_groups[signature(corpus[docid]["text"])].append((docid, labels))
            result = []
            for group in text_groups.values():
                counters["within_query_extra_same_text_ids"] += len(group) - 1
                labels = set().union(*(labels for _, labels in group))
                if len(labels) != 1:
                    counters["conflicting_duplicate_text_groups"] += 1
                    continue
                docid, _ = group[0]
                result.append(dict(corpus[docid], rel=int(labels.pop()),
                                   aliases=[doc for doc, _ in group[1:]]))
            query = topics.get(q, "")
            if not norm(query) or {d["rel"] for d in result} != {0, 1}:
                counters["ineligible_queries_after_local_dedup"] += 1
                continue
            qid = f"{part}:{q}"
            groups[qid] = dict(qid=qid, query=query, docs=result)
    return groups, counters, stats


def select(groups, counters):
    seen_queries, seen_docs, seen_texts = set(), set(), set()
    parts = {}
    for split in SPLITS:
        origin = "dev" if split == "test" else "train"
        limit = CFG["data"].get(f"{split}_queries", len(groups))
        selected = []
        previous_docs, previous_texts = set(seen_docs), set(seen_texts)
        for qid in sorted((q for q in groups if q.startswith(origin + ":")), key=order_key):
            row = groups[qid]
            qsig = signature(row["query"])
            if qsig in seen_queries:
                counters[f"{split}_query_previously_selected"] += 1
                continue
            docs = [d for d in row["docs"] if d["id"] not in previous_docs
                    and previous_docs.isdisjoint(d["aliases"]) and signature(d["text"]) not in previous_texts]
            counters[f"{split}_removed_cross_split_passage_pairs"] += len(row["docs"]) - len(docs)
            if {d["rel"] for d in docs} != {0, 1}:
                counters[f"{split}_lost_class_after_decontamination"] += 1
                continue
            selected.append(dict(row, docs=docs))
            seen_queries.add(qsig)
            for d in docs:
                seen_docs.update([d["id"], *d["aliases"]])
                seen_texts.add(signature(d["text"]))
            if len(selected) == limit:
                break
        parts[split] = selected
    return parts


def cross_checks(parts):
    def keys(rows):
        return {
            "qid": {r["qid"] for r in rows},
            "normalized_query": {signature(r["query"]) for r in rows},
            "docid_with_aliases": {doc for r in rows for d in r["docs"] for doc in [d["id"], *d["aliases"]]},
            "normalized_passage": {signature(d["text"]) for r in rows for d in r["docs"]},
            "article_id_with_aliases": {doc.split("#")[0] for r in rows for d in r["docs"]
                                        for doc in [d["id"], *d["aliases"]]},
        }
    sets = {split: keys(rows) for split, rows in parts.items()}
    audits = {}
    for a, b in combinations(parts, 2):
        audit = {k: len(v & sets[b][k]) for k, v in sets[a].items()}
        assert not any(n for k, n in audit.items() if k != "article_id_with_aliases"), audit
        audits[f"{a}:{b}"] = audit
    return audits


def history():
    prior = {f"lab1_{s}": LAB1 / "data/prepared" / f"{s}.jsonl"
             for s in ("train", "validation", "test", "application")}
    prior.update({f"vkr_{s}": VKR / ".local/miracl-judged-split-2026-11-12" / f"{s}.jsonl"
                  for s in ("train", "validation", "test")})
    ids = {key: {r["qid"] for r in json_rows(p)} if p.is_file() else None for key, p in prior.items()}
    replay = VKR / ".local/vkr-one-search-20261202/question_ids.txt"
    ids["vkr_one_search_december"] = set(replay.read_text(encoding="utf-8").split()) if replay.is_file() else None
    return ids


def build(out):
    raw = LAB1 / "data/raw"
    corpus_path = LAB1 / "data/prepared/corpus.jsonl"
    provenance = json.loads((LAB1 / "data/prepared/passport.json").read_text(encoding="utf-8"))
    actual = {s["file"]: sha(raw / s["file"]) for s in provenance["sources"]}
    assert actual == {s["file"]: s["sha256"] for s in provenance["sources"]}
    actual["corpus.jsonl"] = sha(corpus_path)
    assert actual["corpus.jsonl"] == provenance["prepared_sha256"]["corpus.jsonl"]
    raw_corpus = json_rows(corpus_path)
    corpus = {d["id"]: d for d in raw_corpus}
    assert len(corpus) == len(raw_corpus)
    groups, counters, stats = ingest(raw, corpus)
    parts = select(groups, counters)
    audit = cross_checks(parts)
    histories = history()
    overlaps = {key: {s: len(ids & {r["qid"] for r in rows}) if ids is not None else None
                      for s, rows in parts.items()} for key, ids in histories.items()}
    out.mkdir(parents=True, exist_ok=True)
    split_hashes = {}
    for split, rows in parts.items():
        path = out / f"{split}.jsonl.gz"
        with path.open("wb") as stream, gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as zipped:
            for row in rows:
                zipped.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        split_hashes[split] = sha(path)
    exclusions = sorted(set.union(*(histories[k] or set() for k in
                                   ("lab1_validation", "lab1_test", "lab1_application"))))
    manifest = dict(source="MIRACL-RU official train/dev qrels and topics, lab01 corpus mirror",
                    revisions={k: provenance[k] for k in ("official_topics_qrels_revision", "text_mirror_revision")},
                    sources=provenance["sources"], source_sha256=actual, split_sha256=split_hashes,
                    source_counts=stats, exclusions=dict(counters), cross_split=audit, history_overlap=overlaps,
                    transfer_train_excluded_qids=exclusions,
                    stats={split: summary(rows) for split, rows in parts.items()})
    save(out / "passport.json", manifest)
    print({s: (v["queries"], v["pairs"], v["classes"]) for s, v in manifest["stats"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    build(parser.parse_args().out)

