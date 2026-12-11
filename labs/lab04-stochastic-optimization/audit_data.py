"""Verify materialized texts against the mirror and count near matches across splits."""
from collections import defaultdict
from itertools import combinations

import pyarrow.parquet as pq

from prepare import LAB1, ROOT, WORD, json_rows, norm, save


def shingles(text, size):
    words = WORD.findall(norm(text))
    return set(zip(*(words[i:] for i in range(size))))


def prefix(tokens):
    # For Jaccard >= 4/5, both sets must share a token within their ordered prefixes.
    ceiling = (4*len(tokens)+4)//5
    return sorted(tokens)[:len(tokens)-ceiling+1]


def near(left, right, shingle_size):
    index = defaultdict(list)
    left_sets = {}
    for key, text in left.items():
        terms = shingles(text, shingle_size)
        if terms:
            left_sets[key] = terms
            for term in prefix(terms):
                index[term].append(key)
    matches = []
    for key, text in right.items():
        terms = shingles(text, shingle_size)
        candidates = {k for term in prefix(terms) for k in index[term]}
        for k in candidates:
            reference = left_sets[k]
            if 5*min(len(reference),len(terms)) < 4*max(len(reference),len(terms)):
                continue
            intersection = len(reference & terms)
            union = len(reference)+len(terms)-intersection
            if union and 5*intersection >= 4*union:
                matches.append(dict(left=k, right=key, jaccard=intersection/union))
    return sorted(matches, key=lambda x: (x["left"],x["right"]))


def run():
    data = {s: json_rows(ROOT / "data" / f"{s}.jsonl.gz") for s in ("train","validation","test")}
    corpus = {r["doc_id"]: (r["title"],r["text"]) for r in
              pq.read_table(LAB1 / "data/raw/corpus.parquet", columns=["doc_id","title","text"]).to_pylist()}
    views = {}
    checked = set()
    for split, rows in data.items():
        docs = {}
        for r in rows:
            for d in r["docs"]:
                pair = d["title"], d["text"]
                assert corpus[d["id"]] == pair
                assert all(norm(corpus[doc][1]) == norm(d["text"]) for doc in d["aliases"])
                checked.update([d["id"], *d["aliases"]])
                docs[d["id"]] = d["text"]
        views[split] = dict(docs=docs, queries={r["qid"]:r["query"] for r in rows})
    archive = {}
    for a,b in combinations(views,2):
        archive[f"{a}:{b}"] = {
            "passages": near(views[a]["docs"],views[b]["docs"],3),
            "queries": near(views[a]["queries"],views[b]["queries"],1),
        }
    summary = {k:{name:len(rows) for name,rows in v.items()} for k,v in archive.items()}
    save(ROOT / "results/data_audit.json", dict(mirror_passage_ids_verified=len(checked),
                                               jaccard_threshold=.8, near_matches=summary, examples=archive))
    print(len(checked), summary)


if __name__ == "__main__":
    run()

