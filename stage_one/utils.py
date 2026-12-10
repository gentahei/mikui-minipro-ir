import json
import math
import re
from collections import defaultdict

import numpy as np

from . import config


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_tables(args):
    records = load_jsonl(args.tables)
    tables = [r[config.TABLE_KEY] for r in records]
    table_ids = [str(t[config.TABLE_ID_KEY]) for t in tables]
    texts = [linearize_table(t, args.mode) for t in tables]
    return table_ids, texts


def load_questions(args):
    questions = load_jsonl(args.questions)
    queries = [q[args.query_key] for q in questions]
    gold_ids = [str(q[args.gold_key]) for q in questions]
    return questions, queries, gold_ids


def save_results(path, questions, queries, gold_ids, ranked_all, scores_all):
    with open(path, "w", encoding="utf-8") as f:
        for q, query, gold, ranked, scores in zip(
            questions, queries, gold_ids, ranked_all, scores_all
        ):
            f.write(
                json.dumps(
                    {
                        "id": q.get("id"),
                        "question": query,
                        "gold_dataset_id": gold,
                        "retrieved": ranked,
                        "scores": scores,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"saved to: {path}")


# ---------- preprocessing ----------
def tokenize(text):
    return re.findall(r"\w+", str(text).lower())


def _flatten(x):
    if x is None:
        return []
    if isinstance(x, (str, int, float)):
        return [str(x)]
    if isinstance(x, dict):
        return [s for v in x.values() for s in _flatten(v)]
    if isinstance(x, (list, tuple)):
        return [s for v in x for s in _flatten(v)]
    return [str(x)]


def _unwrap(t):
    for key in ("table", "tbl", "content"):
        if isinstance(t.get(key), dict):
            return t[key]
    return t


def linearize_table(t, mode="full"):
    obj = _unwrap(t)
    parts = _flatten(obj.get("title")) + _flatten(obj.get("header"))
    if mode == "full":
        parts += _flatten(obj.get("data")) + _flatten(obj.get("text"))
    return " ".join(parts)


# ---------- validation ----------
def check_data(table_ids, texts, gold_ids):
    corpus_set = set(table_ids)
    n_found = sum(g in corpus_set for g in gold_ids)
    print(f"gold found: {n_found}/{len(gold_ids)}")
    assert texts[0].strip(), "Linearization invalid"
    assert n_found > 0, "gold doesn't match with table"


# ---------- evaluasi ----------
def evaluate(ranked_all, gold_all, ks):
    res, mrr = defaultdict(list), []
    for ranked, gold in zip(ranked_all, gold_all):
        rank = ranked.index(gold) + 1 if gold in ranked else None
        mrr.append(1.0 / rank if rank else 0.0)
        for k in ks:
            res[f"Recall@{k}"].append(1.0 if rank and rank <= k else 0.0)
            res[f"nDCG@{k}"].append(
                1.0 / math.log2(rank + 1) if rank and rank <= k else 0.0
            )
    out = {m: float(np.mean(v)) for m, v in res.items()}
    out["MRR"] = float(np.mean(mrr))
    return out


def get_ks(topk):
    return [k for k in config.KS if k <= topk]


def report(ranked_all, gold_ids, args, n_tables):
    metrics = evaluate(ranked_all, gold_ids, get_ks(args.topk))
    print(
        f"\n#queries={len(gold_ids)}  #tables={n_tables}  "
        f"mode={args.mode}  topk={args.topk}"
    )
    for m, v in metrics.items():
        print(f"{m:12s}: {v:.4f}")


def print_args(args):
    print("=== Configuration ===")
    width = max(len(k) for k in vars(args))
    for key, value in vars(args).items():
        print(f"{key:<{width}} : {value}")
    print("===================\n")
