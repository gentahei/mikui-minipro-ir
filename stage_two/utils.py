import json
import math
import re
from pathlib import Path

import numpy as np

from stage_one.utils import _flatten, _unwrap, load_jsonl, tokenize

from . import config


def _column_names(header, ncols):
    if not header:
        return []
    if all(isinstance(h, (str, int, float)) for h in header):
        names = [str(h) for h in header]
    elif all(isinstance(h, (list, tuple)) for h in header):
        width = max(len(h) for h in header)
        names = []
        for j in range(width):
            seen = []
            for level in header:
                if (
                    j < len(level)
                    and str(level[j]).strip()
                    and str(level[j]) not in seen
                ):
                    seen.append(str(level[j]))
            names.append(" ".join(seen))
    else:
        return []
    return names if len(names) == ncols else []


def load_corpus(path):
    corpus = {}
    for rec in load_jsonl(path):
        t = _unwrap(rec[config.TABLE_KEY])
        tid = str(rec[config.TABLE_KEY][config.TABLE_ID_KEY])
        rows = []
        for r in t.get("data") or []:
            cells = list(r.values()) if isinstance(r, dict) else list(r)
            rows.append([" ".join(_flatten(c)) for c in cells])
        ncols = max((len(r) for r in rows), default=0)
        corpus[tid] = {
            "title": " ".join(_flatten(t.get("title"))),
            "columns": _column_names(t.get("header"), ncols),
            "rows": rows,
        }
    return corpus


def linearize_row(table, row, mode):
    cols = table["columns"]
    if mode == "cell" or len(cols) != len(row):
        body = " ".join(row)
    else:
        body = "; ".join(f"{c}: {v}" for c, v in zip(cols, row))
    if mode == "kv_title" and table["title"]:
        return f"{table['title']}. {body}"
    return body


class RowStore:
    def __init__(self, corpus, row_mode, only=None):
        self.keys, self.texts, self.span = [], [], {}
        for tid in only if only is not None else corpus:
            start = len(self.keys)
            for i, row in enumerate(corpus[tid]["rows"]):
                self.keys.append((tid, i))
                self.texts.append(linearize_row(corpus[tid], row, row_mode))
            self.span[tid] = (start, len(self.keys))

    def indices(self, table_ids):
        parts = [np.arange(*self.span[t]) for t in table_ids]
        return np.concatenate(parts) if parts else np.array([], dtype=int)


def load_questions(args):
    out = []
    for q in load_jsonl(args.questions):
        gold_table = str(q[args.gold_key])
        coords = q.get(config.COORD_KEY) or []
        out.append(
            {
                "id": q.get(config.ID_KEY),
                "query": q[args.query_key],
                "gold_table": gold_table,
                "coords": coords,
                "gold_rows": {
                    (gold_table, int(r) - args.row_offset) for r, _ in coords
                },
                "answers_text": q.get(config.TEXT_KEY) or [],
                "operation": q.get(config.OP_KEY),
            }
        )
    return out


def table_source_path(args):
    if args.table_results:
        return Path(args.table_results)
    return config.table_result_path(args.table_source, args.table_mode, args.table_topk)


def load_candidates(args, questions):
    if args.table_source == "gold":
        return [[q["gold_table"]] for q in questions]
    retrieved = {
        str(r["id"]): r["retrieved"] for r in load_jsonl(table_source_path(args))
    }
    missing = [q["id"] for q in questions if str(q["id"]) not in retrieved]
    assert not missing, (
        f"{len(missing)} id question not found on {table_source_path(args)}; "
        f"contoh: {missing[:3]}"
    )
    return [
        [str(t) for t in retrieved[str(q["id"])][: args.n_tables]] for q in questions
    ]


def _norm(x):
    return re.sub(r"[\s.,]", "", str(x).lower())


def check_data(corpus, questions, candidates, args):
    n = len(questions)
    in_corpus = sum(q["gold_table"] in corpus for q in questions)
    n_rows = in_range = 0
    n_lookup = n_match = 0
    for q in questions:
        tbl = corpus.get(q["gold_table"])
        if tbl is None:
            continue
        for r, c in q["coords"]:
            n_rows += 1
            idx = int(r) - args.row_offset
            in_range += 0 <= idx < len(tbl["rows"])
        if q["operation"] == "lookup" and len(q["coords"]) == 1 and q["answers_text"]:
            r, c = q["coords"][0]
            idx = int(r) - args.row_offset
            if 0 <= idx < len(tbl["rows"]) and 0 <= int(c) < len(tbl["rows"][idx]):
                n_lookup += 1
                n_match += _norm(tbl["rows"][idx][int(c)]) == _norm(
                    q["answers_text"][0]
                )
    cand_hit = sum(q["gold_table"] in c for q, c in zip(questions, candidates))
    print(f"gold table found in corpus : {in_corpus}/{n}")
    print(
        f"gold row within range      : {in_range}/{n_rows}  (row_offset={args.row_offset})"
    )
    if n_lookup:
        print(
            f"lookup cell == answer text : {n_match}/{n_lookup}"
        )
    print(
        f"gold table in candidates   : {cand_hit}/{n}  (source={args.table_source}, n={args.n_tables})"
    )
    assert in_corpus > 0, "gold not match with table"
    assert in_range > 0, "gold out of range"


def evaluate_rows(ranked_all, gold_all, ks):
    acc = {}

    def add(name, v):
        acc.setdefault(name, []).append(v)

    for ranked, gold in zip(ranked_all, gold_all):
        ranked = [tuple(x) for x in ranked]
        first = next((i + 1 for i, x in enumerate(ranked) if x in gold), None)
        add("MRR", 1.0 / first if first else 0.0)
        for k in ks:
            top = ranked[:k]
            found = sum(x in gold for x in top)
            dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(top) if x in gold)
            idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
            add(f"Hit@{k}", float(found > 0))
            add(f"Recall@{k}", found / len(gold) if gold else 0.0)
            add(f"Full@{k}", float(found == len(gold)))
            add(f"nDCG@{k}", dcg / idcg if idcg else 0.0)
    return {m: float(np.mean(v)) for m, v in acc.items()}


def get_ks(topk):
    return [k for k in config.KS if k <= topk]


def report(ranked_all, questions, candidates, args):
    gold_all = [q["gold_rows"] for q in questions]
    metrics = evaluate_rows(ranked_all, gold_all, get_ks(args.topk))
    cand_hit = float(
        np.mean([q["gold_table"] in c for q, c in zip(questions, candidates)])
    )
    print(
        f"\n#queries={len(questions)}  source={args.table_source}  n_tables={args.n_tables}  "
        f"row_mode={args.row_mode}  topk={args.topk}"
    )
    print(f"{'TableInCand':12s}: {cand_hit:.4f}")
    for m, v in metrics.items():
        print(f"{m:12s}: {v:.4f}")
    return metrics


def save_results(path, questions, candidates, ranked_all, scores_all):
    with open(path, "w", encoding="utf-8") as f:
        for q, cand, ranked, scores in zip(
            questions, candidates, ranked_all, scores_all
        ):
            f.write(
                json.dumps(
                    {
                        "id": q["id"],
                        "question": q["query"],
                        "gold_dataset_id": q["gold_table"],
                        "gold_rows": sorted(r for _, r in q["gold_rows"]),
                        "candidate_tables": cand,
                        "table_hit": q["gold_table"] in cand,
                        "retrieved": [[t, r] for t, r in ranked],
                        "scores": scores,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"saved to: {path}")


def print_args(args):
    print("=== Configuration ===")
    width = max(len(k) for k in vars(args))
    for key, value in vars(args).items():
        print(f"{key:<{width}} : {value}")
    print("===================\n")
