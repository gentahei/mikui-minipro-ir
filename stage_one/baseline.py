import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .utils import (
    check_data,
    load_questions,
    load_tables,
    report,
    save_results,
    tokenize,
)


def add_arguments(p):
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)


def run(args):
    table_ids, texts = load_tables(args)
    questions, queries, gold_ids = load_questions(args)
    check_data(table_ids, texts, gold_ids)

    bm25 = BM25Okapi([tokenize(t) for t in texts], k1=args.k1, b=args.b)

    ranked_all, scores_all = [], []
    for query in queries:
        scores = bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[: args.topk]
        ranked_all.append([table_ids[i] for i in top])
        scores_all.append([float(scores[i]) for i in top])

    out = config.result_path("bm25", args.mode, args.topk)
    save_results(out, questions, queries, gold_ids, ranked_all, scores_all)
    report(ranked_all, gold_ids, args, len(table_ids))
