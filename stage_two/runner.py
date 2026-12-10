import numpy as np

from . import config
from .utils import (
    check_data,
    load_corpus,
    load_candidates,
    load_questions,
    report,
    save_results,
)


def run_system(args, system, build_scorer):
    corpus = load_corpus(args.tables)
    questions = load_questions(args)
    candidates = load_candidates(args, questions)
    check_data(corpus, questions, candidates, args)

    needed = sorted({t for c in candidates for t in c if t in corpus})
    scorer = build_scorer(args, corpus, needed)

    ranked_all, scores_all = [], []
    for q, cand in zip(questions, candidates):
        cand = [t for t in cand if t in corpus]
        keys, scores = scorer.score(q["query"], cand)
        top = np.argsort(-scores, kind="stable")[: args.topk]
        ranked_all.append([keys[i] for i in top])
        scores_all.append([float(scores[i]) for i in top])

    out = config.row_result_path(system, args.table_source, args.row_mode, args.n_tables, args.topk)
    save_results(out, questions, candidates, ranked_all, scores_all)
    report(ranked_all, questions, candidates, args)
