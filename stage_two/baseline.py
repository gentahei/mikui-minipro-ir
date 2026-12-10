import numpy as np
from rank_bm25 import BM25Okapi

from .runner import run_system
from .utils import RowStore, tokenize


def add_arguments(p):
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)


class BM25Scorer:
    def __init__(self, args, corpus, needed=None):
        self.store = RowStore(corpus, args.row_mode)
        self.bm25 = BM25Okapi([tokenize(t) for t in self.store.texts], k1=args.k1, b=args.b)

    def score(self, query, table_ids):
        idx = self.store.indices(table_ids)
        if len(idx) == 0:
            return [], np.array([])
        scores = self.bm25.get_batch_scores(tokenize(query), idx.tolist())
        return [self.store.keys[i] for i in idx], np.asarray(scores, dtype=float)


def run(args):
    run_system(args, "bm25", BM25Scorer)
