import numpy as np

from . import baseline, bge, config
from .runner import run_system


def add_arguments(p):
    baseline.add_arguments(p)
    bge.add_arguments(p)
    p.add_argument("--rrf_k", type=int, default=config.RRF_K)


def _ranks(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class RRFScorer:
    """Reciprocal Rank Fusion: sum 1 / (k + rank) atas peringkat BM25 dan BGE-M3."""

    def __init__(self, args, corpus, needed, bm25_cls=None, bge_cls=None):
        self.k = args.rrf_k
        self.bm25 = (bm25_cls or baseline.BM25Scorer)(args, corpus, needed)
        self.bge = (bge_cls or bge.BGEScorer)(args, corpus, needed)

    def score(self, query, table_ids):
        keys, s_bm25 = self.bm25.score(query, table_ids)
        keys_d, s_bge = self.bge.score(query, table_ids)
        assert keys == keys_d, "urutan baris BM25 dan BGE tidak selaras"
        if not keys:
            return keys, np.array([])
        fused = 1.0 / (self.k + _ranks(s_bm25)) + 1.0 / (self.k + _ranks(s_bge))
        return keys, fused


def run(args):
    run_system(args, "rrf", RRFScorer)
