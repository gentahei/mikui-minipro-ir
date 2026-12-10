from collections import defaultdict
from pathlib import Path

from . import config
from .utils import evaluate, get_ks, load_jsonl, save_results


def add_arguments(p):
    p.add_argument("--inputs", nargs="+", default=None)
    p.add_argument("--weights", nargs="+", type=float, default=None)
    p.add_argument("--rrf_k", type=int, default=60)
    p.add_argument("--bge_len", type=int, default=1024)


def rrf_fuse(rankings, weights, k):
    scores = defaultdict(float)
    for ranked, w in zip(rankings, weights):
        for rank, doc in enumerate(ranked, start=1):
            scores[doc] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def run(args):
    bge_sname = f"bge"
    inputs = args.inputs or [
        str(config.result_path(s, args.mode, args.topk)) for s in ("bm25", bge_sname)
    ]

    runs = [load_jsonl(p) for p in inputs]
    weights = args.weights or [1.0] * len(runs)
    assert len(weights) == len(
        runs
    ), "--weights not same with --inputs."

    n = len(runs[0])
    for r in runs:
        assert len(r) == n, "query count did not match."
    for i in range(n):
        assert (
            len({r[i]["question"] for r in runs}) == 1
        ), f"query sorting is invalid. {i}"

    questions = runs[0]
    queries = [x["question"] for x in questions]
    gold_ids = [str(x["gold_dataset_id"]) for x in questions]
    ks = get_ks(args.topk)

    # comparing
    results = {}
    for path, r in zip(inputs, runs):
        name = Path(path).stem.split("_results")[0]
        results[name] = evaluate([x["retrieved"] for x in r], gold_ids, ks)

    # fuse
    ranked_all, scores_all = [], []
    for i in range(n):
        fused = rrf_fuse([r[i]["retrieved"] for r in runs], weights, args.rrf_k)[
            : args.topk
        ]
        ranked_all.append([d for d, _ in fused])
        scores_all.append([s for _, s in fused])
    results[f"rrf(k={args.rrf_k}, w={weights})"] = evaluate(ranked_all, gold_ids, ks)

    out = config.result_path("rrf", args.mode, args.topk)
    save_results(out, questions, queries, gold_ids, ranked_all, scores_all)

    # comparing table
    metrics = list(next(iter(results.values())).keys())
    print(f"\n#queries={n}  mode={args.mode}  topk={args.topk}")
    print(f"{'sistem':32s}" + "".join(f"{m:>11s}" for m in metrics))
    for name, res in results.items():
        print(f"{name:32s}" + "".join(f"{res[m]:11.4f}" for m in metrics))
