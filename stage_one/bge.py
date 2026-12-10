import numpy as np

from . import config
from .utils import (
    check_data,
    load_questions,
    load_tables,
    report,
    save_results,
)


def add_arguments(p):
    p.add_argument("--model", default="BAAI/bge-m3")
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--rebuild", action="store_true")


def run(args):
    import torch
    from sentence_transformers import SentenceTransformer

    table_ids, texts = load_tables(args)
    questions, queries, gold_ids = load_questions(args)
    check_data(table_ids, texts, gold_ids)

    # --- model ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = args.max_len
    if device == "cuda":
        model.half()
    print(f"\nmodel={args.model}  device={device}  max_len={args.max_len}")

    # --- encoding corpus (with cache) ---
    cache = config.bge_cache_path(args.mode, args.max_len)
    
    if cache.exists() and not args.rebuild:
        doc_emb = np.load(cache)
        assert len(doc_emb) == len(
            table_ids
        ), "Cache not match with tabel, executing with --rebuild"
        print(f"embedding corpus loaded from cache: {cache.name}")
    else:
        doc_emb = model.encode(
            texts,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        np.save(cache, doc_emb)

    # --- encoding query ---
    q_emb = model.encode(
        queries,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # --- retrieval (cosine similarity) ---
    sims = q_emb.astype(np.float32) @ doc_emb.astype(np.float32).T
    ranked_all, scores_all = [], []
    for s in sims:
        top = np.argsort(-s)[: args.topk]
        ranked_all.append([table_ids[i] for i in top])
        scores_all.append([float(s[i]) for i in top])

    s_name = f"bge"
    out = config.result_path(s_name, args.mode, args.topk)
    save_results(out, questions, queries, gold_ids, ranked_all, scores_all)
    report(ranked_all, gold_ids, args, len(table_ids))
