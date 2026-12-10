import numpy as np

from . import config
from .runner import run_system
from .utils import RowStore

DIM = 1024


def add_arguments(p):
    p.add_argument("--model", default=config.BGE_MODEL)
    p.add_argument("--max_len", type=int, default=config.BGE_MAX_LEN)
    p.add_argument("--batch_size", type=int, default=config.BGE_BATCH)
    p.add_argument("--no_cache", action="store_true")


class _Encoder:
    """Encoder dense BGE-M3 (CLS pooling + L2-normalisasi).
    Memakai sentence-transformers bila tersedia; jika tidak, transformers murni.
    Pada GPU dipakai presisi fp16."""

    def __init__(self, name, max_len, batch_size):
        self.max_len, self.batch_size = max_len, batch_size
        try:
            import torch
        except ImportError as e:
            raise SystemExit("Pasang PyTorch dahulu (conda install pytorch -c pytorch)") from e
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            from sentence_transformers import SentenceTransformer

            self.st = SentenceTransformer(name, device=self.device)
            self.st.max_seq_length = max_len
            if self.device == "cuda":
                self.st.half()
            self.backend = "sentence-transformers"
        except ImportError:
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as e:
                raise SystemExit(
                    "Pasang salah satu: conda install -c conda-forge sentence-transformers "
                    "atau transformers"
                ) from e
            self.st = None
            self.tok = AutoTokenizer.from_pretrained(name)
            self.model = AutoModel.from_pretrained(name).to(self.device).eval()
            if self.device == "cuda":
                self.model.half()
            self.backend = "transformers"
        print(f"BGE backend: {self.backend} on {self.device}")

    def encode(self, texts):
        if self.st is not None:
            out = self.st.encode(
                texts, batch_size=self.batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
            return np.asarray(out, dtype=np.float32)
        torch, chunks = self.torch, []
        for i in range(0, len(texts), self.batch_size):
            batch = self.tok(
                texts[i : i + self.batch_size], padding=True, truncation=True,
                max_length=self.max_len, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                cls = self.model(**batch).last_hidden_state[:, 0]
            chunks.append(torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)


def load_cache(path):
    print(path)
    if not path.exists():
        return {}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def save_cache(path, cache):
    np.savez(path, **cache)


class BGEScorer:
    """Dense retrieval BGE-M3 pada baris tabel kandidat; embedding di-cache per tabel (.npz)."""

    def __init__(self, args, corpus, needed, encoder=None):
        self.args = args
        self.enc = encoder or _Encoder(args.model, args.max_len, args.batch_size)
        self.store = RowStore(corpus, args.row_mode, only=needed)
        self.emb = self._embed_tables(needed)

    def _encode(self, texts):
        return self.enc.encode(texts)

    def _embed_tables(self, needed):
        path = config.bge_row_cache_path(self.args.row_mode, self.args.max_len)
        cache = {} if self.args.no_cache else load_cache(path)
        n_rows = {t: self.store.span[t][1] - self.store.span[t][0] for t in needed}
        # cache dianggap valid hanya bila jumlah barisnya sama dengan korpus saat ini
        missing = [t for t in needed if t not in cache or len(cache[t]) != n_rows[t]]
        if missing:
            try:
                from tqdm import tqdm
            except ImportError:  # tanpa tqdm: tetap berjalan tanpa bar
                class tqdm:
                    def __init__(self, *a, **k): pass
                    def __enter__(self): return self
                    def __exit__(self, *a): return False
                    def update(self, n=1): pass
                    def set_postfix(self, **k): pass

            total = sum(n_rows[t] for t in missing)
            print(f"encoding {total} rows from {len(missing)} table(s) "
                  f"({len(needed) - len(missing)} table(s) loaded from cache)")
            bs = self.args.batch_size
            with tqdm(total=total, unit="row", desc="BGE-M3 encode") as bar:
                for t in missing:
                    a, b = self.store.span[t]
                    texts = self.store.texts[a:b]
                    # urutkan menurut panjang -> padding minimal, lalu kembalikan urutan asli
                    order = np.argsort([len(x) for x in texts], kind="stable")
                    parts = []
                    for i in range(0, len(order), bs):
                        idx = order[i : i + bs]
                        parts.append(self._encode([texts[j] for j in idx]))
                        bar.update(len(idx))
                    emb = np.zeros((len(texts), DIM), np.float32)
                    if parts:
                        emb[order] = np.concatenate(parts)
                    cache[t] = emb
                    bar.set_postfix(table=t[:8])
            if not self.args.no_cache:
                save_cache(path, cache)
        return cache

    def score(self, query, table_ids):
        idx = self.store.indices(table_ids)
        if len(idx) == 0:
            return [], np.array([])
        q = self._encode([query])[0]
        mat = np.concatenate([self.emb[t] for t in table_ids], axis=0)
        return [self.store.keys[i] for i in idx], mat @ q


def run(args):
    run_system(args, "bge", BGEScorer)