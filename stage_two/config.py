from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SONE_OUTPUT_DIR = ROOT_DIR / "outputs" / "stage-one"
OUTPUT_DIR = ROOT_DIR / "outputs" / "stage-two"
DATASETS_DIR = ROOT_DIR / "datasets"
CACHE_DIR = ROOT_DIR / "cache"

QUESTIONS_PATH = DATASETS_DIR / "qa.jsonl"
TABLES_PATH = DATASETS_DIR / "tables_province.jsonl"

# QA key value
ID_KEY = "id"  # id pertanyaan (kunci penghubung ke hasil stage-one)
GOLD_KEY = "dataset_id"  # ground truth
QUERY_KEY = "question"  # query
COORD_KEY = "answers_coordinate"  # [[row, col], ...] -> gold row
TEXT_KEY = "answers_text"
OP_KEY = "operation"
TABLE_KEY = "table"  # object tabel / corpus
TABLE_ID_KEY = "id"  # id table

# --- skenario kandidat tabel ---
TABLE_SOURCES = ("gold", "bm25", "bge", "rrf")
TABLE_SOURCE = "gold"
N_TABLES = 1  # jumlah tabel teratas dari stage-one yang diekspansi menjadi kandidat baris

# --- linearisasi baris ---
ROW_MODES = ("cell", "kv", "kv_title")
ROW_MODE = "kv"
ROW_OFFSET = 0  # dikurangkan dari koordinat gold agar menjadi indeks 0-based pada `data`

TOPK = 10
KS = (1, 3, 5, 10)

# --- BGE-M3 ---
BGE_MODEL = "BAAI/bge-m3"
BGE_MAX_LEN = 1024
BGE_BATCH = 16

# --- RRF ---
RRF_K = 60

def sone_result_path(system, mode, topk):
    return SONE_OUTPUT_DIR / f"{system}_results_{mode}_topk{topk}.jsonl"

def table_result_path(system, table_mode, table_topk):
    return sone_result_path(system, table_mode, table_topk)

def row_result_path(system, source, row_mode, n_tables, topk):
    return OUTPUT_DIR / f"rows_{system}_{source}_{row_mode}_n{n_tables}_topk{topk}.jsonl"

def bge_row_cache_path(row_mode, max_len):
    return CACHE_DIR / f"bge_rows_{row_mode}_{max_len}.npz"