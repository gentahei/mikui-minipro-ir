from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs" / "stage-one"
DATASETS_DIR = ROOT_DIR / "datasets"
CACHE_DIR = ROOT_DIR / "cache"

QUESTIONS_PATH = DATASETS_DIR / "qa.jsonl"
TABLES_PATH = DATASETS_DIR / "tables_province.jsonl"

# QA key value
GOLD_KEY = "dataset_id"  # ground truth
QUERY_KEY = "question"  # query
TABLE_KEY = "table"  # object tabel / corpus
TABLE_ID_KEY = "id"  # id table

MODE = "full"
MODES = ("full", "header")
TOPK = 10
KS = (1, 3, 5, 10)


# --- output ---
def result_path(system, mode, topk):
    return OUTPUT_DIR / f"{system}_results_{mode}_topk{topk}.jsonl"


def bge_cache_path(mode, max_len):
    return CACHE_DIR / f"bge_corpus_{mode}_{max_len}.npy"
