import argparse

from . import baseline, bge, config, rrf
from .utils import print_args


def common_parser():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--questions", default=str(config.QUESTIONS_PATH))
    p.add_argument("--tables", default=str(config.TABLES_PATH))
    p.add_argument("--gold_key", default=config.GOLD_KEY)
    p.add_argument("--query_key", default=config.QUERY_KEY)
    p.add_argument("--row_mode", default=config.ROW_MODE, choices=config.ROW_MODES)
    p.add_argument("--row_offset", type=int, default=config.ROW_OFFSET)
    p.add_argument("--topk", type=int, default=config.TOPK)
    p.add_argument(
        "--table_source", default=config.TABLE_SOURCE, choices=config.TABLE_SOURCES
    )
    p.add_argument("--n_tables", type=int, default=config.N_TABLES)
    p.add_argument("--table_results", default=None)
    p.add_argument("--table_mode", default="full")
    p.add_argument("--table_topk", type=int, default=10)
    return p


def main():
    parser = argparse.ArgumentParser(prog="python -m stage-two")
    sub = parser.add_subparsers(dest="command", required=True)
    common = common_parser()

    baseline.add_arguments(
        sub.add_parser("baseline", parents=[common], help="BM25 row retrieval")
    )
    bge.add_arguments(
        sub.add_parser("bge", parents=[common], help="BGE-M3 dense row retrieval")
    )
    rrf.add_arguments(
        sub.add_parser("rrf", parents=[common], help="Reciprocal Rank Fusion")
    )

    args = parser.parse_args()
    print_args(args)
    {"baseline": baseline.run, "bge": bge.run, "rrf": rrf.run}[args.command](args)


if __name__ == "__main__":
    main()
