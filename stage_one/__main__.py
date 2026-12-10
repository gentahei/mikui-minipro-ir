import argparse

from . import baseline, bge, config, rrf
from .utils import print_args


def common_parser():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--questions", default=str(config.QUESTIONS_PATH))
    p.add_argument("--tables", default=str(config.TABLES_PATH))
    p.add_argument("--gold_key", default=config.GOLD_KEY)
    p.add_argument("--query_key", default=config.QUERY_KEY)
    p.add_argument("--mode", default=config.MODE, choices=config.MODES)
    p.add_argument("--topk", type=int, default=config.TOPK)
    return p


def main():
    parser = argparse.ArgumentParser(prog="python -m models")
    sub = parser.add_subparsers(dest="command", required=True)
    common = common_parser()

    baseline.add_arguments(
        sub.add_parser("baseline", parents=[common], help="BM25 table retrieval")
    )
    bge.add_arguments(
        sub.add_parser("bge", parents=[common], help="BGE-M3 dense table retrieval")
    )
    rrf.add_arguments(
        sub.add_parser("rrf", parents=[common], help="Reciprocal Rank Fusion")
    )

    args = parser.parse_args()
    print_args(args)
    {"baseline": baseline.run, "bge": bge.run, "rrf": rrf.run}[args.command](args)


if __name__ == "__main__":
    main()
