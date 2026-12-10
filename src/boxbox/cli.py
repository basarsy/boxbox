import argparse
import logging

from boxbox.data.ingest import ingest_race, ingest_seasons
from boxbox.data.store import RaceKey


def _seasons(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(s)]


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(prog="boxbox")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="download races from OpenF1 into the local store")
    ing.add_argument("--season", required=True, help="e.g. 2024 or 2023-2026")
    ing.add_argument("--round", type=int, default=None)
    ing.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "ingest":
        seasons = _seasons(args.season)
        if args.round is not None:
            for s in seasons:
                ok = ingest_race(RaceKey(s, args.round), force=args.force)
                print(f"OK {s}/{args.round}" if ok else f"SKIP {s}/{args.round}: session unavailable")
        else:
            ingest_seasons(seasons, force=args.force)


if __name__ == "__main__":
    main()
