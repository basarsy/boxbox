import argparse
import logging

from boxbox.data.ingest import ingest_race, ingest_seasons, refresh_track_status
from boxbox.data.store import RaceKey, list_races
from boxbox.replay.build import build_race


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
    bld = sub.add_parser("build", help="derive replay artifacts from the raw store")
    bld.add_argument("--season", type=int, default=None)
    bld.add_argument("--round", type=int, default=None)
    bld.add_argument("--all", action="store_true", help="build every ingested race")
    ref = sub.add_parser("refresh-status", help="re-read race control for stored races and rebuild track status")
    ref.add_argument("--season", required=True, help="e.g. 2026 or 2023-2026")
    sub.add_parser("serve", help="serve the replay API on 127.0.0.1:8000")
    args = p.parse_args(argv)
    if args.cmd == "ingest":
        seasons = _seasons(args.season)
        if args.round is not None:
            for s in seasons:
                ok = ingest_race(RaceKey(s, args.round), force=args.force)
                print(f"OK {s}/{args.round}" if ok else f"SKIP {s}/{args.round}: not ingested, see the warning above")
        else:
            ingest_seasons(seasons, force=args.force)
    elif args.cmd == "build":
        if args.all:
            keys = list_races()
        elif args.season is not None and args.round is not None:
            keys = [RaceKey(args.season, args.round)]
        else:
            p.error("build needs --all or both --season and --round")
        skipped = 0
        for key in keys:
            try:
                build_race(key)
            except Exception as e:  # noqa: BLE001 - one bad race must not stop the rest
                skipped += 1
                print(f"SKIP {key.season}/{key.round}: {e}")
                continue
            print(f"BUILT {key.season}/{key.round}")
        if skipped:
            raise SystemExit(1)
    elif args.cmd == "refresh-status":
        seasons = set(_seasons(args.season))
        for key in [k for k in list_races() if k.season in seasons]:
            if refresh_track_status(key):
                build_race(key)
                print(f"CHANGED {key.season}/{key.round}")
            else:
                print(f"UNCHANGED {key.season}/{key.round}")
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("boxbox.api.app:create_app", factory=True, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
