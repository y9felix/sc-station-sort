import argparse
import sys
from pathlib import Path

from sc_sort.cluster import build_playlists
from sc_sort.crawler import crawl_library, crawl_unsorted
from sc_sort.indexer import index_library
from sc_sort.playlist import write_playlists
from sc_sort.soundcloud import SoundCloudClient


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sc-station-sort",
        description="Sort local SoundCloud MP3 library into genre playlists using station co-occurrence.",
    )
    parser.add_argument(
        "--music-dir",
        type=Path,
        default=Path("~/music"),
        help="Root music directory containing artist subdirectories (default: ~/music)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("~/music/playlists"),
        help="Output directory for generated .m3u8 playlists (default: ~/music/playlists)",
    )
    parser.add_argument(
        "--cache-db",
        type=Path,
        default=Path("~/.cache/sc-station-sort/cache.sqlite"),
        help="SQLite cache database path (default: ~/.cache/sc-station-sort/cache.sqlite)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached SoundCloud metadata only without network requests",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute playlists and print counts without writing files",
    )
    parser.add_argument(
        "--min-clusters",
        type=int,
        default=5,
        help="Minimum number of genre clusters (default: 5)",
    )
    parser.add_argument(
        "--max-clusters",
        type=int,
        default=0,
        help="Maximum number of genre clusters, 0 for unlimited (default: 0)",
    )
    parser.add_argument(
        "--split-above",
        type=int,
        default=0,
        help="Sub-cluster any cluster larger than this many tracks, 0 for cohesion-only splitting (default: 0)",
    )
    parser.add_argument(
        "--graph-per-artist",
        type=int,
        default=0,
        help="Maximum stations per artist used to build Louvain communities, 0 for unlimited (default: 0)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum cluster assignment confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--artist-purity",
        type=float,
        default=0.75,
        help="Minimum fraction of an artist's sampled tracks in one cluster to propagate unsampled tracks (default: 0.75)",
    )
    parser.add_argument(
        "--crawl-unsorted",
        action="store_true",
        help="Crawl stations for remaining unsorted tracks with reverse-hit pruning",
    )
    parser.add_argument(
        "--crawl-all",
        action="store_true",
        help="Crawl stations for every track in the library instead of sampling per artist",
    )
    parser.add_argument(
        "--no-unsorted",
        action="store_true",
        help="Assign any remaining unsorted tracks to their nearest surviving playlist",
    )
    parser.add_argument(
        "--buckets",
        type=str,
        default="",
        help="Comma-separated target playlist genres; folds related clusters and routes others to --unsorted-name",
    )
    parser.add_argument(
        "--unsorted-name",
        type=str,
        default="unsorted",
        help="Filename stem for the catch-all/unsorted playlist (default: unsorted)",
    )
    parser.add_argument(
        "--m3u8gen",
        type=Path,
        default=Path("~/.local/bin/m3u8gen"),
        help="Path to m3u8gen binary (default: ~/.local/bin/m3u8gen)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    music_dir = args.music_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    cache_db = args.cache_db.expanduser()
    m3u8gen_bin = args.m3u8gen.expanduser()

    buckets = [b.strip() for b in args.buckets.split(",") if b.strip()] if args.buckets else None
    if out_dir.resolve() == music_dir.resolve() and not buckets:
        print("error: --out-dir must differ from --music-dir", file=sys.stderr)
        return 1
    if not music_dir.is_dir():
        print(f"error: music directory not found: {music_dir}", file=sys.stderr)
        return 1

    records = index_library(music_dir, cache_db=cache_db)
    client = SoundCloudClient(cache_db=cache_db, offline=args.offline)
    crawl = crawl_library(records, client, crawl_all=args.crawl_all)
    plan = build_playlists(
        records,
        crawl,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
        confidence=args.confidence,
        artist_purity=args.artist_purity,
        split_above=args.split_above,
        graph_per_artist=args.graph_per_artist,
        no_unsorted=args.no_unsorted and not (args.crawl_unsorted and not args.offline and not args.crawl_all),
        buckets=buckets,
        cache_db=cache_db,
    )
    if args.crawl_unsorted and not args.crawl_all and not args.offline and plan.unsorted:
        crawl = crawl_unsorted(records, plan.unsorted, crawl, client)
        plan = build_playlists(
            records,
            crawl,
            min_clusters=args.min_clusters,
            max_clusters=args.max_clusters,
            confidence=args.confidence,
            artist_purity=args.artist_purity,
            split_above=args.split_above,
            graph_per_artist=args.graph_per_artist,
            no_unsorted=args.no_unsorted,
            buckets=buckets,
            cache_db=cache_db,
        )
    try:
        counts = write_playlists(
            plan,
            out_dir,
            m3u8gen_bin,
            dry_run=args.dry_run,
            unsorted_name=args.unsorted_name,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for name, count in counts.items():
        print(f"{name}: {count}")
    return 0
