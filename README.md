# sc-station-sort

Sort a local SoundCloud MP3 library into `.m3u8` playlists using SoundCloud station co-occurrence and Louvain community detection.

Uploader tags on SoundCloud are noisy and often joke-labeled. `sc-station-sort` treats listener-driven station co-occurrence as the source of truth for clustering and uses tags only at the end to name the resulting playlists.

## How it works

1. **Index (`sc_sort/indexer.py`):** Scans `<music-dir>/<artist>/*.mp3` and extracts SoundCloud track URLs from ID3 metadata (`TXXX` `purl`/`comment`, `COMM`), with an `ffprobe` fallback. Results are cached by file `mtime_ns` in SQLite.
2. **Crawl (`sc_sort/crawler.py`):** Samples tracks per artist (or crawls every track with `--crawl-all`) and fetches each track's 50-track SoundCloud related station and track metadata into `~/.cache/sc-station-sort/cache.sqlite`.
3. **Cluster (`sc_sort/cluster.py`):**
   - Weights station entries by rank (`1 / log2(rank + 2)`) and IDF across all crawled stations.
   - Builds a normalized co-occurrence graph and partitions it with Louvain community detection.
   - Recursively splits low-cohesion communities (`modularity >= 0.25`) and guards merges so distinct sub-scenes stay separate.
   - Recovers coherent small islands (`>= 3` tracks) from remaining live-station tracks via leave-one-out cosine similarity.
   - Caches the base clustering plan in SQLite (`plan_cache`) for fast re-runs.
4. **Name and write (`sc_sort/playlist.py`):** Votes playlist names from local tracks and rank-weighted station neighborhoods, disambiguates sibling splits with secondary tags (such as `trashwave-witch-house`), and writes `.m3u8` files atomically via `m3u8gen`.

## Requirements

- Python 3.11 or newer (standard library only, zero external Python dependencies)
- `m3u8gen` (or any compatible stdin-to-m3u8 filter via `--m3u8gen`)

## Installation

Run directly from the repository:

```bash
./sc-station-sort --help
```

Or install into a virtual environment or user environment with `pip`:

```bash
pip install .
```

## Usage

Crawl new tracks and generate playlists in `~/music/playlists`:

```bash
sc-station-sort --crawl-all
```

Re-run offline from the SQLite cache without network requests:

```bash
sc-station-sort --offline --dry-run
sc-station-sort --offline --out-dir ~/music
```

Fold clusters into specific target genres:

```bash
sc-station-sort --offline --buckets "trashwave,necrotrap,breakcore,jumpstyle,witch-house"
```

## CLI options

| Option | Default | Description |
|---|---|---|
| `--music-dir` | `~/music` | Root music directory containing artist subdirectories |
| `--out-dir` | `~/music/playlists` | Output directory for generated `.m3u8` playlists |
| `--cache-db` | `~/.cache/sc-station-sort/cache.sqlite` | SQLite cache database path |
| `--offline` | `false` | Use cached SoundCloud metadata only |
| `--dry-run` | `false` | Compute playlists and print counts without writing files |
| `--min-clusters` | `5` | Minimum number of genre clusters |
| `--max-clusters` | `0` | Maximum number of genre clusters (`0` for unlimited) |
| `--split-above` | `0` | Sub-cluster any cluster larger than this many tracks (`0` for cohesion-only splitting) |
| `--graph-per-artist` | `0` | Maximum stations per artist in the Louvain graph (`0` for unlimited) |
| `--confidence` | `0.25` | Minimum cluster assignment score |
| `--artist-purity` | `0.75` | Minimum artist track fraction in one cluster for propagation |
| `--crawl-unsorted` | `false` | Crawl stations for remaining unsorted tracks with reverse-hit pruning |
| `--crawl-all` | `false` | Crawl stations for every track in the library |
| `--no-unsorted` | `false` | Assign remaining unsorted tracks to their nearest playlist |
| `--buckets` | `""` | Comma-separated target genres to fold related clusters into |
| `--unsorted-name` | `unsorted` | Filename stem for the unsorted playlist |
| `--m3u8gen` | `~/.local/bin/m3u8gen` | Path to `m3u8gen` binary |

## Tests

```bash
python3 -m unittest discover -s tests
```

## License

MIT
