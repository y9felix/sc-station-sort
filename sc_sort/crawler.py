from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import urllib.error

from sc_sort.indexer import TrackRecord, normalize_sc_url
from sc_sort.soundcloud import SCTrack, SoundCloudClient


@dataclass(slots=True)
class CrawlResult:
    local_by_id: dict[int, TrackRecord]
    stations: dict[int, list[int]]
    track_meta: dict[int, SCTrack]
    consistent_artists: set[str]


def _norm_artist(artist: str) -> str:
    return artist.strip().lower()


def _evenly_spaced_indices(length: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    if count == 1:
        return [0]
    return [(i * (length - 1)) // (count - 1) for i in range(count)]


def _dedupe_station_ids(tracks: list[SCTrack]) -> list[int]:
    seen: set[int] = set()
    ids: list[int] = []
    for track in tracks:
        if track.sc_id not in seen:
            seen.add(track.sc_id)
            ids.append(track.sc_id)
    return ids


def _station_overlap(
    ids_a: set[int],
    ids_b: set[int],
    artists_a: set[str],
    artists_b: set[str],
) -> float:
    id_union = ids_a | ids_b
    id_jaccard = (len(ids_a & ids_b) / len(id_union)) if id_union else 0.0
    artist_union = artists_a | artists_b
    artist_jaccard = (
        (len(artists_a & artists_b) / len(artist_union)) if artist_union else 0.0
    )
    return min(1.0, id_jaccard + artist_jaccard)


def _mean_pairwise_overlap(
    sampled_ids: list[int],
    stations: dict[int, list[int]],
    track_meta: dict[int, SCTrack],
    other_local_artists: set[str],
) -> float:
    if len(sampled_ids) < 2:
        return 0.0
    station_id_sets = [set(stations[sid]) for sid in sampled_ids]
    station_artist_sets = [
        {
            _norm_artist(track_meta[tid].artist)
            for tid in stations[sid]
            if tid in track_meta
            and _norm_artist(track_meta[tid].artist) in other_local_artists
        }
        for sid in sampled_ids
    ]
    total = 0.0
    pairs = 0
    for i in range(len(sampled_ids)):
        for j in range(i + 1, len(sampled_ids)):
            total += _station_overlap(
                station_id_sets[i],
                station_id_sets[j],
                station_artist_sets[i],
                station_artist_sets[j],
            )
            pairs += 1
    return total / pairs if pairs else 0.0


def _sample_tracks(
    remaining: list[TrackRecord],
    target_count: int,
    client: SoundCloudClient,
    sampled_ids: list[int],
    sampled_id_set: set[int],
    local_by_id: dict[int, TrackRecord],
    stations: dict[int, list[int]],
    track_meta: dict[int, SCTrack],
) -> None:
    while len(sampled_ids) < target_count and remaining:
        need = target_count - len(sampled_ids)
        indices = _evenly_spaced_indices(len(remaining), need)
        batch = [remaining[i] for i in indices]
        for idx in reversed(indices):
            del remaining[idx]
        for record in batch:
            if not record.sc_url:
                continue
            try:
                sc_track = client.resolve_track(record.sc_url)
            except urllib.error.HTTPError as exc:
                exc.close()
                continue
            except (urllib.error.URLError, TimeoutError, OSError):
                continue
            if sc_track is None:
                continue
            local_by_id.setdefault(sc_track.sc_id, record)
            track_meta[sc_track.sc_id] = sc_track
            if sc_track.sc_id not in stations:
                try:
                    station_tracks = client.fetch_station(sc_track.sc_id)
                except urllib.error.HTTPError as exc:
                    exc.close()
                    continue
                except (urllib.error.URLError, TimeoutError, OSError):
                    continue
                for st_track in station_tracks:
                    track_meta[st_track.sc_id] = st_track
                stations[sc_track.sc_id] = _dedupe_station_ids(station_tracks)
            if sc_track.sc_id not in sampled_id_set:
                sampled_id_set.add(sc_track.sc_id)
                sampled_ids.append(sc_track.sc_id)


def _has_conflicting_tags(
    sampled_ids: list[int],
    track_meta: dict[int, SCTrack],
    local_artists: set[str],
) -> bool:
    from sc_sort.cluster import _extract_specific_tags, _normalize_token

    excluded = {
        tok
        for a in local_artists
        if (tok := _normalize_token(a)) is not None
    }
    for sid in sampled_ids:
        meta = track_meta.get(sid)
        if meta is not None:
            tok = _normalize_token(meta.artist)
            if tok is not None:
                excluded.add(tok)

    non_empty_tags: list[set[str]] = []
    for sid in sampled_ids:
        meta = track_meta.get(sid)
        if meta is None:
            continue
        tags = _extract_specific_tags(meta, excluded)
        if tags:
            non_empty_tags.append(tags)

    for i in range(len(non_empty_tags)):
        for j in range(i + 1, len(non_empty_tags)):
            if non_empty_tags[i].isdisjoint(non_empty_tags[j]):
                return True
    return False


def crawl_library(
    records: list[TrackRecord],
    client: SoundCloudClient,
    initial_per_artist: int = 2,
    max_per_artist: int = 8,
    consistency_threshold: float = 0.6,
    crawl_all: bool = False,
) -> CrawlResult:
    by_artist: dict[str, list[TrackRecord]] = {}
    local_artists: set[str] = set()
    for record in records:
        norm = _norm_artist(record.artist)
        if norm:
            local_artists.add(norm)
        if record.sc_url:
            by_artist.setdefault(record.artist, []).append(record)

    local_by_id: dict[int, TrackRecord] = {}
    stations: dict[int, list[int]] = {}
    track_meta: dict[int, SCTrack] = {}
    consistent_artists: set[str] = set()

    initial_target = max(0, initial_per_artist)
    max_target = max(0, max_per_artist)

    for artist, artist_records in by_artist.items():
        remaining = list(artist_records)
        sampled_ids: list[int] = []
        sampled_id_set: set[int] = set()

        if crawl_all:
            _sample_tracks(
                remaining,
                len(remaining),
                client,
                sampled_ids,
                sampled_id_set,
                local_by_id,
                stations,
                track_meta,
            )
            continue

        _sample_tracks(
            remaining,
            initial_target,
            client,
            sampled_ids,
            sampled_id_set,
            local_by_id,
            stations,
            track_meta,
        )

        other_local_artists = local_artists - {_norm_artist(artist)}
        if len(sampled_ids) >= 2:
            overlap = _mean_pairwise_overlap(
                sampled_ids,
                stations,
                track_meta,
                other_local_artists,
            )
            if overlap >= consistency_threshold and not _has_conflicting_tags(
                sampled_ids, track_meta, local_artists
            ):
                consistent_artists.add(artist)
                continue

        if max_target > len(sampled_ids) and remaining:
            _sample_tracks(
                remaining,
                max_target,
                client,
                sampled_ids,
                sampled_id_set,
                local_by_id,
                stations,
                track_meta,
            )

    if isinstance(client, SoundCloudClient):
        norm_by_record: dict[Path, str] = {}
        url_set: set[str] = set()
        for rec in records:
            if rec.sc_url:
                norm = normalize_sc_url(rec.sc_url) or rec.sc_url.strip()
                if norm:
                    norm_by_record[rec.path] = norm
                    url_set.add(norm)
        resolved_by_url, cached_stations, cached_meta = client.load_cached_for_urls(url_set)
        track_meta.update(cached_meta)
        for rec in records:
            norm = norm_by_record.get(rec.path)
            if not norm:
                continue
            sc_track = resolved_by_url.get(norm)
            if sc_track is None:
                continue
            local_by_id.setdefault(sc_track.sc_id, rec)
            track_meta.setdefault(sc_track.sc_id, sc_track)
            if sc_track.sc_id in cached_stations and sc_track.sc_id not in stations:
                stations[sc_track.sc_id] = cached_stations[sc_track.sc_id]

    return CrawlResult(
        local_by_id=local_by_id,
        stations=stations,
        track_meta=track_meta,
        consistent_artists=consistent_artists,
    )


def crawl_unsorted(
    records: list[TrackRecord],
    unsorted_paths: list[Path],
    crawl: CrawlResult,
    client: SoundCloudClient,
    min_reverse_hits: int = 2,
) -> CrawlResult:
    unsorted_set = set(unsorted_paths)
    sampled_paths = {rec.path for rec in crawl.local_by_id.values()}

    url_to_id: dict[str, int] = {}
    for sc_id, rec in crawl.local_by_id.items():
        if rec.sc_url:
            norm = normalize_sc_url(rec.sc_url) or rec.sc_url.strip()
            if norm:
                url_to_id[norm] = sc_id
    for sc_id, meta in crawl.track_meta.items():
        if meta.url:
            norm = normalize_sc_url(meta.url) or meta.url.strip()
            if norm:
                url_to_id.setdefault(norm, sc_id)

    reverse_hits: Counter[int] = Counter()
    for sid, st_ids in crawl.stations.items():
        for tid in st_ids:
            if tid != sid:
                reverse_hits[tid] += 1

    by_artist: dict[str, list[TrackRecord]] = {}
    for rec in records:
        if rec.path in unsorted_set and rec.path not in sampled_paths and rec.sc_url:
            by_artist.setdefault(rec.artist, []).append(rec)

    queues = [sorted(recs, key=lambda r: r.path.name) for _, recs in sorted(by_artist.items())]
    ordered: list[TrackRecord] = []
    idx = 0
    while True:
        added = False
        for q in queues:
            if idx < len(q):
                ordered.append(q[idx])
                added = True
        if not added:
            break
        idx += 1

    for rec in ordered:
        norm = normalize_sc_url(rec.sc_url or "") or (rec.sc_url or "").strip()
        known_id = url_to_id.get(norm)
        if known_id is not None:
            if known_id in crawl.stations or reverse_hits[known_id] >= min_reverse_hits:
                continue

        try:
            sc_track = client.resolve_track(rec.sc_url or "")
        except urllib.error.HTTPError as exc:
            exc.close()
            continue
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
        if sc_track is None:
            continue
        crawl.local_by_id[sc_track.sc_id] = rec
        crawl.track_meta[sc_track.sc_id] = sc_track
        if norm:
            url_to_id[norm] = sc_track.sc_id
        if sc_track.sc_id in crawl.stations or reverse_hits[sc_track.sc_id] >= min_reverse_hits:
            continue

        try:
            station_tracks = client.fetch_station(sc_track.sc_id)
        except urllib.error.HTTPError as exc:
            exc.close()
            continue
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
        for st_track in station_tracks:
            crawl.track_meta[st_track.sc_id] = st_track
            if st_track.url:
                st_norm = normalize_sc_url(st_track.url) or st_track.url.strip()
                if st_norm:
                    url_to_id.setdefault(st_norm, st_track.sc_id)
            if st_track.sc_id != sc_track.sc_id:
                reverse_hits[st_track.sc_id] += 1
        crawl.stations[sc_track.sc_id] = _dedupe_station_ids(station_tracks)

    return crawl
