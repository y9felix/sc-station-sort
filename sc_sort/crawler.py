from dataclasses import dataclass

from sc_sort.indexer import TrackRecord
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
            sc_track = client.resolve_track(record.sc_url)
            if sc_track is None:
                continue
            local_by_id.setdefault(sc_track.sc_id, record)
            track_meta[sc_track.sc_id] = sc_track
            if sc_track.sc_id not in stations:
                station_tracks = client.fetch_station(sc_track.sc_id)
                for st_track in station_tracks:
                    track_meta[st_track.sc_id] = st_track
                stations[sc_track.sc_id] = _dedupe_station_ids(station_tracks)
            if sc_track.sc_id not in sampled_id_set:
                sampled_id_set.add(sc_track.sc_id)
                sampled_ids.append(sc_track.sc_id)


def crawl_library(
    records: list[TrackRecord],
    client: SoundCloudClient,
    initial_per_artist: int = 2,
    max_per_artist: int = 8,
    consistency_threshold: float = 0.6,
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
            if overlap >= consistency_threshold:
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

    return CrawlResult(
        local_by_id=local_by_id,
        stations=stations,
        track_meta=track_meta,
        consistent_artists=consistent_artists,
    )
