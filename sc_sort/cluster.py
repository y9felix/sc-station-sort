import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sc_sort.crawler import CrawlResult
from sc_sort.indexer import TrackRecord, normalize_sc_url
from sc_sort.soundcloud import SCTrack


@dataclass(slots=True)
class PlaylistPlan:
    playlists: dict[str, list[Path]]
    unsorted: list[Path]


def sanitize_genre_name(raw: str) -> str:
    text = (
        unicodedata.normalize("NFKD", str(raw))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "genre"


def _normalize_token(raw: str) -> str | None:
    text = (
        unicodedata.normalize("NFKD", str(raw))
        .encode("ascii", "ignore")
        .decode("ascii")
    ).lower()
    if not re.search(r"[a-z0-9]", text):
        return None
    return sanitize_genre_name(raw)


def _norm_artist(artist: str) -> str:
    return artist.strip().lower()


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    result: list[Path] = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result


def _build_record_mappings(
    records: list[TrackRecord],
    crawl: CrawlResult,
    station_sets: dict[int, set[int]],
) -> tuple[dict[Path, int], dict[str, list[int]], set[str]]:
    path_to_id: dict[Path, int] = {}
    url_to_id: dict[str, int] = {}

    for sc_id, rec in crawl.local_by_id.items():
        path_to_id[rec.path] = sc_id
        if rec.sc_url:
            norm = normalize_sc_url(rec.sc_url) or rec.sc_url.strip()
            if norm:
                url_to_id.setdefault(norm, sc_id)

    for sc_id, meta in crawl.track_meta.items():
        if meta.url:
            norm = normalize_sc_url(meta.url) or meta.url.strip()
            if norm:
                url_to_id.setdefault(norm, sc_id)

    record_sc_id: dict[Path, int] = {}
    for rec in records:
        if not rec.sc_url:
            continue
        sc_id = path_to_id.get(rec.path)
        if sc_id is None:
            norm = normalize_sc_url(rec.sc_url) or rec.sc_url.strip()
            sc_id = url_to_id.get(norm)
        if sc_id is not None:
            record_sc_id[rec.path] = sc_id

    artist_sampled_ids: dict[str, list[int]] = {}
    seen_artist_ids: dict[str, set[int]] = {}
    for sc_id, rec in crawl.local_by_id.items():
        if sc_id not in station_sets:
            continue
        norm_art = _norm_artist(rec.artist)
        if not norm_art:
            continue
        seen = seen_artist_ids.setdefault(norm_art, set())
        if sc_id not in seen:
            seen.add(sc_id)
            artist_sampled_ids.setdefault(norm_art, []).append(sc_id)

    consistent_norm = {_norm_artist(a) for a in crawl.consistent_artists if _norm_artist(a)}
    return record_sc_id, artist_sampled_ids, consistent_norm


def _build_excluded_artists(crawl: CrawlResult, records: list[TrackRecord]) -> set[str]:
    excluded: set[str] = set()
    for rec in records:
        tok = _normalize_token(rec.artist)
        if tok is not None:
            excluded.add(tok)
            excluded.add(tok.replace("-", ""))
    for rec in crawl.local_by_id.values():
        tok = _normalize_token(rec.artist)
        if tok is not None:
            excluded.add(tok)
            excluded.add(tok.replace("-", ""))
    for meta in crawl.track_meta.values():
        tok = _normalize_token(meta.artist)
        if tok is not None:
            excluded.add(tok)
            excluded.add(tok.replace("-", ""))
    return excluded


def _extract_specific_tags(track: SCTrack, excluded_artists: set[str]) -> set[str]:
    result: set[str] = set()
    for raw in (track.genre, *track.tags):
        tok = _normalize_token(raw)
        if (
            tok is None
            or tok.isdigit()
            or tok in _UMBRELLA_TAGS
            or tok in excluded_artists
        ):
            continue
        result.add(tok)
    return result


def _build_tag_sets(crawl: CrawlResult, records: list[TrackRecord]) -> dict[int, set[str]]:
    excluded_artists = _build_excluded_artists(crawl, records)
    return {
        sc_id: _extract_specific_tags(meta, excluded_artists)
        for sc_id, meta in crawl.track_meta.items()
    }


def _build_station_weights(stations: dict[int, list[int]]) -> dict[int, dict[int, float]]:
    weights_by_sid: dict[int, dict[int, float]] = {}
    for sid, st_ids in stations.items():
        if not st_ids:
            continue
        weights: dict[int, float] = {sid: 1.0}
        for rank, tid in enumerate(st_ids):
            w = 1.0 / math.log2(rank + 2)
            if w > weights.get(tid, 0.0):
                weights[tid] = w
        weights_by_sid[sid] = weights
    return weights_by_sid


def _build_idf_graph(
    sampled_ids: list[int],
    station_sets: dict[int, set[int]],
    idf: dict[int, float],
    station_weights: dict[int, dict[int, float]] | None = None,
) -> tuple[list[dict[int, float]], float]:
    n = len(sampled_ids)
    adj: list[dict[int, float]] = [{} for _ in range(n)]
    postings: dict[int, list[tuple[int, float]]] = {}

    for idx, sid in enumerate(sampled_ids):
        tset = station_sets[sid]
        sw = station_weights.get(sid) if station_weights is not None else None
        weighted_terms = {
            tid: (sw.get(tid, 1.0) if sw is not None else 1.0) * idf[tid]
            for tid in tset
            if tid in idf
        }
        norm_sq = sum(w * w for w in weighted_terms.values())
        if norm_sq <= 0.0:
            continue
        norm = math.sqrt(norm_sq)
        for tid, w in weighted_terms.items():
            postings.setdefault(tid, []).append((idx, w / norm))

    for entries in postings.values():
        if len(entries) < 2:
            continue
        for i in range(len(entries)):
            u, wu = entries[i]
            for j in range(i + 1, len(entries)):
                v, wv = entries[j]
                weight = wu * wv
                if weight > 0.0:
                    adj[u][v] = adj[u].get(v, 0.0) + weight
                    adj[v][u] = adj[v].get(u, 0.0) + weight

    two_m = sum(sum(nbrs.values()) for nbrs in adj)
    return adj, two_m


def _louvain(adj: list[dict[int, float]], n: int, gamma: float) -> list[list[int]]:
    if n == 0:
        return []
    two_m = sum(sum(nbrs.values()) for nbrs in adj)
    if two_m <= 0.0:
        return [[i] for i in range(n)]

    cur_n = n
    cur_adj: list[dict[int, float]] = [dict(nbrs) for nbrs in adj]
    self_loops = [0.0] * cur_n
    deg = [sum(nbrs.values()) for nbrs in cur_adj]
    members = [[i] for i in range(cur_n)]

    while True:
        comm = list(range(cur_n))
        tot = list(deg)
        moved_any = False

        for _ in range(50):
            moved_pass = False
            for u in range(cur_n):
                ku = deg[u]
                if ku <= 0.0:
                    continue
                cu = comm[u]
                tot[cu] -= ku

                nbr_weights: dict[int, float] = {}
                for v, w in cur_adj[u].items():
                    cv = comm[v]
                    nbr_weights[cv] = nbr_weights.get(cv, 0.0) + w

                best_c = cu
                best_gain = nbr_weights.get(cu, 0.0) - gamma * (ku * tot[cu]) / two_m

                for c, kin in nbr_weights.items():
                    if c == cu:
                        continue
                    gain = kin - gamma * (ku * tot[c]) / two_m
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_c = c

                if best_gain < -1e-12 and tot[cu] > 0.0:
                    for cand in range(cur_n):
                        if tot[cand] == 0.0:
                            best_c = cand
                            break

                comm[u] = best_c
                tot[best_c] += ku
                if best_c != cu:
                    moved_pass = True
                    moved_any = True

            if not moved_pass:
                break

        unique_comms = sorted(set(comm), key=lambda c: comm.index(c))
        if not moved_any or len(unique_comms) == cur_n:
            break

        remap = {c: idx for idx, c in enumerate(unique_comms)}
        next_n = len(unique_comms)
        next_members: list[list[int]] = [[] for _ in range(next_n)]
        next_self = [0.0] * next_n
        next_adj: list[dict[int, float]] = [{} for _ in range(next_n)]

        for u in range(cur_n):
            cu = remap[comm[u]]
            next_members[cu].extend(members[u])
            next_self[cu] += self_loops[u]
            for v, w in cur_adj[u].items():
                if v > u:
                    cv = remap[comm[v]]
                    if cu == cv:
                        next_self[cu] += 2.0 * w
                    else:
                        next_adj[cu][cv] = next_adj[cu].get(cv, 0.0) + w
                        next_adj[cv][cu] = next_adj[cv].get(cu, 0.0) + w

        cur_n = next_n
        cur_adj = next_adj
        self_loops = next_self
        deg = [self_loops[i] + sum(cur_adj[i].values()) for i in range(cur_n)]
        members = next_members

    return members


def _modularity(
    adj: list[dict[int, float]], clusters: list[list[int]], two_m: float
) -> float:
    if two_m <= 0.0:
        return 0.0
    deg = [sum(nbrs.values()) for nbrs in adj]
    total = 0.0
    for cluster in clusters:
        cset = set(cluster)
        e_in = 0.0
        k_sum = 0.0
        for u in cluster:
            k_sum += deg[u]
            for v, w in adj[u].items():
                if v in cset:
                    e_in += w
        total += (e_in / two_m) - (k_sum / two_m) ** 2
    return total


def _valid_clusters(
    clusters: list[list[int]],
    node_weights: list[float],
    min_cluster_size: int,
) -> list[list[int]]:
    threshold = min_cluster_size - 1e-9
    return [c for c in clusters if sum(node_weights[u] for u in c) >= threshold]


def _sweep_gammas(
    eval_gamma,
    gammas: list[float],
    min_clusters: int,
    max_clusters: int,
    increasing: bool,
) -> list[list[int]] | None:
    prev_g = 1.0
    for g in gammas:
        valid_g, _ = eval_gamma(g)
        count = len(valid_g)
        if min_clusters <= count <= max_clusters:
            return valid_g
        overshot = count > max_clusters if increasing else count < min_clusters
        if overshot:
            lo, hi = (prev_g, g) if increasing else (g, prev_g)
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                valid_m, _ = eval_gamma(mid)
                m_count = len(valid_m)
                if min_clusters <= m_count <= max_clusters:
                    return valid_m
                if m_count < min_clusters:
                    lo = mid
                else:
                    hi = mid
            return None
        prev_g = g
    return None


def _select_clusters(
    adj: list[dict[int, float]],
    two_m: float,
    node_weights: list[float],
    min_clusters: int,
    max_clusters: int,
    min_cluster_size: int,
) -> list[list[int]]:
    n = len(adj)
    if n == 0:
        return []

    cache: dict[float, tuple[list[list[int]], float]] = {}

    def eval_gamma(gamma: float) -> tuple[list[list[int]], float]:
        key = round(gamma, 6)
        if key not in cache:
            raw = _louvain(adj, n, gamma)
            valid = _valid_clusters(raw, node_weights, min_cluster_size)
            mod = _modularity(adj, raw, two_m)
            cache[key] = (valid, mod)
        return cache[key]

    valid_1, _ = eval_gamma(1.0)
    if min_clusters <= len(valid_1) and (max_clusters <= 0 or len(valid_1) <= max_clusters):
        return valid_1

    upper = max_clusters if max_clusters > 0 else 1_000_000_000
    if len(valid_1) < min_clusters:
        found = _sweep_gammas(
            eval_gamma,
            [1.2, 1.5, 1.8, 2.2, 2.8, 3.5, 4.5, 6.0, 8.0, 12.0],
            min_clusters,
            upper,
            increasing=True,
        )
    else:
        found = _sweep_gammas(
            eval_gamma,
            [0.85, 0.7, 0.55, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01],
            min_clusters,
            upper,
            increasing=False,
        )
    if found is not None:
        return found

    candidates = list(cache.values())

    def rank_key(item: tuple[list[list[int]], float]) -> tuple[int, int, float]:
        valid, mod = item
        count = len(valid)
        if min_clusters <= count <= upper:
            return (0, 0, -mod)
        if count > upper:
            return (1, count - upper, -mod)
        return (2, min_clusters - count, -mod)

    best_valid, _ = min(candidates, key=rank_key)
    if max_clusters > 0 and len(best_valid) > max_clusters:
        best_valid = sorted(
            best_valid,
            key=lambda c: (-sum(node_weights[u] for u in c), min(c)),
        )[:max_clusters]
    return best_valid


def _has_competing_genres(
    cluster: list[int],
    graph_ids: list[int],
    tag_sets: dict[int, set[str]],
) -> bool:
    counts: Counter[str] = Counter()
    seed_tags: list[set[str]] = []
    for u in cluster:
        tset = tag_sets.get(graph_ids[u])
        if tset:
            seed_tags.append(tset)
            for tag in tset:
                counts[tag] += 1
    frequent = [(tag, cnt) for tag, cnt in counts.most_common() if cnt >= 6]
    if len(frequent) < 2:
        return False
    top_tag, top_cnt = frequent[0]
    for other_tag, other_cnt in frequent[1:]:
        if other_cnt < 0.35 * top_cnt:
            break
        co_occur = sum(1 for tset in seed_tags if top_tag in tset and other_tag in tset)
        if co_occur < 0.25 * other_cnt:
            return True
    return False


def _artist_has_conflicting_tags(
    sids: list[int] | tuple[int, ...],
    tag_sets: dict[int, set[str]],
) -> bool:
    non_empty = [tag_sets[sid] for sid in sids if tag_sets.get(sid)]
    if len(non_empty) < 2:
        return False
    for i in range(len(non_empty)):
        for j in range(i + 1, len(non_empty)):
            if non_empty[i].isdisjoint(non_empty[j]):
                return True
    return False


def _split_low_cohesion_clusters(
    clusters: list[list[int]],
    adj: list[dict[int, float]],
    node_weights: list[float],
    min_cluster_size: int,
    split_above: int = 0,
    depth: int = 0,
    graph_ids: list[int] | None = None,
    tag_sets: dict[int, set[str]] | None = None,
    expanded_weights: list[float] | None = None,
    min_modularity: float = 0.25,
) -> list[list[int]]:
    if depth >= 4:
        return clusters

    result: list[list[int]] = []
    for cluster in clusters:
        if len(cluster) < 2 * min_cluster_size:
            result.append(cluster)
            continue

        idx_map = {u: i for i, u in enumerate(cluster)}
        sub_adj: list[dict[int, float]] = [{} for _ in cluster]
        for i, u in enumerate(cluster):
            for v, w in adj[u].items():
                j = idx_map.get(v)
                if j is not None:
                    sub_adj[i][j] = w
        sub_two_m = sum(sum(nbrs.values()) for nbrs in sub_adj)
        if sub_two_m <= 0.0:
            result.append(cluster)
            continue
        sub_weights = [node_weights[u] for u in cluster]

        split_parts: list[list[int]] | None = None
        raw = _louvain(sub_adj, len(cluster), 1.0)
        valid = _valid_clusters(raw, sub_weights, min_cluster_size)
        if len(valid) >= 2 and _modularity(sub_adj, raw, sub_two_m) >= min_modularity:
            split_parts = [[cluster[i] for i in part] for part in valid]
        elif split_above > 0:
            weight = sum(node_weights[u] for u in cluster)
            exp_weight = (
                sum(expanded_weights[u] for u in cluster)
                if expanded_weights is not None
                else weight
            )
            if weight > max(60, split_above // 3) or exp_weight > split_above:
                for gamma in (1.2, 1.5, 2.0, 3.0, 5.0):
                    raw = _louvain(sub_adj, len(cluster), gamma)
                    valid = _valid_clusters(raw, sub_weights, min_cluster_size)
                    if len(valid) >= 2:
                        split_parts = [[cluster[i] for i in part] for part in valid]
                        break

        if split_parts is None:
            result.append(cluster)
        else:
            result.extend(
                _split_low_cohesion_clusters(
                    split_parts,
                    adj,
                    node_weights,
                    min_cluster_size,
                    split_above=split_above,
                    depth=depth + 1,
                    graph_ids=graph_ids,
                    tag_sets=tag_sets,
                    expanded_weights=expanded_weights,
                    min_modularity=min_modularity,
                )
            )
    return result


_split_oversized_clusters = _split_low_cohesion_clusters


def _score_track_clusters(
    tset: set[int],
    exclude_sid: int | None,
    station_sets: dict[int, set[int]],
    idf: dict[int, float],
    cluster_ids: list[set[int]],
    cluster_tf: list[Counter[int]],
    total_tf: Counter[int],
    clustered_sids: set[int],
    station_weights: dict[int, dict[int, float]] | None = None,
) -> list[float]:
    sw = (
        station_weights.get(exclude_sid)
        if (station_weights is not None and exclude_sid is not None)
        else None
    )
    term_weights = {
        tid: (sw.get(tid, 1.0) if sw is not None else 1.0) * idf[tid]
        for tid in tset
        if tid in idf
    }
    denom = sum(term_weights.values())
    if denom <= 0.0:
        return [0.0] * len(cluster_ids)

    excl_set = station_sets.get(exclude_sid, set()) if exclude_sid is not None else set()
    scores: list[float] = []
    for k, cids in enumerate(cluster_ids):
        num = 0.0
        ctf = cluster_tf[k]
        apply_excl = (
            exclude_sid is not None
            and exclude_sid in clustered_sids
            and not (len(cids) == 1 and exclude_sid in cids)
        )
        for tid, w_tid in term_weights.items():
            tot = total_tf.get(tid, 0)
            if tot <= 0:
                continue
            if apply_excl and tid in excl_set:
                tot_eff = tot - 1
                ck = ctf.get(tid, 0) - (1 if exclude_sid in cids else 0)
            else:
                tot_eff = tot
                ck = ctf.get(tid, 0)
            if tot_eff > 0 and ck > 0:
                num += w_tid * (ck / tot_eff)
        scores.append(num / denom)
    return scores


_GENERIC_GENRES = frozenset(
    {
        "electronic",
        "dance-and-edm",
        "hip-hop-and-rap",
        "pop",
        "rock",
        "alternative-rock",
        "indie",
        "world",
        "religion-and-spirituality",
        "folk-and-singer-songwriter",
    }
)

_UMBRELLA_TAGS = _GENERIC_GENRES | frozenset(
    {
        "music",
        "audio",
        "underground",
        "experimental",
        "remix",
        "bootleg",
        "nightcore",
        "10000",
        "alternative",
        "soundtrack",
        "bass",
        "edm",
    }
)


def _add_meta_votes(
    votes: Counter[str],
    meta,
    weight: float,
    sources: Counter[str] | None = None,
) -> None:
    seen: set[str] = set()
    genre_tok = _normalize_token(meta.genre)
    if genre_tok is not None:
        g_mult = 0.35 if genre_tok in _GENERIC_GENRES else 2.5
        votes[genre_tok] += g_mult * weight
        seen.add(genre_tok)
    for tag in meta.tags:
        tag_tok = _normalize_token(tag)
        if tag_tok is not None:
            t_mult = 0.25 if tag_tok in _GENERIC_GENRES else 1.0
            votes[tag_tok] += t_mult * weight
            seen.add(tag_tok)
    if sources is not None:
        for tok in seen:
            sources[tok] += 1


def _collect_cluster_votes(
    cluster_cids: set[int],
    assigned_items: list[tuple[int | None, float]],
    station_sets: dict[int, set[int]],
    crawl: CrawlResult,
    confidence: float,
    station_weights: dict[int, dict[int, float]] | None = None,
) -> tuple[Counter[str], Counter[str], int]:
    high_conf_threshold = max(confidence, 0.4)
    sampled_items = [item for item in assigned_items if item[0] is not None]
    high_items = [item for item in sampled_items if item[1] >= high_conf_threshold]
    if not high_items:
        high_items = sampled_items

    votes: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    n_meta_items = 0
    seen_local: set[int] = set()
    for sc_id, score in high_items:
        meta = crawl.track_meta.get(sc_id)
        if meta is not None:
            _add_meta_votes(votes, meta, score, sources)
            n_meta_items += 1
            seen_local.add(sc_id)

    neighbor_weight_sum: dict[int, float] = {}
    for sid in cluster_cids:
        sw = station_weights.get(sid) if station_weights is not None else None
        for tid in station_sets.get(sid, ()):
            if tid in seen_local:
                continue
            w = sw.get(tid, 1.0) if sw is not None else 1.0
            neighbor_weight_sum[tid] = neighbor_weight_sum.get(tid, 0.0) + w

    neighbor_scale = 0.25 if votes else 1.0
    for tid, w_sum in neighbor_weight_sum.items():
        meta = crawl.track_meta.get(tid)
        if meta is not None:
            _add_meta_votes(votes, meta, neighbor_scale * w_sum, sources)
            n_meta_items += 1
    return votes, sources, n_meta_items


def _name_clusters(
    surviving: set[int],
    cluster_ids: list[set[int]],
    assigned_meta_items: list[list[tuple[int | None, float]]],
    station_sets: dict[int, set[int]],
    crawl: CrawlResult,
    confidence: float,
    excluded_artists: set[str] | None = None,
    idf: dict[int, float] | None = None,
    cluster_artists: dict[int, set[str]] | None = None,
    station_weights: dict[int, dict[int, float]] | None = None,
    secondary_tags_out: dict[int, list[str]] | None = None,
) -> dict[int, str]:
    votes_by_cluster: dict[int, Counter[str]] = {}
    sources_by_cluster: dict[int, Counter[str]] = {}
    meta_counts: dict[int, int] = {}
    for k in surviving:
        votes, sources, n_meta = _collect_cluster_votes(
            cluster_ids[k],
            assigned_meta_items[k],
            station_sets,
            crawl,
            confidence,
            station_weights=station_weights,
        )
        votes_by_cluster[k] = votes
        sources_by_cluster[k] = sources
        meta_counts[k] = n_meta

    excl = excluded_artists or set()
    filtered_votes: dict[int, Counter[str]] = {}
    for k, votes in votes_by_cluster.items():
        filtered_votes[k] = Counter(
            {
                tok: val
                for tok, val in votes.items()
                if tok not in excl and not tok.isdigit()
            }
        )
    votes_by_cluster = filtered_votes

    hyphenated_totals: dict[str, Counter[str]] = {}
    unhyphenated_totals: Counter[str] = Counter()
    for votes in votes_by_cluster.values():
        for tok, val in votes.items():
            if "-" in tok:
                hyphenated_totals.setdefault(tok.replace("-", ""), Counter())[tok] += val
            else:
                unhyphenated_totals[tok] += val
    canonical_map: dict[str, str] = {}
    for collapsed, counts in hyphenated_totals.items():
        best_h, best_h_val = min(counts.items(), key=lambda item: (-item[1], item[0]))
        unhyph_val = unhyphenated_totals.get(collapsed, 0)
        winner = best_h if best_h_val >= unhyph_val else collapsed
        canonical_map[collapsed] = winner
        for htok in counts:
            canonical_map[htok] = winner
    if canonical_map:
        for k, votes in votes_by_cluster.items():
            merged_votes: Counter[str] = Counter()
            merged_sources: Counter[str] = Counter()
            src = sources_by_cluster[k]
            for tok, val in votes.items():
                ctok = canonical_map.get(tok, tok)
                merged_votes[ctok] += val
                if src[tok] > merged_sources[ctok]:
                    merged_sources[ctok] = src[tok]
            votes_by_cluster[k] = merged_votes
            sources_by_cluster[k] = merged_sources

    doc_freq: Counter[str] = Counter()
    for votes in votes_by_cluster.values():
        if not votes:
            continue
        top = max(votes.values())
        for tok, val in votes.items():
            if val >= 0.1 * top:
                doc_freq[tok] += 1

    n_clusters = max(1, len(surviving))
    names: dict[int, str] = {}
    weak_clusters: list[int] = []
    niche_clusters: list[int] = []
    for k, votes in votes_by_cluster.items():
        if not votes:
            names[k] = "genre"
            weak_clusters.append(k)
            continue
        sources = sources_by_cluster[k]
        has_multi_source = any(sources[tok] >= 2 for tok in votes)
        penalize_single = has_multi_source or meta_counts[k] >= 4
        scored = {
            tok: val
            * (1.0 + 0.2 * math.log((1.0 + n_clusters) / (1.0 + doc_freq[tok])))
            * (0.25 if (penalize_single and sources[tok] < 2) else 1.0)
            for tok, val in votes.items()
        }
        winner = min(scored.items(), key=lambda item: (-item[1], item[0]))[0]
        names[k] = winner
        if secondary_tags_out is not None:
            top_score = scored[winner]
            secondary_tags_out[k] = [
                tok
                for tok, sc in sorted(scored.items(), key=lambda item: (-item[1], item[0]))
                if tok != winner
                and tok not in _UMBRELLA_TAGS
                and sources[tok] >= 2
                and sc >= 0.15 * top_score
            ]
        if sources[winner] < 2 and len(cluster_ids[k]) >= 4:
            weak_clusters.append(k)
        elif (
            cluster_artists is not None
            and doc_freq[winner] == 1
            and len(cluster_artists.get(k, ())) < 3
        ):
            niche_clusters.append(k)

    if (weak_clusters or niche_clusters) and idf is not None:
        svecs: dict[int, dict[int, float]] = {}
        for k in surviving:
            svec: dict[int, float] = {}
            for sid in cluster_ids[k]:
                for tid in station_sets.get(sid, ()):
                    w = idf.get(tid, 0.0)
                    if w > 0.0:
                        svec[tid] = svec.get(tid, 0.0) + w
            svecs[k] = _l2_normalize(svec)
        weak_set = set(weak_clusters)
        strong_ks = [k for k in surviving if k not in weak_set and names[k] != "genre"]
        for k in weak_clusters:
            best_name: str | None = None
            best_sim = 0.0
            for v in strong_ks:
                sim = _cosine_sim(svecs[k], svecs[v])
                if sim > best_sim:
                    best_sim = sim
                    best_name = names[v]
            if best_name is not None and best_sim >= 0.03:
                names[k] = best_name
        for k in niche_clusters:
            best_name = None
            best_sim = 0.0
            for v in strong_ks:
                if v == k or len(cluster_ids[v]) <= len(cluster_ids[k]):
                    continue
                sim = _cosine_sim(svecs[k], svecs[v])
                if sim > best_sim:
                    best_sim = sim
                    best_name = names[v]
            if best_name is not None and best_sim >= 0.08:
                names[k] = best_name
    return names


def _l2_normalize(vec: dict) -> dict:
    norm_sq = sum(v * v for v in vec.values())
    if norm_sq <= 0.0:
        return {}
    inv = 1.0 / math.sqrt(norm_sq)
    return {k: v * inv for k, v in vec.items()}


def _cosine_sim(a: dict, b: dict) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def _merge_preserves_cohesion(
    merged_cids: set[int],
    station_sets: dict[int, set[int]],
    idf: dict[int, float],
    adj: list[dict[int, float]] | None = None,
    sid_to_idx: dict[int, int] | None = None,
    min_modularity: float = 0.25,
) -> bool:
    if len(merged_cids) < 4:
        return True
    if adj is not None and sid_to_idx is not None:
        nodes = [sid_to_idx[sid] for sid in merged_cids if sid in sid_to_idx]
        if len(nodes) < 4:
            return True
        idx_map = {u: i for i, u in enumerate(nodes)}
        sub_adj: list[dict[int, float]] = [{} for _ in nodes]
        for i, u in enumerate(nodes):
            for v, w in adj[u].items():
                j = idx_map.get(v)
                if j is not None:
                    sub_adj[i][j] = w
        two_m = sum(sum(nbrs.values()) for nbrs in sub_adj)
        n_nodes = len(nodes)
        mod_limit = 0.40
    else:
        sids = sorted(merged_cids)
        sub_adj, two_m = _build_idf_graph(sids, station_sets, idf)
        n_nodes = len(sids)
        mod_limit = min_modularity
    if two_m <= 0.0:
        return False
    raw = _louvain(sub_adj, n_nodes, 1.0)
    valid = [c for c in raw if len(c) >= 2]
    if len(valid) >= 2 and _modularity(sub_adj, raw, two_m) >= mod_limit:
        return False
    return True


def _merge_same_genre_clusters(
    cluster_ids: list[set[int]],
    station_sets: dict[int, set[int]],
    idf: dict[int, float],
    merge_threshold: float = 0.35,
    station_weights: dict[int, dict[int, float]] | None = None,
    adj: list[dict[int, float]] | None = None,
    sid_to_idx: dict[int, int] | None = None,
) -> list[set[int]]:
    clusters = [set(c) for c in cluster_ids if c]
    if len(clusters) <= 1:
        return clusters

    rejected_pairs: set[tuple[int, int]] = set()
    while len(clusters) > 1:
        n = len(clusters)
        station_vecs: list[dict[int, float]] = []
        for cids in clusters:
            svec: dict[int, float] = {}
            for sid in cids:
                st = station_sets.get(sid)
                if st is not None:
                    for tid in st:
                        w = idf.get(tid, 0.0)
                        if w > 0.0:
                            svec[tid] = svec.get(tid, 0.0) + w
            station_vecs.append(_l2_normalize(svec))

        candidates: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in rejected_pairs:
                    continue
                aff = _cosine_sim(station_vecs[i], station_vecs[j])
                if aff >= merge_threshold:
                    candidates.append((aff, i, j))
        candidates.sort(reverse=True)

        merged = False
        for _, i, j in candidates:
            if _merge_preserves_cohesion(
                clusters[i] | clusters[j],
                station_sets,
                idf,
                adj=adj,
                sid_to_idx=sid_to_idx,
            ):
                clusters[i] |= clusters[j]
                clusters.pop(j)
                rejected_pairs = {
                    (
                        a if a < j else a - 1,
                        b if b < j else b - 1,
                    )
                    for a, b in rejected_pairs
                    if a != i and b != i and a != j and b != j
                }
                merged = True
                break
            rejected_pairs.add((i, j))

        if not merged:
            break

    return clusters


def _build_surviving_tag_profiles(
    surviving: set[int],
    cluster_ids: list[set[int]],
    station_sets: dict[int, set[int]],
    tag_sets: dict[int, set[str]],
) -> tuple[dict[int, dict[str, float]], dict[int, set[str]]]:
    raw_tags: dict[int, Counter[str]] = {}
    tag_df: Counter[str] = Counter()
    for k in surviving:
        tcounts: Counter[str] = Counter()
        for sid in cluster_ids[k]:
            st = station_sets.get(sid)
            tids = st if st else (sid,)
            for tid in tids:
                for tag in tag_sets.get(tid, ()):
                    tcounts[tag] += 1
        raw_tags[k] = tcounts
        for tag in tcounts:
            tag_df[tag] += 1

    n_surv = max(1, len(surviving))
    profiles: dict[int, dict[str, float]] = {}
    core_tags: dict[int, set[str]] = {}
    for k, tcounts in raw_tags.items():
        if not tcounts:
            profiles[k] = {}
            core_tags[k] = set()
            continue
        weighted = {
            tag: cnt * (math.log((1.0 + n_surv) / (1.0 + tag_df[tag])) + 0.5)
            for tag, cnt in tcounts.items()
        }
        normed = _l2_normalize(weighted)
        profiles[k] = normed
        top = max(normed.values())
        core_tags[k] = {tag for tag, val in normed.items() if val >= 0.1 * top}
    return profiles, core_tags


def _assign_tier3(
    sc_id: int | None,
    norm_art: str,
    surviving: set[int],
    tag_sets: dict[int, set[str]],
    cluster_tag_profiles: dict[int, dict[str, float]],
    cluster_core_tags: dict[int, set[str]],
    inferred_artist_cluster: dict[str, int],
) -> list[int]:
    inferred_k = inferred_artist_cluster.get(norm_art)
    t_rec = tag_sets.get(sc_id, set()) if sc_id is not None else set()
    if t_rec:
        rec_vec = _l2_normalize({tag: 1.0 for tag in t_rec})
        tag_scores = sorted(
            ((_cosine_sim(rec_vec, cluster_tag_profiles[k]), k) for k in surviving),
            key=lambda item: (-item[0], item[1]),
        )
        if tag_scores:
            best_score, best_k = tag_scores[0]
            second_score = tag_scores[1][0] if len(tag_scores) > 1 else 0.0
            if best_score >= 0.50 and (
                second_score == 0.0 or best_score >= 2.0 * second_score
            ):
                return [best_k]
        if inferred_k is not None:
            core = cluster_core_tags.get(inferred_k, set())
            if core and t_rec.isdisjoint(core):
                return []
    if inferred_k is not None:
        return [inferred_k]
    return []


def _assign_remaining_unsorted(
    unsorted_recs: list[tuple[TrackRecord, set[int] | None]],
    surviving: set[int],
    final_paths: dict[int, list[Path]],
    record_sc_id: dict[Path, int],
    idf: dict[int, float],
    cluster_tf: list[Counter[int]],
    tag_sets: dict[int, set[str]],
    cluster_tag_profiles: dict[int, dict[str, float]],
    record_final: list[tuple[TrackRecord, list[int]]],
) -> None:
    cluster_st_vecs = {
        k: _l2_normalize(
            {tid: cnt * idf.get(tid, 1.0) for tid, cnt in cluster_tf[k].items()}
        )
        for k in surviving
    }
    artist_placed: dict[str, Counter[int]] = {}
    for rec, kept in record_final:
        kept_surv = [k for k in kept if k in surviving]
        if kept_surv:
            ac = artist_placed.setdefault(_norm_artist(rec.artist), Counter())
            for k in kept_surv:
                ac[k] += 1

    largest_k = max(surviving, key=lambda k: (len(_dedupe_paths(final_paths[k])), -k))
    for rec, tset in unsorted_recs:
        sc_id = record_sc_id.get(rec.path)
        t_st = _l2_normalize({tid: idf.get(tid, 1.0) for tid in tset}) if tset else {}
        t_rec = tag_sets.get(sc_id) if sc_id is not None else None
        t_tag = _l2_normalize({t: 1.0 for t in t_rec}) if t_rec else {}
        best_k: int | None = None
        best_sim = 0.0
        if t_st or t_tag:
            for k in surviving:
                sim = 0.7 * _cosine_sim(t_st, cluster_st_vecs[k]) + 0.3 * _cosine_sim(
                    t_tag, cluster_tag_profiles.get(k, {})
                )
                if sim > best_sim or (sim == best_sim and sim > 0.0 and (best_k is None or k < best_k)):
                    best_sim = sim
                    best_k = k
        if best_k is None:
            ac = artist_placed.get(_norm_artist(rec.artist))
            if ac:
                best_k = max(ac, key=lambda k: (ac[k], -k))
        if best_k is None:
            best_k = largest_k
        final_paths[best_k].append(rec.path)


def _fold_into_buckets(
    surviving: set[int],
    raw_names: dict[int, str],
    cluster_ids: list[set[int]],
    final_paths: dict[int, list[Path]],
    unsorted: list[Path],
    station_sets: dict[int, set[int]],
    idf: dict[int, float],
    buckets: list[str],
    bucket_threshold: float,
) -> PlaylistPlan:
    bucket_names = list(dict.fromkeys(sanitize_genre_name(b) for b in buckets if b.strip()))
    bucket_set = set(bucket_names)
    bucket_paths: dict[str, list[Path]] = {b: [] for b in bucket_names}
    bucket_sids: dict[str, set[int]] = {b: set() for b in bucket_names}
    other_ks: list[int] = []

    for k in surviving:
        bname = raw_names[k]
        if bname in bucket_set:
            bucket_paths[bname].extend(final_paths[k])
            bucket_sids[bname].update(cluster_ids[k])
        else:
            other_ks.append(k)

    def _svec(sids: set[int]) -> dict[int, float]:
        vec: dict[int, float] = {}
        for sid in sids:
            for tid in station_sets.get(sid, ()):
                w = idf.get(tid, 0.0)
                if w > 0.0:
                    vec[tid] = vec.get(tid, 0.0) + w
        return _l2_normalize(vec)

    bucket_vecs = {b: _svec(sids) for b, sids in bucket_sids.items() if sids}
    folded_unsorted = list(unsorted)
    for k in other_ks:
        cvec = _svec(cluster_ids[k])
        best_b: str | None = None
        best_sim = 0.0
        for b, bvec in bucket_vecs.items():
            sim = _cosine_sim(cvec, bvec)
            if sim > best_sim:
                best_sim = sim
                best_b = b
        if best_b is not None and best_sim >= bucket_threshold:
            bucket_paths[best_b].extend(final_paths[k])
        else:
            folded_unsorted.extend(final_paths[k])

    playlists = {
        b: _dedupe_paths(paths)
        for b, paths in bucket_paths.items()
        if paths
    }
    return PlaylistPlan(
        playlists=playlists,
        unsorted=_dedupe_paths(folded_unsorted),
    )


def _recover_unsorted_clusters(
    unsorted_recs: list[tuple[TrackRecord, set[int] | None]],
    record_sc_id: dict[Path, int],
    station_sets: dict[int, set[int]],
    idf: dict[int, float],
    crawl: CrawlResult,
    confidence: float,
    excluded_artists: set[str],
    main_cluster_ids: list[set[int]],
    main_names: dict[int, str],
    main_surviving: set[int],
    station_weights: dict[int, dict[int, float]] | None = None,
    secondary_tags_out: dict[int, list[str]] | None = None,
) -> tuple[list[tuple[str, set[int], list[Path]]], list[Path]]:
    with_stations: list[tuple[TrackRecord, int]] = []
    still_unsorted: list[Path] = []
    for rec, tset in unsorted_recs:
        sc_id = record_sc_id.get(rec.path)
        if tset is not None and sc_id is not None and sc_id in station_sets:
            with_stations.append((rec, sc_id))
        else:
            still_unsorted.append(rec.path)

    if len(with_stations) < 3:
        return [], [rec.path for rec, _ in unsorted_recs]

    sid_to_recs: dict[int, list[TrackRecord]] = {}
    for rec, sc_id in with_stations:
        sid_to_recs.setdefault(sc_id, []).append(rec)

    sub_sids = sorted(sid_to_recs.keys())
    if len(sub_sids) < 3:
        return [], [rec.path for rec, _ in unsorted_recs]

    sub_adj, _ = _build_idf_graph(sub_sids, station_sets, idf, station_weights=station_weights)
    raw_comms = _louvain(sub_adj, len(sub_sids), 1.0)
    node_weights = [float(len(sid_to_recs[sid])) for sid in sub_sids]
    initial_comms = [
        comm
        for comm in raw_comms
        if sum(len(sid_to_recs[sub_sids[i]]) for i in comm) >= 3
    ]
    if initial_comms:
        initial_comms = _split_low_cohesion_clusters(
            initial_comms,
            sub_adj,
            node_weights,
            min_cluster_size=3,
            split_above=0,
            min_modularity=0.25,
        )

    cand_cids: list[set[int]] = []
    for comm in initial_comms:
        cids = {sub_sids[i] for i in comm}
        n_tracks = sum(len(sid_to_recs[sid]) for sid in cids)
        if n_tracks >= 3:
            cand_cids.append(cids)

    if not cand_cids:
        return [], [rec.path for rec, _ in unsorted_recs]

    sid_vecs: dict[int, dict[int, float]] = {}
    for sid in sub_sids:
        sw = station_weights.get(sid) if station_weights is not None else None
        sid_vecs[sid] = _l2_normalize(
            {
                tid: (sw.get(tid, 1.0) if sw is not None else 1.0) * idf[tid]
                for tid in station_sets[sid]
                if tid in idf
            }
        )

    kept_cids: list[set[int]] = []
    kept_paths: list[list[Path]] = []
    kept_meta: list[list[tuple[int | None, float]]] = []
    kept_artists: list[set[str]] = []
    assigned_paths: set[Path] = set()

    for cids in cand_cids:
        if len(cids) < 2:
            continue
        sum_vec: dict[int, float] = {}
        for sid in cids:
            for tid, val in sid_vecs[sid].items():
                sum_vec[tid] = sum_vec.get(tid, 0.0) + val

        members: list[Path] = []
        meta_items: list[tuple[int | None, float]] = []
        arts: set[str] = set()
        valid_sids: set[int] = set()
        sims: list[float] = []
        for sid in cids:
            svec = sid_vecs[sid]
            loo = _l2_normalize(
                {
                    tid: sum_vec[tid] - svec.get(tid, 0.0)
                    for tid in sum_vec
                    if sum_vec[tid] - svec.get(tid, 0.0) > 1e-12
                }
            )
            sim = _cosine_sim(svec, loo)
            if sim >= 0.05:
                for rec in sid_to_recs[sid]:
                    members.append(rec.path)
                    meta_items.append((sid, sim))
                    norm_art = _norm_artist(rec.artist)
                    if norm_art:
                        arts.add(norm_art)
                    sims.append(sim)
                valid_sids.add(sid)
        if len(members) >= 3 and (sum(sims) / len(sims)) >= 0.05:
            kept_cids.append(valid_sids)
            kept_paths.append(members)
            kept_meta.append(meta_items)
            kept_artists.append(arts)
            assigned_paths.update(members)

    for rec, _ in with_stations:
        if rec.path not in assigned_paths:
            still_unsorted.append(rec.path)

    if not kept_cids:
        return [], _dedupe_paths(still_unsorted)

    combined_cids = list(kept_cids)
    combined_meta = list(kept_meta)
    combined_artists: dict[int, set[str]] = {i: kept_artists[i] for i in range(len(kept_cids))}
    main_idx_map: dict[int, int] = {}
    for mk in sorted(main_surviving):
        idx = len(combined_cids)
        main_idx_map[idx] = mk
        combined_cids.append(main_cluster_ids[mk])
        combined_meta.append([(sid, 1.0) for sid in main_cluster_ids[mk]])
        combined_artists[idx] = {
            _norm_artist(crawl.local_by_id[sid].artist)
            for sid in main_cluster_ids[mk]
            if sid in crawl.local_by_id and _norm_artist(crawl.local_by_id[sid].artist)
        }

    rec_secondary: dict[int, list[str]] = {}
    names = _name_clusters(
        set(range(len(combined_cids))),
        combined_cids,
        combined_meta,
        station_sets,
        crawl,
        confidence,
        excluded_artists=excluded_artists,
        idf=idf,
        cluster_artists=combined_artists,
        station_weights=station_weights,
        secondary_tags_out=rec_secondary,
    )
    for idx, mk in main_idx_map.items():
        names[idx] = main_names[mk]

    recovered: list[tuple[str, set[int], list[Path]]] = []
    for i in range(len(kept_cids)):
        if secondary_tags_out is not None and i in rec_secondary:
            secondary_tags_out[i] = rec_secondary[i]
        recovered.append((names[i], kept_cids[i], kept_paths[i]))
    return recovered, _dedupe_paths(still_unsorted)


def _plan_cache_key(
    records: list[TrackRecord],
    station_sets: dict[int, set[int]],
    min_clusters: int,
    max_clusters: int,
    confidence: float,
    split_above: int,
    graph_per_artist: int,
    no_unsorted: bool,
) -> str:
    h = hashlib.sha256()
    h.update(
        json.dumps(
            [
                "v2",
                min_clusters,
                max_clusters,
                confidence,
                split_above,
                graph_per_artist,
                no_unsorted,
            ]
        ).encode()
    )
    for rec in sorted(records, key=lambda r: str(r.path)):
        h.update(str(rec.path).encode("utf-8", "surrogateescape"))
        h.update(b"\0")
        h.update((rec.sc_url or "").encode("utf-8", "surrogateescape"))
        h.update(b"\n")
    for sid in sorted(station_sets):
        h.update(f"{sid}:".encode())
        h.update(",".join(str(t) for t in sorted(station_sets[sid])).encode())
        h.update(b"\n")
    return h.hexdigest()


def _load_cached_base(
    cache_db: Path,
    key: str,
) -> tuple[set[int], dict[int, str], list[set[int]], dict[int, list[Path]], list[Path], dict[int, list[str]]] | None:
    if not cache_db.is_file():
        return None
    conn = sqlite3.connect(cache_db)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS plan_cache ("
            "cache_key TEXT PRIMARY KEY, "
            "payload_json TEXT NOT NULL)"
        )
        row = conn.execute(
            "SELECT payload_json FROM plan_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    data = json.loads(row[0])
    surviving = set(data["surviving"])
    raw_names = {int(k): v for k, v in data["raw_names"].items()}
    cluster_ids = [set(c) for c in data["cluster_ids"]]
    final_paths = {int(k): [Path(p) for p in paths] for k, paths in data["final_paths"].items()}
    unsorted = [Path(p) for p in data["unsorted"]]
    secondary_tags = {int(k): list(tags) for k, tags in data.get("secondary_tags", {}).items()}
    return surviving, raw_names, cluster_ids, final_paths, unsorted, secondary_tags


def _save_cached_base(
    cache_db: Path,
    key: str,
    surviving: set[int],
    raw_names: dict[int, str],
    cluster_ids: list[set[int]],
    final_paths: dict[int, list[Path]],
    unsorted: list[Path],
    secondary_tags: dict[int, list[str]] | None = None,
) -> None:
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "surviving": sorted(surviving),
            "raw_names": {str(k): v for k, v in raw_names.items() if k in surviving},
            "cluster_ids": [sorted(c) for c in cluster_ids],
            "final_paths": {
                str(k): [str(p) for p in final_paths[k]]
                for k in surviving
            },
            "unsorted": [str(p) for p in unsorted],
            "secondary_tags": {
                str(k): tags
                for k, tags in (secondary_tags or {}).items()
                if k in surviving and tags
            },
        }
    )
    conn = sqlite3.connect(cache_db)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS plan_cache ("
            "cache_key TEXT PRIMARY KEY, "
            "payload_json TEXT NOT NULL)"
        )
        conn.execute("DELETE FROM plan_cache WHERE cache_key != ?", (key,))
        conn.execute(
            "INSERT OR REPLACE INTO plan_cache (cache_key, payload_json) VALUES (?, ?)",
            (key, payload),
        )
        conn.commit()
    finally:
        conn.close()


def _finalize_playlist_plan(
    surviving: set[int],
    raw_names: dict[int, str],
    cluster_ids: list[set[int]],
    final_paths: dict[int, list[Path]],
    unsorted: list[Path],
    secondary_tags: dict[int, list[str]] | None = None,
) -> PlaylistPlan:
    ordered_clusters = sorted(
        surviving,
        key=lambda k: (-len(_dedupe_paths(final_paths[k])), raw_names[k], min(cluster_ids[k])),
    )
    used_names: set[str] = {"unsorted"}
    playlists: dict[str, list[Path]] = {}
    for k in ordered_clusters:
        base = raw_names[k]
        name = base
        if name in used_names and secondary_tags is not None:
            for sec in secondary_tags.get(k, ()):
                cand = sec if base in sec else f"{base}-{sec}"
                if cand not in used_names:
                    name = cand
                    break
        suffix = 2
        while name in used_names:
            name = f"{base}-{suffix}"
            suffix += 1
        used_names.add(name)
        playlists[name] = _dedupe_paths(final_paths[k])
    return PlaylistPlan(
        playlists=playlists,
        unsorted=_dedupe_paths(unsorted),
    )


def build_playlists(
    records: list[TrackRecord],
    crawl: CrawlResult,
    min_clusters: int = 5,
    max_clusters: int = 0,
    confidence: float = 0.25,
    artist_purity: float = 0.75,
    split_above: int = 0,
    graph_per_artist: int = 0,
    no_unsorted: bool = False,
    buckets: list[str] | None = None,
    bucket_threshold: float = 0.20,
    cache_db: Path | None = None,
) -> PlaylistPlan:
    if not records:
        return PlaylistPlan(playlists={}, unsorted=[])

    min_clusters = max(1, min_clusters)
    if max_clusters > 0:
        max_clusters = max(min_clusters, max_clusters)
    min_cluster_size = max(2, len(records) // 200)

    station_weights = _build_station_weights(crawl.stations)
    station_sets = {sid: set(w.keys()) for sid, w in station_weights.items()}
    if not station_sets:
        return PlaylistPlan(
            playlists={},
            unsorted=_dedupe_paths([rec.path for rec in records]),
        )

    n_stations = len(station_sets)
    df: Counter[int] = Counter()
    for tset in station_sets.values():
        for tid in tset:
            df[tid] += 1
    idf = {
        tid: math.log((n_stations + 1.0) / count)
        for tid, count in df.items()
    }

    cache_key: str | None = None
    if cache_db is not None:
        cache_key = _plan_cache_key(
            records,
            station_sets,
            min_clusters,
            max_clusters,
            confidence,
            split_above,
            graph_per_artist,
            no_unsorted,
        )
        cached = _load_cached_base(cache_db, cache_key)
        if cached is not None:
            surviving, raw_names, cluster_ids, final_paths, unsorted, secondary_tags = cached
            if buckets:
                return _fold_into_buckets(
                    surviving,
                    raw_names,
                    cluster_ids,
                    final_paths,
                    unsorted,
                    station_sets,
                    idf,
                    buckets,
                    bucket_threshold,
                )
            return _finalize_playlist_plan(
                surviving,
                raw_names,
                cluster_ids,
                final_paths,
                unsorted,
                secondary_tags=secondary_tags,
            )

    record_sc_id, artist_sampled_ids, consistent_norm = _build_record_mappings(
        records, crawl, station_sets
    )

    all_sampled_ids = sorted(station_sets.keys())
    if graph_per_artist > 0:
        kept_by_artist: dict[str, list[int]] = {}
        kept_ids: set[int] = set()
        for norm_art, art_sids in artist_sampled_ids.items():
            ordered_sids = sorted(art_sids)
            if len(ordered_sids) <= graph_per_artist:
                chosen = ordered_sids
            else:
                step = len(ordered_sids) / graph_per_artist
                chosen = [ordered_sids[int(i * step)] for i in range(graph_per_artist)]
            kept_by_artist[norm_art] = chosen
            kept_ids.update(chosen)
        assigned_to_artist = {sid for sids in artist_sampled_ids.values() for sid in sids}
        for sid in all_sampled_ids:
            if sid not in assigned_to_artist:
                kept_ids.add(sid)
        graph_ids = sorted(kept_ids)
    else:
        kept_by_artist = {k: list(v) for k, v in artist_sampled_ids.items()}
        graph_ids = all_sampled_ids

    sid_to_idx = {sid: idx for idx, sid in enumerate(graph_ids)}
    node_weights = [0.0] * len(graph_ids)
    expanded_weights = [0.0] * len(graph_ids)

    record_profiles: list[tuple[TrackRecord, set[int] | None, int | None]] = []
    for rec in records:
        norm_art = _norm_artist(rec.artist)
        kept_art = kept_by_artist.get(norm_art, ())
        if not rec.sc_url:
            record_profiles.append((rec, None, None))
            continue
        sc_id = record_sc_id.get(rec.path)
        if sc_id is not None and sc_id in station_sets:
            if sc_id in sid_to_idx:
                node_weights[sid_to_idx[sc_id]] += 1.0
                expanded_weights[sid_to_idx[sc_id]] += 1.0
            elif kept_art:
                share = 1.0 / len(kept_art)
                for ksid in kept_art:
                    node_weights[sid_to_idx[ksid]] += share
                    expanded_weights[sid_to_idx[ksid]] += share
            record_profiles.append((rec, station_sets[sc_id], sc_id))
            continue
        if kept_art:
            share = 1.0 / len(kept_art)
            for ksid in kept_art:
                expanded_weights[sid_to_idx[ksid]] += share
        record_profiles.append((rec, None, None))

    excluded_artists = _build_excluded_artists(crawl, records)
    tag_sets = {
        sc_id: _extract_specific_tags(meta, excluded_artists)
        for sc_id, meta in crawl.track_meta.items()
    }
    primary_genre_sets: dict[int, set[str]] = {}
    for sc_id, meta in crawl.track_meta.items():
        tok = _normalize_token(meta.genre)
        if tok and not tok.isdigit() and tok not in _UMBRELLA_TAGS and tok not in _GENERIC_GENRES and tok not in excluded_artists:
            primary_genre_sets[sc_id] = {tok}
    adj, two_m = _build_idf_graph(graph_ids, station_sets, idf, station_weights=station_weights)
    split_min_size = max(2, len(graph_ids) // 200)
    selected = _select_clusters(
        adj,
        two_m,
        node_weights,
        min_clusters=min_clusters,
        max_clusters=max_clusters,
        min_cluster_size=2,
    )
    if max_clusters == 0 or split_above > 0:
        selected = _split_low_cohesion_clusters(
            selected,
            adj,
            node_weights,
            min_cluster_size=split_min_size,
            split_above=split_above,
            expanded_weights=expanded_weights,
        )

    if not selected:
        return PlaylistPlan(
            playlists={},
            unsorted=_dedupe_paths([rec.path for rec in records]),
        )

    cluster_ids = [{graph_ids[idx] for idx in cluster} for cluster in selected]
    cluster_ids = _merge_same_genre_clusters(
        cluster_ids,
        station_sets,
        idf,
        station_weights=station_weights,
        adj=adj,
        sid_to_idx=sid_to_idx,
    )
    clustered_sids = {sid for cids in cluster_ids for sid in cids}
    cluster_tf: list[Counter[int]] = []
    total_tf: Counter[int] = Counter()
    for cids in cluster_ids:
        ctf: Counter[int] = Counter()
        for sid in cids:
            for tid in station_sets[sid]:
                ctf[tid] += 1
                total_tf[tid] += 1
        cluster_tf.append(ctf)

    assigned_paths: list[list[Path]] = [[] for _ in cluster_ids]
    assigned_meta_items: list[list[tuple[int | None, float]]] = [
        [] for _ in cluster_ids
    ]
    record_clusters: list[tuple[TrackRecord, list[tuple[int, float]]]] = []
    record_scores: list[list[float]] = []

    for rec, tset, exclude_sid in record_profiles:
        if tset is None:
            record_clusters.append((rec, []))
            record_scores.append([])
            continue
        scores = _score_track_clusters(
            tset,
            exclude_sid,
            station_sets,
            idf,
            cluster_ids,
            cluster_tf,
            total_tf,
            clustered_sids,
            station_weights=station_weights,
        )
        qualifying: list[tuple[int, float]] = []
        if scores:
            best_k = max(range(len(scores)), key=lambda k: (scores[k], -k))
            if scores[best_k] > 0.0 and scores[best_k] >= confidence:
                qualifying = [(best_k, scores[best_k])]
        record_clusters.append((rec, qualifying))
        record_scores.append(scores)
        for k, score in qualifying:
            assigned_paths[k].append(rec.path)
            assigned_meta_items[k].append((exclude_sid, score))

    all_clusters = set(range(len(cluster_ids)))
    initial_cluster_artists: dict[int, set[str]] = {
        k: {
            _norm_artist(crawl.local_by_id[sid].artist)
            for sid in cluster_ids[k]
            if sid in crawl.local_by_id and _norm_artist(crawl.local_by_id[sid].artist)
        }
        for k in all_clusters
    }
    secondary_tags: dict[int, list[str]] = {}
    raw_names = _name_clusters(
        all_clusters,
        cluster_ids,
        assigned_meta_items,
        station_sets,
        crawl,
        confidence,
        excluded_artists=excluded_artists,
        idf=idf,
        cluster_artists=initial_cluster_artists,
        station_weights=station_weights,
        secondary_tags_out=secondary_tags,
    )

    cluster_tag_profiles, _ = _build_surviving_tag_profiles(
        all_clusters, cluster_ids, station_sets, tag_sets
    )

    candidate_paths: dict[int, list[Path]] = {k: [] for k in all_clusters}
    record_final: list[tuple[TrackRecord, list[int]]] = []
    for (rec, tset, _), (_, qualifying), scores in zip(
        record_profiles, record_clusters, record_scores
    ):
        kept = [k for k, _ in qualifying if k in all_clusters]
        if not kept and tset is None and rec.sc_url:
            sc_id = record_sc_id.get(rec.path)
            tot_hits = total_tf.get(sc_id, 0) if sc_id is not None else 0
            if sc_id is not None and tot_hits >= 2:
                best_k = max(
                    all_clusters,
                    key=lambda k: (cluster_tf[k].get(sc_id, 0) / tot_hits, -k),
                )
                if cluster_tf[best_k].get(sc_id, 0) / tot_hits >= confidence:
                    kept = [best_k]
        record_final.append((rec, kept))
        for k in kept:
            candidate_paths[k].append(rec.path)

    cluster_artists: dict[int, set[str]] = {k: set() for k in all_clusters}
    for (rec, _, _), (_, kept) in zip(record_profiles, record_final):
        norm_art = _norm_artist(rec.artist)
        for k in kept:
            cluster_artists[k].add(norm_art)

    prune_one_artist = sum(1 for c in all_clusters if len(cluster_artists[c]) >= 2) >= 2
    surviving = {
        k
        for k, paths in candidate_paths.items()
        if len(_dedupe_paths(paths)) >= 2
        and (not prune_one_artist or len(cluster_artists[k]) >= 2 or len(_dedupe_paths(paths)) > 20)
    }

    unsorted: list[Path] = []
    unsorted_recs: list[tuple[TrackRecord, set[int] | None]] = []
    final_paths: dict[int, list[Path]] = {k: [] for k in surviving}
    for (rec, tset, _), (_, kept), scores in zip(
        record_profiles, record_final, record_scores
    ):
        kept_surviving = [k for k in kept if k in surviving]
        if not kept_surviving and kept and tset and surviving and scores:
            best_k = max(
                (k for k in surviving if scores[k] >= confidence),
                key=lambda k: (scores[k], -k),
                default=None,
            )
            if best_k is not None:
                kept_surviving = [best_k]
        if not kept_surviving:
            unsorted.append(rec.path)
            unsorted_recs.append((rec, tset))
        else:
            for k in kept_surviving:
                final_paths[k].append(rec.path)

    if no_unsorted and surviving and unsorted_recs:
        _assign_remaining_unsorted(
            unsorted_recs,
            surviving,
            final_paths,
            record_sc_id,
            idf,
            cluster_tf,
            tag_sets,
            cluster_tag_profiles,
            record_final,
        )
        unsorted = []

    if not no_unsorted and unsorted_recs:
        rec_secondary: dict[int, list[str]] = {}
        recovered, unsorted = _recover_unsorted_clusters(
            unsorted_recs,
            record_sc_id,
            station_sets,
            idf,
            crawl,
            confidence,
            excluded_artists,
            cluster_ids,
            raw_names,
            surviving,
            station_weights=station_weights,
            secondary_tags_out=rec_secondary,
        )
        for idx, (name, cids, paths) in enumerate(recovered):
            new_k = len(cluster_ids)
            cluster_ids.append(cids)
            raw_names[new_k] = name
            final_paths[new_k] = paths
            surviving.add(new_k)
            if idx in rec_secondary:
                secondary_tags[new_k] = rec_secondary[idx]

    if cache_db is not None and cache_key is not None:
        _save_cached_base(
            cache_db,
            cache_key,
            surviving,
            raw_names,
            cluster_ids,
            final_paths,
            unsorted,
            secondary_tags=secondary_tags,
        )

    if buckets:
        return _fold_into_buckets(
            surviving,
            raw_names,
            cluster_ids,
            final_paths,
            unsorted,
            station_sets,
            idf,
            buckets,
            bucket_threshold,
        )

    return _finalize_playlist_plan(
        surviving,
        raw_names,
        cluster_ids,
        final_paths,
        unsorted,
        secondary_tags=secondary_tags,
    )
