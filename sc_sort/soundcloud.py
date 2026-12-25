import json
import re
import sqlite3
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from sc_sort.indexer import normalize_sc_url

_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_SCRIPT_SRC_RE = re.compile(r'<script[^>]+src="([^"]+)"', re.IGNORECASE)
_CLIENT_ID_RE = re.compile(r'client_id\s*:\s*"([0-9A-Za-z]{20,64})"')
_YTDLP_CLIENT_ID_RE = re.compile(r"client_id[=:]\s*([0-9A-Za-z]{20,64})")
_TAG_RE = re.compile(r'"([^"]*)"|([^\s"]+)')
_YTDLP_CLIENT_ID_CACHE = Path.home() / ".cache" / "yt-dlp" / "soundcloud" / "client_id.json"
_API_V2_BASE = "https://api-v2.soundcloud.com"
_BATCH_SIZE = 50
_MAX_RETRIES = 4
_BASE_BACKOFF = 1.0


@dataclass(slots=True)
class SCTrack:
    sc_id: int
    url: str
    artist: str
    title: str
    genre: str
    tags: list[str]


def _parse_tags(tag_list: Any) -> list[str]:
    if isinstance(tag_list, list):
        return [str(t).strip() for t in tag_list if str(t).strip()]
    if not isinstance(tag_list, str) or not tag_list.strip():
        return []
    tags: list[str] = []
    for match in _TAG_RE.finditer(tag_list):
        token = match.group(1) if match.group(1) is not None else match.group(2)
        if token:
            tags.append(token)
    return tags


def _parse_sc_track(data: dict[str, Any], fallback_url: str = "") -> SCTrack:
    raw_url = str(data.get("permalink_url") or "")
    url = normalize_sc_url(raw_url) or raw_url or fallback_url
    user = data.get("user")
    if isinstance(user, dict):
        artist = str(user.get("username") or "")
    else:
        artist = str(data.get("uploader") or "")
    return SCTrack(
        sc_id=int(data["id"]),
        url=url,
        artist=artist,
        title=str(data.get("title") or ""),
        genre=str(data.get("genre") or ""),
        tags=_parse_tags(data.get("tag_list")),
    )


def _is_full_track_payload(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and item.get("id") is not None
        and "title" in item
        and isinstance(item.get("user"), dict)
    )


def _is_not_found(exc: BaseException) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    return isinstance(exc, urllib.error.HTTPError) and exc.code == 404


def _dedupe_ints(values: list[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


class SoundCloudClient:
    def __init__(
        self,
        cache_db: Path,
        offline: bool = False,
        min_delay: float = 0.25,
    ) -> None:
        self.cache_db = Path(cache_db)
        self.offline = offline
        self.min_delay = max(0.0, float(min_delay))
        self._client_id: str | None = None
        self._last_request_at = 0.0
        self._init_db()
        self._client_id = self._load_cached_client_id()

    def _connect(self) -> sqlite3.Connection:
        self.cache_db.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.cache_db)

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS resolved_tracks ("
                "url TEXT PRIMARY KEY, "
                "sc_id INTEGER, "
                "json_payload TEXT, "
                "missing INTEGER NOT NULL DEFAULT 0)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS stations ("
                "sc_id INTEGER PRIMARY KEY, "
                "track_ids_json TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS track_meta ("
                "sc_id INTEGER PRIMARY KEY, "
                "json_payload TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS client_meta ("
                "key TEXT PRIMARY KEY, "
                "value TEXT NOT NULL)"
            )
            conn.commit()
        finally:
            conn.close()

    def _load_cached_client_id(self) -> str | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT value FROM client_meta WHERE key = 'client_id'"
            ).fetchone()
            return str(row[0]) if row and row[0] else None
        finally:
            conn.close()

    def _save_cached_client_id(self, client_id: str) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO client_meta (key, value) VALUES ('client_id', ?)",
                (client_id,),
            )
            conn.commit()
        finally:
            conn.close()

    def _throttle(self) -> None:
        if self.min_delay <= 0.0:
            return
        now = time.monotonic()
        if self._last_request_at > 0.0:
            elapsed = now - self._last_request_at
            if elapsed < self.min_delay:
                time.sleep(self.min_delay - elapsed)
        self._last_request_at = time.monotonic()

    def _http_get_text(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def _http_get_json(self, url: str) -> Any:
        return json.loads(self._http_get_text(url))

    def _discover_client_id_from_web(self) -> str | None:
        try:
            html = self._http_get_text("https://soundcloud.com/")
        except (OSError, urllib.error.URLError, ValueError):
            return None
        scripts = _SCRIPT_SRC_RE.findall(html)
        for src in reversed(scripts):
            script_url = urllib.parse.urljoin("https://soundcloud.com/", src)
            if not script_url.endswith(".js") and ".js?" not in script_url:
                continue
            try:
                body = self._http_get_text(script_url)
            except (OSError, urllib.error.URLError, ValueError):
                continue
            match = _CLIENT_ID_RE.search(body)
            if match:
                return match.group(1)
        return None

    def _read_ytdlp_cache_client_id(self) -> str | None:
        try:
            if not _YTDLP_CLIENT_ID_CACHE.exists():
                return None
            data = json.loads(_YTDLP_CLIENT_ID_CACHE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        cid = data.get("data") if isinstance(data, dict) else None
        if isinstance(cid, str) and cid and cid != self._client_id:
            return cid
        return None

    def _discover_client_id_from_ytdlp(self) -> str | None:
        cached = self._read_ytdlp_cache_client_id()
        if cached:
            return cached
        try:
            proc = subprocess.run(
                [
                    "yt-dlp",
                    "-v",
                    "--simulate",
                    "--no-warnings",
                    "--playlist-items",
                    "0",
                    "https://soundcloud.com/discover",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return None
        combined = f"{proc.stdout}\n{proc.stderr}"
        match = _YTDLP_CLIENT_ID_RE.search(combined)
        if match and match.group(1) != self._client_id:
            return match.group(1)
        return self._read_ytdlp_cache_client_id()

    def _discover_client_id(self) -> str:
        cid = self._discover_client_id_from_web()
        if cid:
            return cid
        cid = self._discover_client_id_from_ytdlp()
        if cid:
            return cid
        raise RuntimeError("Unable to discover SoundCloud client_id")

    def _ensure_client_id(self) -> str:
        if not self._client_id:
            self._client_id = self._discover_client_id()
            self._save_cached_client_id(self._client_id)
        return self._client_id

    def _refresh_client_id(self) -> str:
        cid = self._discover_client_id()
        self._client_id = cid
        self._save_cached_client_id(cid)
        return cid

    def _request_json(self, build_url: Callable[[str], str]) -> Any:
        cid = self._ensure_client_id()
        refreshed = False
        backoff_attempt = 0

        while True:
            self._throttle()
            url = build_url(cid)
            try:
                return self._http_get_json(url)
            except FileNotFoundError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    exc.close()
                    raise FileNotFoundError(str(exc)) from exc
                if exc.code in (401, 403) and not refreshed:
                    exc.close()
                    refreshed = True
                    cid = self._refresh_client_id()
                    continue
                if exc.code in (403, 429) or 500 <= exc.code < 600:
                    if backoff_attempt < _MAX_RETRIES:
                        exc.close()
                        delay = _BASE_BACKOFF * (2**backoff_attempt)
                        backoff_attempt += 1
                        time.sleep(delay)
                        continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if backoff_attempt < _MAX_RETRIES:
                    delay = _BASE_BACKOFF * (2**backoff_attempt)
                    backoff_attempt += 1
                    time.sleep(delay)
                    continue
                raise

    def resolve_track(self, url: str) -> SCTrack | None:
        if not isinstance(url, str):
            return None
        norm = normalize_sc_url(url) or url.strip()
        if not norm:
            return None

        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT json_payload, missing FROM resolved_tracks WHERE url = ?",
                (norm,),
            ).fetchone()
        finally:
            conn.close()

        if row is not None:
            json_payload, missing = row
            if missing or not json_payload:
                return None
            try:
                return _parse_sc_track(json.loads(json_payload), fallback_url=norm)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass

        if self.offline:
            return None

        encoded_url = urllib.parse.quote(norm, safe="")
        try:
            payload = self._request_json(
                lambda cid: f"{_API_V2_BASE}/resolve?url={encoded_url}&client_id={urllib.parse.quote(cid, safe='')}"
            )
        except Exception as exc:
            if _is_not_found(exc):
                conn = self._connect()
                try:
                    conn.execute(
                        "INSERT OR REPLACE INTO resolved_tracks (url, sc_id, json_payload, missing) "
                        "VALUES (?, NULL, NULL, 1)",
                        (norm,),
                    )
                    conn.commit()
                finally:
                    conn.close()
                return None
            raise

        if not isinstance(payload, dict) or payload.get("id") is None:
            return None

        sc_id = int(payload["id"])
        serialized = json.dumps(payload)
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO resolved_tracks (url, sc_id, json_payload, missing) "
                "VALUES (?, ?, ?, 0)",
                (norm, sc_id, serialized),
            )
            conn.execute(
                "INSERT OR REPLACE INTO track_meta (sc_id, json_payload) VALUES (?, ?)",
                (sc_id, serialized),
            )
            conn.commit()
        finally:
            conn.close()
        return _parse_sc_track(payload, fallback_url=norm)

    def _get_cached_station_ids(self, sc_id: int) -> list[int] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT track_ids_json FROM stations WHERE sc_id = ?",
                (sc_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        try:
            return [int(x) for x in json.loads(row[0])]
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def _save_station_and_full_tracks(
        self, sc_id: int, track_ids: list[int], full_tracks: list[dict[str, Any]]
    ) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO stations (sc_id, track_ids_json) VALUES (?, ?)",
                (sc_id, json.dumps(track_ids)),
            )
            if full_tracks:
                conn.executemany(
                    "INSERT OR REPLACE INTO track_meta (sc_id, json_payload) VALUES (?, ?)",
                    [(int(t["id"]), json.dumps(t)) for t in full_tracks],
                )
            conn.commit()
        finally:
            conn.close()

    def _station_ytdlp_url(self, sc_id: int) -> str:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT json_payload FROM track_meta WHERE sc_id = ?",
                (sc_id,),
            ).fetchone()
        finally:
            conn.close()
        if row and row[0]:
            try:
                permalink = str(json.loads(row[0]).get("permalink_url") or "")
            except json.JSONDecodeError:
                permalink = ""
            norm = normalize_sc_url(permalink)
            if norm:
                parts = urllib.parse.urlsplit(norm).path.strip("/").split("/")
                if len(parts) == 2:
                    return f"https://soundcloud.com/stations/track/{parts[0]}/{parts[1]}"
        return f"https://soundcloud.com/discover/sets/track-stations:{sc_id}"

    def _fetch_station_ids_ytdlp(self, sc_id: int) -> list[int]:
        station_url = self._station_ytdlp_url(sc_id)
        try:
            proc = subprocess.run(
                [
                    "yt-dlp",
                    "--flat-playlist",
                    "--dump-single-json",
                    "--no-warnings",
                    station_url,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return []
        if proc.returncode != 0 or not proc.stdout:
            return []
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return []
        entries = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            return []
        ids: list[int] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("id")
            if raw_id is not None and str(raw_id).isdigit():
                ids.append(int(raw_id))
        return _dedupe_ints(ids)

    def _fetch_station_from_network(self, sc_id: int) -> list[int]:
        station_url = urllib.parse.quote(
            f"https://soundcloud.com/discover/sets/track-stations:{sc_id}",
            safe=":/",
        )
        try:
            payload = self._request_json(
                lambda cid: (
                    f"{_API_V2_BASE}/resolve"
                    f"?url={station_url}"
                    f"&client_id={urllib.parse.quote(cid, safe='')}"
                )
            )
        except Exception as exc:
            if _is_not_found(exc) or (
                isinstance(exc, urllib.error.HTTPError)
                and exc.code in (400, 404, 410)
            ):
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                ids = self._fetch_station_ids_ytdlp(sc_id)
                if ids:
                    self._save_station_and_full_tracks(sc_id, ids, [])
                return ids
            raise

        raw_tracks = payload.get("tracks") if isinstance(payload, dict) else None
        if not isinstance(raw_tracks, list):
            ids = self._fetch_station_ids_ytdlp(sc_id)
            if ids:
                self._save_station_and_full_tracks(sc_id, ids, [])
            return ids

        track_ids = _dedupe_ints(
            [
                int(item["id"])
                for item in raw_tracks
                if isinstance(item, dict) and item.get("id") is not None
            ]
        )
        full_tracks = [item for item in raw_tracks if _is_full_track_payload(item)]
        self._save_station_and_full_tracks(sc_id, track_ids, full_tracks)
        return track_ids

    def _load_track_meta_map(self, track_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not track_ids:
            return {}
        conn = self._connect()
        try:
            placeholders = ",".join("?" for _ in track_ids)
            rows = conn.execute(
                f"SELECT sc_id, json_payload FROM track_meta WHERE sc_id IN ({placeholders})",
                track_ids,
            ).fetchall()
        finally:
            conn.close()
        meta: dict[int, dict[str, Any]] = {}
        for tid, payload in rows:
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                meta[int(tid)] = parsed
        return meta

    def _batch_fetch_missing_tracks(self, missing_ids: list[int]) -> None:
        if not missing_ids or self.offline:
            return
        fetched: list[tuple[int, str]] = []
        for idx in range(0, len(missing_ids), _BATCH_SIZE):
            chunk = missing_ids[idx : idx + _BATCH_SIZE]
            ids_param = ",".join(str(tid) for tid in chunk)
            try:
                payload = self._request_json(
                    lambda cid, ids=ids_param: (
                        f"{_API_V2_BASE}/tracks?ids={ids}"
                        f"&client_id={urllib.parse.quote(cid, safe='')}"
                    )
                )
            except Exception as exc:
                if _is_not_found(exc):
                    if isinstance(exc, urllib.error.HTTPError):
                        exc.close()
                    continue
                raise
            items = (
                payload.get("collection")
                if isinstance(payload, dict)
                else payload
            )
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and item.get("id") is not None:
                    fetched.append((int(item["id"]), json.dumps(item)))

        if fetched:
            conn = self._connect()
            try:
                conn.executemany(
                    "INSERT OR REPLACE INTO track_meta (sc_id, json_payload) VALUES (?, ?)",
                    fetched,
                )
                conn.commit()
            finally:
                conn.close()

    def fetch_station(self, sc_id: int) -> list[SCTrack]:
        track_ids = self._get_cached_station_ids(sc_id)
        if track_ids is None:
            if self.offline:
                return []
            track_ids = self._fetch_station_from_network(sc_id)
        if not track_ids:
            return []

        meta_map = self._load_track_meta_map(track_ids)
        missing_ids = [tid for tid in track_ids if tid not in meta_map]
        if missing_ids and not self.offline:
            self._batch_fetch_missing_tracks(missing_ids)
            meta_map = self._load_track_meta_map(track_ids)

        return [
            _parse_sc_track(meta_map[tid])
            for tid in track_ids
            if tid in meta_map
        ]

    def load_cached_for_urls(
        self, urls: set[str]
    ) -> tuple[dict[str, SCTrack], dict[int, list[int]], dict[int, SCTrack]]:
        if not urls:
            return {}, {}, {}
        conn = self._connect()
        try:
            resolved_by_url: dict[str, SCTrack] = {}
            seed_ids: set[int] = set()
            for url, sc_id, payload, missing in conn.execute(
                "SELECT url, sc_id, json_payload, missing FROM resolved_tracks"
            ):
                if missing or sc_id is None or url not in urls or not payload:
                    continue
                try:
                    track = _parse_sc_track(json.loads(payload))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                resolved_by_url[url] = track
                seed_ids.add(int(sc_id))

            stations_by_id: dict[int, list[int]] = {}
            needed_ids = set(seed_ids)
            if seed_ids:
                for sc_id, tids_json in conn.execute(
                    "SELECT sc_id, track_ids_json FROM stations"
                ):
                    if sc_id in seed_ids:
                        try:
                            tids = [int(x) for x in json.loads(tids_json)]
                        except (json.JSONDecodeError, TypeError, ValueError):
                            continue
                        stations_by_id[int(sc_id)] = tids
                        needed_ids.update(tids)

            meta_by_id: dict[int, SCTrack] = {}
            if needed_ids:
                for sc_id, payload in conn.execute(
                    "SELECT sc_id, json_payload FROM track_meta"
                ):
                    if sc_id in needed_ids:
                        try:
                            meta_by_id[int(sc_id)] = _parse_sc_track(json.loads(payload))
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                            continue
            return resolved_by_url, stations_by_id, meta_by_id
        finally:
            conn.close()
