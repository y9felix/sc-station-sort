import json
import os
import re
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

_SC_URL_RE = re.compile(r"https?://[^\s<>\"'\x00]+", re.IGNORECASE)


@dataclass(slots=True)
class TrackRecord:
    path: Path
    artist: str
    title: str
    sc_url: str | None


def normalize_sc_url(url: str) -> str | None:
    if not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw:
        return None
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host in ("www.soundcloud.com", "m.soundcloud.com"):
        host = "soundcloud.com"
    if host != "soundcloud.com":
        return None
    parts = [part for part in parsed.path.strip("/").lower().split("/") if part]
    if len(parts) != 2:
        return None
    return f"{scheme}://soundcloud.com/{parts[0]}/{parts[1]}"


def _find_sc_url_in_text(text: str) -> str | None:
    for match in _SC_URL_RE.finditer(text):
        candidate = match.group(0).rstrip(".,;:!?)]}")
        normalized = normalize_sc_url(candidate)
        if normalized is not None:
            return normalized
    return None


def _unsynchsafe(data: bytes) -> int:
    return (
        ((data[0] & 0x7F) << 21)
        | ((data[1] & 0x7F) << 14)
        | ((data[2] & 0x7F) << 7)
        | (data[3] & 0x7F)
    )


def _decode_id3_text(encoding: int, data: bytes) -> str:
    if encoding == 0:
        return data.decode("latin-1", errors="replace").rstrip("\x00")
    if encoding == 1:
        return data.decode("utf-16", errors="replace").rstrip("\x00")
    if encoding == 2:
        return data.decode("utf-16-be", errors="replace").rstrip("\x00")
    if encoding == 3:
        return data.decode("utf-8", errors="replace").rstrip("\x00")
    return ""


def _split_encoded_strings(encoding: int, data: bytes) -> tuple[str, str]:
    if encoding in (1, 2):
        for i in range(0, len(data) - 1, 2):
            if data[i : i + 2] == b"\x00\x00":
                return (
                    _decode_id3_text(encoding, data[:i]),
                    _decode_id3_text(encoding, data[i + 2 :]),
                )
        return ("", _decode_id3_text(encoding, data))
    idx = data.find(b"\x00")
    if idx != -1:
        return (
            _decode_id3_text(encoding, data[:idx]),
            _decode_id3_text(encoding, data[idx + 1 :]),
        )
    return ("", _decode_id3_text(encoding, data))


def _is_valid_frame_id(frame_id: bytes) -> bool:
    return all((65 <= b <= 90) or (48 <= b <= 57) for b in frame_id)


def _parse_id3v2_sc_url(mp3_path: Path) -> tuple[bool, str | None]:
    try:
        with mp3_path.open("rb") as f:
            hdr = f.read(10)
            if not hdr:
                return (True, None)
            if len(hdr) < 10 or hdr[:3] != b"ID3":
                return (False, None)
            ver_major = hdr[3]
            flags = hdr[5]
            tag_size = _unsynchsafe(hdr[6:10])
            if ver_major not in (2, 3, 4) or (flags & 0x80):
                return (False, None)
            end_pos = 10 + tag_size
            if ver_major in (3, 4) and (flags & 0x40):
                ext = f.read(4)
                if len(ext) < 4:
                    return (False, None)
                if ver_major == 3:
                    f.seek(int.from_bytes(ext, "big"), os.SEEK_CUR)
                else:
                    ext_size = _unsynchsafe(ext)
                    f.seek(max(0, ext_size - 4), os.SEEK_CUR)

            comment_candidate: str | None = None
            while f.tell() < end_pos:
                if ver_major == 2:
                    fh = f.read(6)
                    if len(fh) < 6 or fh[:3] == b"\x00\x00\x00":
                        break
                    frame_id = fh[:3]
                    frame_size = int.from_bytes(fh[3:6], "big")
                    frame_flags = 0
                else:
                    fh = f.read(10)
                    if len(fh) < 10 or fh[:4] == b"\x00\x00\x00\x00":
                        break
                    frame_id = fh[:4]
                    frame_size = (
                        _unsynchsafe(fh[4:8])
                        if ver_major == 4
                        else int.from_bytes(fh[4:8], "big")
                    )
                    frame_flags = int.from_bytes(fh[8:10], "big")

                if frame_size <= 0 or not _is_valid_frame_id(frame_id):
                    break
                if f.tell() + frame_size > end_pos:
                    return (comment_candidate is not None, comment_candidate)

                if ver_major == 4 and (frame_flags & 0x000F):
                    f.seek(frame_size, os.SEEK_CUR)
                    continue

                if frame_id in (b"TXXX", b"TXX"):
                    payload = f.read(frame_size)
                    if len(payload) < 2:
                        continue
                    desc, val = _split_encoded_strings(payload[0], payload[1:])
                    desc_low = desc.strip().lower()
                    url = _find_sc_url_in_text(val)
                    if url is not None:
                        if desc_low == "purl":
                            return (True, url)
                        if desc_low == "comment" and comment_candidate is None:
                            comment_candidate = url
                elif frame_id in (b"COMM", b"COM"):
                    payload = f.read(frame_size)
                    if len(payload) < 5:
                        continue
                    _, text = _split_encoded_strings(payload[0], payload[4:])
                    url = _find_sc_url_in_text(text)
                    if url is not None and comment_candidate is None:
                        comment_candidate = url
                else:
                    f.seek(frame_size, os.SEEK_CUR)

            return (True, comment_candidate)
    except OSError:
        return (False, None)


def _extract_via_ffprobe(mp3_path: Path) -> str | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-show_entries",
                "format_tags=purl,comment",
                "-of",
                "json",
                str(mp3_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    tags = data.get("format", {}).get("tags")
    if not isinstance(tags, dict):
        return None
    lowered = {str(k).lower(): str(v) for k, v in tags.items() if v is not None}
    for key in ("purl", "comment"):
        val = lowered.get(key)
        if val:
            url = _find_sc_url_in_text(val)
            if url is not None:
                return url
    return None


def extract_sc_url(mp3_path: Path) -> str | None:
    parsed_ok, url = _parse_id3v2_sc_url(mp3_path)
    if parsed_ok:
        return url
    return _extract_via_ffprobe(mp3_path)


def _iter_mp3_paths(music_dir: Path) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    if not music_dir.is_dir():
        return items
    artist_dirs = sorted(
        (
            entry
            for entry in os.scandir(music_dir)
            if entry.is_dir() and entry.name != "playlists"
        ),
        key=lambda e: e.name,
    )
    for artist_entry in artist_dirs:
        artist = artist_entry.name
        mp3_entries = sorted(
            (
                entry
                for entry in os.scandir(artist_entry.path)
                if entry.is_file() and entry.name.lower().endswith(".mp3")
            ),
            key=lambda e: e.name,
        )
        for mp3_entry in mp3_entries:
            items.append((artist, Path(mp3_entry.path)))
    return items


def index_library(
    music_dir: Path, cache_db: Path | None = None
) -> list[TrackRecord]:
    items = _iter_mp3_paths(music_dir)
    records: list[TrackRecord] = []

    if cache_db is None:
        for artist, mp3_path in items:
            records.append(
                TrackRecord(
                    path=mp3_path,
                    artist=artist,
                    title=mp3_path.stem,
                    sc_url=extract_sc_url(mp3_path),
                )
            )
        return records

    cache_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(cache_db)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS track_cache ("
            "path TEXT PRIMARY KEY, "
            "mtime_ns INTEGER NOT NULL, "
            "sc_url TEXT)"
        )
        cached = {
            row[0]: (row[1], row[2])
            for row in conn.execute("SELECT path, mtime_ns, sc_url FROM track_cache")
        }
        updates: list[tuple[str, int, str | None]] = []
        for artist, mp3_path in items:
            path_str = str(mp3_path)
            mtime_ns = mp3_path.stat().st_mtime_ns
            entry = cached.get(path_str)
            if entry is not None and entry[0] == mtime_ns:
                sc_url = entry[1]
            else:
                sc_url = extract_sc_url(mp3_path)
                updates.append((path_str, mtime_ns, sc_url))
            records.append(
                TrackRecord(
                    path=mp3_path,
                    artist=artist,
                    title=mp3_path.stem,
                    sc_url=sc_url,
                )
            )
        if updates:
            conn.executemany(
                "INSERT OR REPLACE INTO track_cache (path, mtime_ns, sc_url) "
                "VALUES (?, ?, ?)",
                updates,
            )
            conn.commit()
    finally:
        conn.close()

    return records
