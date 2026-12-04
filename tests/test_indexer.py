import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sc_sort.indexer import (
    TrackRecord,
    extract_sc_url,
    index_library,
    normalize_sc_url,
)


def _synchsafe(n: int) -> bytes:
    return bytes(
        [
            (n >> 21) & 0x7F,
            (n >> 14) & 0x7F,
            (n >> 7) & 0x7F,
            n & 0x7F,
        ]
    )


def _make_id3v2(frames: list[tuple[str, bytes]], version: int = 3) -> bytes:
    body = bytearray()
    for frame_id, payload in frames:
        size_bytes = (
            _synchsafe(len(payload))
            if version == 4
            else struct.pack(">I", len(payload))
        )
        body.extend(frame_id.encode("ascii"))
        body.extend(size_bytes)
        body.extend(b"\x00\x00")
        body.extend(payload)
    header = b"ID3" + bytes([version, 0, 0]) + _synchsafe(len(body))
    return bytes(header + body)


class TestIndexer(unittest.TestCase):
    def test_normalize_sc_url_strips_query_and_trailing_slash(self):
        self.assertEqual(
            normalize_sc_url("https://soundcloud.com/shtrihcod/one-winged_angel/?si=abc"),
            "https://soundcloud.com/shtrihcod/one-winged_angel",
        )
        self.assertIsNone(normalize_sc_url("https://example.com/not-soundcloud"))

    def test_normalize_sc_url_handles_case_fragments_and_invalid_paths(self):
        self.assertEqual(
            normalize_sc_url("  HTTPS://SoundCloud.COM/Artist_1/Track-2/#t=10 "),
            "https://soundcloud.com/artist_1/track-2",
        )
        self.assertEqual(
            normalize_sc_url("http://www.soundcloud.com/artist/track/"),
            "http://soundcloud.com/artist/track",
        )
        self.assertIsNone(normalize_sc_url("https://soundcloud.com/only-user"))
        self.assertIsNone(normalize_sc_url("https://soundcloud.com/user/sets/list"))
        self.assertIsNone(normalize_sc_url(""))

    def test_extract_sc_url_reads_id3v23_txxx_purl_and_skips_apic(self):
        apic_payload = b"\x00image/jpeg\x00\x03\x00" + (b"\xff" * 4096)
        txxx_payload = b"\x00purl\x00https://soundcloud.com/User/Track/?si=xyz"
        tag = _make_id3v2([("APIC", apic_payload), ("TXXX", txxx_payload)], version=3)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "song.mp3"
            p.write_bytes(tag)
            self.assertEqual(extract_sc_url(p), "https://soundcloud.com/user/track")

    def test_extract_sc_url_reads_utf16_txxx_and_comm_id3v24(self):
        desc = "purl".encode("utf-16")
        val = "https://soundcloud.com/Artist/Utf16".encode("utf-16")
        txxx_utf16 = b"\x01" + desc + b"\x00\x00" + val
        comm_payload = b"\x00eng" + b"\x00" + b"Listen: https://soundcloud.com/a/b?si=1"

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "utf16.mp3"
            p1.write_bytes(_make_id3v2([("TXXX", txxx_utf16)], version=4))
            self.assertEqual(extract_sc_url(p1), "https://soundcloud.com/artist/utf16")

            p2 = Path(tmp) / "comm.mp3"
            p2.write_bytes(_make_id3v2([("COMM", comm_payload)], version=4))
            self.assertEqual(extract_sc_url(p2), "https://soundcloud.com/a/b")

    def test_extract_sc_url_falls_back_to_ffprobe_for_non_id3(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.mp3"
            p.write_bytes(b"\xff\xfb\x90\x00" + b"\x00" * 64)
            fake_out = json.dumps(
                {"format": {"tags": {"purl": "https://soundcloud.com/u/t/?si=1"}}}
            )
            with patch("sc_sort.indexer.subprocess.run") as mock_run:
                mock_run.return_value.returncode = 0
                mock_run.return_value.stdout = fake_out
                url = extract_sc_url(p)
            self.assertEqual(url, "https://soundcloud.com/u/t")
            mock_run.assert_called_once()

    def test_index_library_handles_unicode_paths_and_missing_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artist_dir = root / "␠\u202e"
            artist_dir.mkdir()
            (artist_dir / "track1.mp3").write_bytes(b"")
            (artist_dir / "track2.mp3").write_bytes(b"")
            (root / "playlists").mkdir()
            (root / "playlists" / "ignored.mp3").write_bytes(b"")

            def fake_extract(p: Path) -> str | None:
                if p.name == "track1.mp3":
                    return "https://soundcloud.com/a/t1"
                return None

            with patch("sc_sort.indexer.extract_sc_url", side_effect=fake_extract):
                records = index_library(root)

            self.assertEqual(len(records), 2)
            self.assertIsInstance(records[0], TrackRecord)
            by_name = {r.path.name: r for r in records}
            self.assertEqual(by_name["track1.mp3"].sc_url, "https://soundcloud.com/a/t1")
            self.assertEqual(by_name["track1.mp3"].artist, "␠\u202e")
            self.assertEqual(by_name["track1.mp3"].title, "track1")
            self.assertIsNone(by_name["track2.mp3"].sc_url)

    def test_index_library_caches_by_mtime_ns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "music"
            artist_dir = root / "artist"
            artist_dir.mkdir(parents=True)
            t1 = artist_dir / "one.mp3"
            t1.write_bytes(b"")
            db = Path(tmp) / "cache.sqlite"

            with patch(
                "sc_sort.indexer.extract_sc_url",
                return_value="https://soundcloud.com/artist/one",
            ) as mock_ext:
                first = index_library(root, cache_db=db)
                self.assertEqual(mock_ext.call_count, 1)
                self.assertEqual(first[0].sc_url, "https://soundcloud.com/artist/one")

            with patch(
                "sc_sort.indexer.extract_sc_url",
                side_effect=AssertionError("should use cache"),
            ):
                second = index_library(root, cache_db=db)
                self.assertEqual(second[0].sc_url, "https://soundcloud.com/artist/one")

            st = t1.stat()
            os.utime(t1, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            with patch(
                "sc_sort.indexer.extract_sc_url",
                return_value="https://soundcloud.com/artist/updated",
            ) as mock_ext:
                third = index_library(root, cache_db=db)
                self.assertEqual(mock_ext.call_count, 1)
                self.assertEqual(third[0].sc_url, "https://soundcloud.com/artist/updated")

    def test_normalize_and_find_sc_url_handles_brackets_and_delimiters(self):
        self.assertIsNone(normalize_sc_url("[https://equilateral-records.bandcamp.com]"))
        self.assertIsNone(normalize_sc_url("https://equilateral-records.bandcamp.com]"))
        comm_payload = (
            b"\x00eng\x00"
            + b"[https://equilateral-records.bandcamp.com] (https://soundcloud.com/a/b)"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "delim.mp3"
            p.write_bytes(_make_id3v2([("COMM", comm_payload)], version=4))
            self.assertEqual(extract_sc_url(p), "https://soundcloud.com/a/b")

    def test_txxx_ignores_unrelated_descriptions_and_accepts_comment(self):
        desc_payload = b"\x00description\x00https://soundcloud.com/wrong/desc"
        syn_payload = b"\x00synopsis\x00https://soundcloud.com/wrong/syn"
        comm_payload = b"\x00comment\x00https://soundcloud.com/right/comm"
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "unrelated.mp3"
            p1.write_bytes(
                _make_id3v2([("TXXX", desc_payload), ("TXXX", syn_payload)], version=3)
            )
            self.assertIsNone(extract_sc_url(p1))

            p2 = Path(tmp) / "comment.mp3"
            p2.write_bytes(
                _make_id3v2([("TXXX", desc_payload), ("TXXX", comm_payload)], version=3)
            )
            self.assertEqual(extract_sc_url(p2), "https://soundcloud.com/right/comm")


if __name__ == "__main__":
    unittest.main()
