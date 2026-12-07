import contextlib
import io
import json
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sc_sort.cli import main
from sc_sort.cluster import PlaylistPlan
from sc_sort.playlist import write_playlists
from sc_sort.soundcloud import SoundCloudClient


class TestPlaylistWriter(unittest.TestCase):
    def test_clears_stale_playlists_and_writes_unsorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "playlists"
            out_dir.mkdir()
            (out_dir / "old-stale.m3u8").write_text("#EXTM3U\n", encoding="utf-8")
            plan = PlaylistPlan(
                playlists={"dnb": [Path("/m/b/2.mp3"), Path("/m/a/1.mp3")]},
                unsorted=[Path("/m/c/3.mp3")],
            )
            with patch("sc_sort.playlist.subprocess.run") as mock_run:
                mock_run.return_value.stdout = "#EXTM3U\n/m/a/1.mp3\n"
                mock_run.return_value.stderr = ""
                mock_run.return_value.returncode = 0
                counts = write_playlists(
                    plan, out_dir, Path("/usr/bin/true"), dry_run=False
                )

            self.assertFalse((out_dir / "old-stale.m3u8").exists())
            self.assertTrue((out_dir / "dnb.m3u8").exists())
            self.assertTrue((out_dir / "unsorted.m3u8").exists())
            self.assertEqual(counts["dnb"], 2)
            self.assertEqual(counts["unsorted"], 1)
            self.assertEqual(mock_run.call_count, 2)
            first_call = mock_run.call_args_list[0]
            self.assertEqual(first_call.args[0], ["/usr/bin/true"])
            self.assertEqual(
                first_call.kwargs["input"],
                "/m/a/1.mp3\n/m/b/2.mp3\n",
            )

    def test_preserves_root_playlists_and_skips_empty_unsorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            music_dir = Path(tmp) / "music"
            music_dir.mkdir()
            root_playlist = music_dir / "unsorted.m3u8"
            root_playlist.write_text("#EXTM3U\nkeep-me\n", encoding="utf-8")
            out_dir = music_dir / "playlists"
            out_dir.mkdir()
            (out_dir / "stale.m3u8").write_text("stale\n", encoding="utf-8")
            plan = PlaylistPlan(
                playlists={"techno": [Path("/m/t/1.mp3"), Path("/m/t/1.mp3")]},
                unsorted=[],
            )
            with patch("sc_sort.playlist.subprocess.run") as mock_run:
                mock_run.return_value.stdout = "#EXTM3U\n/m/t/1.mp3\n"
                mock_run.return_value.stderr = ""
                mock_run.return_value.returncode = 0
                counts = write_playlists(
                    plan, out_dir, Path("/usr/bin/true"), dry_run=False
                )

            self.assertEqual(
                root_playlist.read_text(encoding="utf-8"),
                "#EXTM3U\nkeep-me\n",
            )
            self.assertFalse((out_dir / "stale.m3u8").exists())
            self.assertFalse((out_dir / "unsorted.m3u8").exists())
            self.assertEqual(counts, {"techno": 1})

    def test_dry_run_does_not_write_or_clear_or_invoke_m3u8gen(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "playlists"
            plan = PlaylistPlan(
                playlists={"ambient": [Path("/m/a/1.mp3")]},
                unsorted=[Path("/m/u/2.mp3")],
            )
            with patch("sc_sort.playlist.subprocess.run") as mock_run:
                counts = write_playlists(
                    plan, out_dir, Path("/usr/bin/true"), dry_run=True
                )

            mock_run.assert_not_called()
            self.assertFalse(out_dir.exists())
            self.assertEqual(counts, {"ambient": 1, "unsorted": 1})

    def test_m3u8gen_error_raises_and_cleans_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "playlists"
            plan = PlaylistPlan(
                playlists={"breakcore": [Path("/m/b/1.mp3")]},
                unsorted=[],
            )
            with patch("sc_sort.playlist.subprocess.run") as mock_run:
                mock_run.return_value.stdout = ""
                mock_run.return_value.stderr = "boom"
                mock_run.return_value.returncode = 1
                with self.assertRaises(RuntimeError):
                    write_playlists(
                        plan, out_dir, Path("/usr/bin/false"), dry_run=False
                    )

            self.assertEqual(list(out_dir.iterdir()), [])

    def test_m3u8gen_error_preserves_existing_playlists(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "playlists"
            out_dir.mkdir()
            existing = out_dir / "keep.m3u8"
            existing.write_text("#EXTM3U\nkeep\n", encoding="utf-8")
            plan = PlaylistPlan(
                playlists={
                    "first": [Path("/m/a/1.mp3")],
                    "second": [Path("/m/b/2.mp3")],
                },
                unsorted=[],
            )
            calls = {"count": 0}

            def fake_run(*args, **kwargs):
                calls["count"] += 1
                res = subprocess.CompletedProcess(args[0], 0, "#EXTM3U\nok\n", "")
                if calls["count"] == 2:
                    res.returncode = 1
                    res.stdout = ""
                    res.stderr = "boom"
                return res

            with patch("sc_sort.playlist.subprocess.run", side_effect=fake_run):
                with self.assertRaises(RuntimeError):
                    write_playlists(
                        plan, out_dir, Path("/usr/bin/true"), dry_run=False
                    )

            self.assertEqual(existing.read_text(encoding="utf-8"), "#EXTM3U\nkeep\n")
            self.assertEqual([p.name for p in out_dir.iterdir()], ["keep.m3u8"])

    def test_rejects_unsafe_playlist_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "playlists"
            plan = PlaylistPlan(
                playlists={"../escape": [Path("/m/b/1.mp3")]},
                unsorted=[],
            )
            with self.assertRaises(ValueError):
                write_playlists(plan, out_dir, Path("/usr/bin/true"), dry_run=False)

    def test_real_m3u8gen_integration(self):
        m3u8gen_bin = Path.home() / ".local" / "bin" / "m3u8gen"
        if not m3u8gen_bin.exists():
            self.skipTest("m3u8gen binary not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp3 = root / "track #1?.mp3"
            mp3.write_bytes(b"")
            out_dir = root / "playlists"
            plan = PlaylistPlan(playlists={"dnb": [mp3]}, unsorted=[])
            counts = write_playlists(plan, out_dir, m3u8gen_bin, dry_run=False)
            self.assertEqual(counts, {"dnb": 1})
            content = (out_dir / "dnb.m3u8").read_text(encoding="utf-8")
            self.assertTrue(content.startswith("#EXTM3U\n"))
            self.assertIn("#EXTINF:-1,track #1?\n", content)
            self.assertIn("track %231%3F.mp3\n", content)


class TestCli(unittest.TestCase):
    def _seed_cache(self, cache_db: Path, tracks: list[tuple[int, str, str, str, str]]) -> None:
        SoundCloudClient(cache_db=cache_db, offline=True)
        conn = sqlite3.connect(cache_db)
        try:
            for sc_id, url, artist, title, genre in tracks:
                payload = json.dumps(
                    {
                        "id": sc_id,
                        "permalink_url": url,
                        "title": title,
                        "genre": genre,
                        "tag_list": "",
                        "user": {"username": artist},
                    }
                )
                conn.execute(
                    "INSERT INTO resolved_tracks (url, sc_id, json_payload, missing) VALUES (?, ?, ?, 0)",
                    (url, sc_id, payload),
                )
                conn.execute(
                    "INSERT INTO track_meta (sc_id, json_payload) VALUES (?, ?)",
                    (sc_id, payload),
                )
                station_ids = [t[0] for t in tracks if t[4] == genre]
                conn.execute(
                    "INSERT INTO stations (sc_id, track_ids_json) VALUES (?, ?)",
                    (sc_id, json.dumps(station_ids)),
                )
            conn.commit()
        finally:
            conn.close()

    def test_cli_offline_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            music_dir = root / "music"
            out_dir = music_dir / "playlists"
            cache_db = root / "cache.sqlite"
            for name in ("a1", "a2"):
                artist_dir = music_dir / name
                artist_dir.mkdir(parents=True)
                url = f"https://soundcloud.com/{name}/t1"
                mp3 = artist_dir / "t1.mp3"
                payload = url.encode("utf-8")
                frame = b"TXXX" + len(b"\x00purl\x00" + payload).to_bytes(4, "big") + b"\x00\x00" + b"\x00purl\x00" + payload
                header = b"ID3\x03\x00\x00" + bytes(
                    [
                        (len(frame) >> 21) & 0x7F,
                        (len(frame) >> 14) & 0x7F,
                        (len(frame) >> 7) & 0x7F,
                        len(frame) & 0x7F,
                    ]
                )
                mp3.write_bytes(header + frame)

            self._seed_cache(
                cache_db,
                [
                    (101, "https://soundcloud.com/a1/t1", "a1", "t1", "Jungle"),
                    (102, "https://soundcloud.com/a2/t1", "a2", "t1", "Jungle"),
                ],
            )

            stdout_dry = io.StringIO()
            with contextlib.redirect_stdout(stdout_dry):
                rc = main(
                    [
                        "--music-dir",
                        str(music_dir),
                        "--out-dir",
                        str(out_dir),
                        "--cache-db",
                        str(cache_db),
                        "--offline",
                        "--dry-run",
                        "--min-clusters",
                        "1",
                        "--max-clusters",
                        "5",
                        "--confidence",
                        "0.25",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertFalse(out_dir.exists())
            self.assertIn("jungle: 2", stdout_dry.getvalue())

            stdout_write = io.StringIO()
            with patch("sc_sort.playlist.subprocess.run") as mock_run:
                mock_run.return_value.stdout = "#EXTM3U\n"
                mock_run.return_value.stderr = ""
                mock_run.return_value.returncode = 0
                with contextlib.redirect_stdout(stdout_write):
                    rc = main(
                        [
                            "--music-dir",
                            str(music_dir),
                            "--out-dir",
                            str(out_dir),
                            "--cache-db",
                            str(cache_db),
                            "--offline",
                            "--min-clusters",
                            "1",
                            "--max-clusters",
                            "5",
                            "--confidence",
                            "0.25",
                            "--m3u8gen",
                            "/usr/bin/true",
                        ]
                    )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "jungle.m3u8").exists())
            self.assertIn("jungle: 2", stdout_write.getvalue())

    def test_cli_rejects_out_dir_equal_to_music_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            music_dir = Path(tmp) / "music"
            music_dir.mkdir()
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = main(["--music-dir", str(music_dir), "--out-dir", str(music_dir)])
            self.assertNotEqual(rc, 0)

    def test_cli_help_exits_zero(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as ctx:
                main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("--music-dir", stdout.getvalue())
        self.assertIn("--offline", stdout.getvalue())
        self.assertIn("--dry-run", stdout.getvalue())

    def test_entrypoint_script_runs_from_arbitrary_cwd(self):
        script = Path(__file__).resolve().parent.parent / "sc-station-sort"
        result = subprocess.run(
            ["python3", str(script), "--help"],
            cwd="/tmp",
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("--music-dir", result.stdout)

    def test_write_playlists_uses_custom_unsorted_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            m3u8gen = root / "m3u8gen"
            m3u8gen.write_text("#!/bin/sh\ncat\n")
            m3u8gen.chmod(0o755)
            plan = PlaylistPlan(
                playlists={"trashwave": [Path("/m/a.mp3")]},
                unsorted=[Path("/m/b.mp3")],
            )
            counts = write_playlists(plan, out_dir, m3u8gen, unsorted_name="soundtrack")
            self.assertEqual(counts, {"trashwave": 1, "soundtrack": 1})
            self.assertTrue((out_dir / "soundtrack.m3u8").is_file())
            self.assertFalse((out_dir / "unsorted.m3u8").exists())


if __name__ == "__main__":
    unittest.main()
