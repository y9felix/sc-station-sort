import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from sc_sort.soundcloud import SCTrack, SoundCloudClient


class TestSoundCloudClient(unittest.TestCase):
    def test_offline_mode_returns_cached_and_skips_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"
            client._http_get_json = MagicMock(
                return_value={
                    "id": 123,
                    "permalink_url": "https://soundcloud.com/a/b",
                    "user": {"username": "a"},
                    "title": "b",
                    "genre": "dnb",
                    "tag_list": 'breakcore "drum and bass"',
                }
            )
            t = client.resolve_track("https://soundcloud.com/a/b")
            self.assertIsNotNone(t)
            self.assertEqual(t.sc_id, 123)
            self.assertEqual(t.artist, "a")
            self.assertEqual(t.title, "b")
            self.assertEqual(t.genre, "dnb")
            self.assertEqual(t.tags, ["breakcore", "drum and bass"])

            offline_client = SoundCloudClient(db, offline=True, min_delay=0.0)
            offline_client._http_get_json = MagicMock(
                side_effect=AssertionError("network called")
            )
            t2 = offline_client.resolve_track("https://soundcloud.com/a/b")
            self.assertEqual(t2, t)
            self.assertEqual(offline_client.fetch_station(999), [])

    def test_404_caches_missing_and_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"
            client._http_get_json = MagicMock(side_effect=FileNotFoundError("404"))
            self.assertIsNone(client.resolve_track("https://soundcloud.com/dead/track"))
            self.assertIsNone(client.resolve_track("https://soundcloud.com/dead/track"))
            self.assertEqual(client._http_get_json.call_count, 1)

            client2 = SoundCloudClient(db, offline=False, min_delay=0.0)
            client2._client_id = "cid"
            client2._http_get_json = MagicMock(
                side_effect=AssertionError("should not retry cached 404")
            )
            self.assertIsNone(client2.resolve_track("https://soundcloud.com/dead/track"))

    def test_401_and_403_refresh_client_id_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            for status in (401, 403):
                client = SoundCloudClient(db, offline=False, min_delay=0.0)
                client._client_id = f"stale_{status}"
                seen_urls: list[str] = []

                def fake_get_json(url: str):
                    seen_urls.append(url)
                    if f"client_id=stale_{status}" in url:
                        raise urllib.error.HTTPError(
                            url, status, "Auth error", {}, None
                        )
                    return {
                        "id": 400 + status,
                        "permalink_url": f"https://soundcloud.com/u/t{status}",
                        "user": {"username": "u"},
                        "title": f"t{status}",
                        "genre": "electronic",
                        "tag_list": "idm",
                    }

                client._http_get_json = fake_get_json
                client._discover_client_id = MagicMock(return_value=f"fresh_{status}")
                track = client.resolve_track(f"https://soundcloud.com/u/t{status}")
                self.assertIsNotNone(track)
                self.assertEqual(track.sc_id, 400 + status)
                self.assertEqual(client._client_id, f"fresh_{status}")
                self.assertEqual(len(seen_urls), 2)
                self.assertIn(f"client_id=fresh_{status}", seen_urls[1])

    def test_429_and_5xx_exponential_backoff_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"

            attempts = {"count": 0}

            def fake_get_json(url: str):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise urllib.error.HTTPError(url, 429, "Too Many", {}, None)
                if attempts["count"] == 2:
                    raise urllib.error.HTTPError(url, 503, "Unavailable", {}, None)
                return {
                    "id": 777,
                    "permalink_url": "https://soundcloud.com/a/retry",
                    "user": {"username": "a"},
                    "title": "retry",
                    "genre": "",
                    "tag_list": "",
                }

            client._http_get_json = fake_get_json
            with patch("sc_sort.soundcloud.time.sleep") as mock_sleep:
                track = client.resolve_track("https://soundcloud.com/a/retry")
            self.assertIsNotNone(track)
            self.assertEqual(track.sc_id, 777)
            self.assertEqual(attempts["count"], 3)
            delays = [call.args[0] for call in mock_sleep.call_args_list]
            self.assertEqual(len(delays), 2)
            self.assertGreater(delays[1], delays[0])

    def test_discover_client_id_from_js_bundles_and_ytdlp_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)

            def fake_get_text(url: str) -> str:
                if url == "https://soundcloud.com/":
                    return (
                        '<html><script src="https://a-v2.sndcdn.com/assets/1.js"></script>'
                        '<script src="https://a-v2.sndcdn.com/assets/2.js"></script></html>'
                    )
                if url == "https://a-v2.sndcdn.com/assets/2.js":
                    return 'var x={client_id:"AbCdEf0123456789AbCdEf0123456789"};'
                return ""

            client._http_get_text = fake_get_text
            cid = client._discover_client_id()
            self.assertEqual(cid, "AbCdEf0123456789AbCdEf0123456789")

            client2 = SoundCloudClient(db, offline=False, min_delay=0.0)
            client2._http_get_text = MagicMock(side_effect=OSError("blocked"))
            with (
                patch.object(Path, "exists", return_value=False),
                patch("sc_sort.soundcloud.subprocess.run") as mock_run,
            ):
                mock_run.return_value.returncode = 0
                mock_run.return_value.stdout = ""
                mock_run.return_value.stderr = (
                    "[debug] [soundcloud] Extracting URL\n"
                    "[debug] https://api-v2.soundcloud.com/x?client_id=ZyXwVu9876543210ZyXwVu9876543210\n"
                )
                cid2 = client2._discover_client_id()
            self.assertEqual(cid2, "ZyXwVu9876543210ZyXwVu9876543210")

    def test_fetch_station_batches_tracks_by_50_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"

            def make_track_dict(tid: int) -> dict:
                return {
                    "id": tid,
                    "permalink_url": f"https://soundcloud.com/artist{tid}/track-{tid}",
                    "user": {"username": f"artist{tid}"},
                    "title": f"track-{tid}",
                    "genre": "jungle",
                    "tag_list": f"tag{tid}",
                }

            station_tracks = [make_track_dict(1), make_track_dict(2)] + [
                {"id": tid, "kind": "track"} for tid in range(3, 121)
            ]
            batch_sizes: list[int] = []

            def fake_get_json(url: str):
                if "track-stations:42" in url:
                    return {"tracks": station_tracks}
                if "/tracks?ids=" in url:
                    ids_part = url.split("ids=", 1)[1].split("&", 1)[0]
                    ids = [int(x) for x in ids_part.split(",") if x]
                    batch_sizes.append(len(ids))
                    return [make_track_dict(tid) for tid in ids]
                raise AssertionError(f"unexpected url: {url}")

            client._http_get_json = fake_get_json
            tracks = client.fetch_station(42)
            self.assertEqual(len(tracks), 120)
            self.assertEqual([t.sc_id for t in tracks], list(range(1, 121)))
            self.assertEqual(batch_sizes, [50, 50, 18])
            self.assertIsInstance(tracks[0], SCTrack)

            offline_client = SoundCloudClient(db, offline=True, min_delay=0.0)
            offline_client._http_get_json = MagicMock(
                side_effect=AssertionError("network called")
            )
            cached_tracks = offline_client.fetch_station(42)
            self.assertEqual(cached_tracks, tracks)

    def test_fetch_station_falls_back_to_ytdlp(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"

            def fake_get_json(url: str):
                if "track-stations:55" in url:
                    raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
                if "/tracks?ids=" in url:
                    return [
                        {
                            "id": 1001,
                            "permalink_url": "https://soundcloud.com/u1/t1",
                            "user": {"username": "u1"},
                            "title": "t1",
                            "genre": "ambient",
                            "tag_list": "space",
                        },
                        {
                            "id": 1002,
                            "permalink_url": "https://soundcloud.com/u2/t2",
                            "user": {"username": "u2"},
                            "title": "t2",
                            "genre": "ambient",
                            "tag_list": '"deep space"',
                        },
                    ]
                raise AssertionError(f"unexpected url: {url}")

            client._http_get_json = fake_get_json
            ytdlp_json = json.dumps(
                {
                    "entries": [
                        {"id": "1001", "title": "t1"},
                        {"id": 1002, "title": "t2"},
                    ]
                }
            )
            with patch("sc_sort.soundcloud.subprocess.run") as mock_run:
                mock_run.return_value.returncode = 0
                mock_run.return_value.stdout = ytdlp_json
                tracks = client.fetch_station(55)

            self.assertEqual([t.sc_id for t in tracks], [1001, 1002])
            self.assertEqual(tracks[1].tags, ["deep space"])
            cmd = mock_run.call_args.args[0]
            self.assertIn("--flat-playlist", cmd)
            self.assertIn("--dump-single-json", cmd)

    def test_resolve_normalizes_url_and_uses_station_permalink_for_ytdlp(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"
            client._http_get_json = MagicMock(
                return_value={
                    "id": 888,
                    "permalink_url": "https://soundcloud.com/artist/seed",
                    "user": {"username": "artist"},
                    "title": "seed",
                    "genre": "techno",
                    "tag_list": "acid",
                }
            )
            t = client.resolve_track("https://soundcloud.com/Artist/Seed/?si=xyz")
            self.assertIsNotNone(t)
            self.assertEqual(t.sc_id, 888)
            self.assertEqual(
                client.resolve_track("https://soundcloud.com/artist/seed"), t
            )
            self.assertEqual(client._http_get_json.call_count, 1)

            client._http_get_json = MagicMock(side_effect=FileNotFoundError("404"))
            with patch("sc_sort.soundcloud.subprocess.run") as mock_run:
                mock_run.return_value.returncode = 0
                mock_run.return_value.stdout = json.dumps({"entries": []})
                self.assertEqual(client.fetch_station(888), [])
            cmd = mock_run.call_args.args[0]
            self.assertIn("https://soundcloud.com/stations/track/artist/seed", cmd)

    def test_transient_network_errors_retry_with_backoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"

            attempts = {"count": 0}

            def fake_get_json(url: str):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise urllib.error.URLError("temp dns failure")
                if attempts["count"] == 2:
                    raise TimeoutError("read timed out")
                if attempts["count"] == 3:
                    raise OSError("connection reset")
                return {
                    "id": 777,
                    "permalink_url": "https://soundcloud.com/u/retry",
                    "user": {"username": "u"},
                    "title": "retry",
                    "genre": "dnb",
                    "tag_list": "",
                }

            client._http_get_json = fake_get_json
            with patch("sc_sort.soundcloud.time.sleep") as mock_sleep:
                track = client.resolve_track("https://soundcloud.com/u/retry")

            self.assertIsNotNone(track)
            self.assertEqual(track.sc_id, 777)
            self.assertEqual(attempts["count"], 4)
            self.assertEqual(
                [call.args[0] for call in mock_sleep.call_args_list],
                [1.0, 2.0, 4.0],
            )

            client._http_get_json = MagicMock(side_effect=TimeoutError("still down"))
            with patch("sc_sort.soundcloud.time.sleep") as mock_sleep:
                with self.assertRaises(TimeoutError):
                    client.resolve_track("https://soundcloud.com/u/always-down")
            self.assertEqual(mock_sleep.call_count, 4)

    def test_fetch_station_ytdlp_fallback_restricted_to_400_404_410(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            for code in (400, 410):
                client = SoundCloudClient(db, offline=False, min_delay=0.0)
                client._client_id = "cid"

                def fake_err(url: str, status: int = code):
                    raise urllib.error.HTTPError(url, status, "err", {}, None)

                client._http_get_json = fake_err
                with patch("sc_sort.soundcloud.subprocess.run") as mock_run:
                    mock_run.return_value.returncode = 0
                    mock_run.return_value.stdout = json.dumps({"entries": []})
                    self.assertEqual(client.fetch_station(1000 + code), [])
                mock_run.assert_called_once()

            for code in (429, 401, 403):
                client = SoundCloudClient(db, offline=False, min_delay=0.0)
                client._client_id = "cid"
                client._discover_client_id = MagicMock(return_value="cid2")

                def fake_auth_or_rate(url: str, status: int = code):
                    raise urllib.error.HTTPError(url, status, "err", {}, None)

                client._http_get_json = fake_auth_or_rate
                with patch("sc_sort.soundcloud.time.sleep"), patch(
                    "sc_sort.soundcloud.subprocess.run"
                ) as mock_run:
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        client.fetch_station(2000 + code)
                self.assertEqual(ctx.exception.code, code)
                ctx.exception.close()
                mock_run.assert_not_called()

    def test_request_json_retries_403_with_backoff_after_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "stale"
            attempts = {"count": 0}

            def fake_get_json(url: str):
                attempts["count"] += 1
                if attempts["count"] <= 2:
                    raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
                return {
                    "id": 888,
                    "permalink_url": "https://soundcloud.com/a/after403",
                    "user": {"username": "a"},
                    "title": "after403",
                    "genre": "",
                    "tag_list": "",
                }

            client._http_get_json = fake_get_json
            client._discover_client_id = MagicMock(return_value="fresh")
            with patch("sc_sort.soundcloud.time.sleep") as mock_sleep:
                track = client.resolve_track("https://soundcloud.com/a/after403")
            self.assertIsNotNone(track)
            self.assertEqual(track.sc_id, 888)
            self.assertEqual(attempts["count"], 3)
            self.assertEqual(mock_sleep.call_count, 1)


if __name__ == "__main__":
    unittest.main()
