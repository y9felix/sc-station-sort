import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from sc_sort.crawler import CrawlResult, crawl_library, crawl_unsorted
from sc_sort.indexer import TrackRecord
from sc_sort.soundcloud import SCTrack, SoundCloudClient


class TestCrawler(unittest.TestCase):
    def test_consistent_artist_stops_after_initial_sample(self):
        records = [
            TrackRecord(
                Path(f"/m/artA/t{i}.mp3"),
                "artA",
                f"t{i}",
                f"https://soundcloud.com/a/t{i}",
            )
            for i in range(6)
        ]
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            int(u[-1]), u, "artA", u[-2:], "dnb", []
        )
        client.fetch_station.return_value = [
            SCTrack(10, "https://soundcloud.com/x/10", "x", "10", "dnb", []),
            SCTrack(11, "https://soundcloud.com/x/11", "x", "11", "dnb", []),
            SCTrack(12, "https://soundcloud.com/x/12", "x", "12", "dnb", []),
        ]
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=6,
            consistency_threshold=0.5,
        )
        self.assertIn("artA", res.consistent_artists)
        self.assertEqual(client.fetch_station.call_count, 2)
        self.assertEqual(client.resolve_track.call_count, 2)

    def test_divergent_artist_samples_more_tracks(self):
        records = [
            TrackRecord(
                Path(f"/m/artB/t{i}.mp3"),
                "artB",
                f"t{i}",
                f"https://soundcloud.com/b/t{i}",
            )
            for i in range(5)
        ]
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            int(u[-1]), u, "artB", u[-2:], "", []
        )
        client.fetch_station.side_effect = lambda sid: [
            SCTrack(100 + sid * 10, f"https://soundcloud.com/y/{sid}", "y", "y", "", [])
        ]
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=5,
            consistency_threshold=0.5,
        )
        self.assertNotIn("artB", res.consistent_artists)
        self.assertEqual(client.fetch_station.call_count, 5)

    def test_divergent_artist_caps_expansion_at_max_per_artist(self):
        records = [
            TrackRecord(
                Path(f"/m/artB/t{i}.mp3"),
                "artB",
                f"t{i}",
                f"https://soundcloud.com/b/t{i}",
            )
            for i in range(10)
        ]
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            int(u[-1]), u, "artB", u[-2:], "", []
        )
        client.fetch_station.side_effect = lambda sid: [
            SCTrack(
                100 + sid * 10,
                f"https://soundcloud.com/y/{sid}",
                f"other{sid}",
                "y",
                "",
                [],
            )
        ]
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=5,
            consistency_threshold=0.6,
        )
        self.assertNotIn("artB", res.consistent_artists)
        self.assertEqual(client.resolve_track.call_count, 5)
        self.assertEqual(client.fetch_station.call_count, 5)
        self.assertEqual(len(res.local_by_id), 5)
        self.assertEqual(len(res.stations), 5)

    def test_consistent_via_shared_local_artists(self):
        records = [
            TrackRecord(
                Path(f"/m/artA/t{i}.mp3"),
                "artA",
                f"t{i}",
                f"https://soundcloud.com/a/t{i}",
            )
            for i in range(6)
        ] + [
            TrackRecord(Path("/m/artB/b0.mp3"), "artB", "b0", None),
            TrackRecord(Path("/m/artC/c0.mp3"), "artC", "c0", None),
        ]
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            int(u[-1]), u, "artA", u[-2:], "", []
        )

        def fetch_station(sid):
            base = 100 + sid * 10
            return [
                SCTrack(base + 1, f"https://soundcloud.com/b/{base + 1}", "ArtB", "x", "", []),
                SCTrack(base + 2, f"https://soundcloud.com/c/{base + 2}", "artc", "y", "", []),
            ]

        client.fetch_station.side_effect = fetch_station
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=6,
            consistency_threshold=0.6,
        )
        self.assertIn("artA", res.consistent_artists)
        self.assertEqual(client.fetch_station.call_count, 2)

    def test_own_artist_in_station_does_not_inflate_consistency(self):
        records = [
            TrackRecord(
                Path(f"/m/artA/t{i}.mp3"),
                "artA",
                f"t{i}",
                f"https://soundcloud.com/a/t{i}",
            )
            for i in range(5)
        ]
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            int(u[-1]), u, "artA", u[-2:], "", []
        )
        client.fetch_station.side_effect = lambda sid: [
            SCTrack(
                100 + sid * 10,
                f"https://soundcloud.com/a/other{sid}",
                "artA",
                f"other{sid}",
                "",
                [],
            )
        ]
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=5,
            consistency_threshold=0.6,
        )
        self.assertNotIn("artA", res.consistent_artists)
        self.assertEqual(client.fetch_station.call_count, 5)

    def test_skips_none_sc_url_and_populates_result_maps(self):
        records = [
            TrackRecord(Path("/m/artA/no_url.mp3"), "artA", "no_url", None),
            TrackRecord(
                Path("/m/artA/t1.mp3"),
                "artA",
                "t1",
                "https://soundcloud.com/a/t1",
            ),
            TrackRecord(
                Path("/m/artA/t2.mp3"),
                "artA",
                "t2",
                "https://soundcloud.com/a/t2",
            ),
        ]
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            int(u[-1]), u, "artA", u[-2:], "techno", ["dark"]
        )
        station_track = SCTrack(
            99, "https://soundcloud.com/z/99", "z", "99", "techno", []
        )
        client.fetch_station.return_value = [station_track]
        res = crawl_library(records, client, initial_per_artist=2, max_per_artist=4)
        self.assertIn("artA", res.consistent_artists)
        self.assertEqual(set(res.local_by_id.keys()), {1, 2})
        self.assertEqual(res.local_by_id[1], records[1])
        self.assertEqual(res.local_by_id[2], records[2])
        self.assertEqual(res.stations, {1: [99], 2: [99]})
        self.assertIn(1, res.track_meta)
        self.assertIn(2, res.track_meta)
        self.assertEqual(res.track_meta[99], station_track)
        for call in client.resolve_track.call_args_list:
            self.assertIsNotNone(call.args[0])

    def test_single_track_artist_not_marked_consistent(self):
        records = [
            TrackRecord(
                Path("/m/solo/t0.mp3"),
                "solo",
                "t0",
                "https://soundcloud.com/solo/t0",
            )
        ]
        client = MagicMock()
        client.resolve_track.return_value = SCTrack(
            1, "https://soundcloud.com/solo/t0", "solo", "t0", "", []
        )
        client.fetch_station.return_value = [
            SCTrack(10, "https://soundcloud.com/x/10", "x", "10", "", [])
        ]
        res = crawl_library(records, client)
        self.assertNotIn("solo", res.consistent_artists)
        self.assertEqual(client.fetch_station.call_count, 1)

    def test_handles_unresolved_track_gracefully(self):
        records = [
            TrackRecord(
                Path(f"/m/artA/t{i}.mp3"),
                "artA",
                f"t{i}",
                f"https://soundcloud.com/a/t{i}",
            )
            for i in range(4)
        ]
        client = MagicMock()

        def resolve_track(url):
            if url.endswith("t0"):
                return None
            return SCTrack(int(url[-1]), url, "artA", url[-2:], "", [])

        client.resolve_track.side_effect = resolve_track
        client.fetch_station.return_value = [
            SCTrack(50, "https://soundcloud.com/x/50", "x", "50", "", []),
        ]
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=4,
            consistency_threshold=0.6,
        )
        self.assertIn("artA", res.consistent_artists)
        self.assertEqual(client.fetch_station.call_count, 2)
        self.assertNotIn(0, res.local_by_id)

    def test_reuses_station_for_duplicate_sc_id(self):
        records = [
            TrackRecord(
                Path("/m/artA/t0.mp3"),
                "artA",
                "t0",
                "https://soundcloud.com/a/same",
            ),
            TrackRecord(
                Path("/m/artA/t1.mp3"),
                "artA",
                "t1",
                "https://soundcloud.com/a/same",
            ),
        ]
        client = MagicMock()
        client.resolve_track.return_value = SCTrack(
            77, "https://soundcloud.com/a/same", "artA", "same", "", []
        )
        client.fetch_station.return_value = [
            SCTrack(88, "https://soundcloud.com/x/88", "x", "88", "", [])
        ]
        res = crawl_library(records, client, initial_per_artist=2, max_per_artist=2)
        self.assertEqual(client.fetch_station.call_count, 1)
        self.assertEqual(res.stations, {77: [88]})

    def test_crawl_unsorted_prunes_tracks_with_2plus_reverse_hits(self):
        r1 = TrackRecord(Path("/m/a/1.mp3"), "a", "1", "https://soundcloud.com/a/1")
        r2 = TrackRecord(Path("/m/b/2.mp3"), "b", "2", "https://soundcloud.com/b/2")
        r3 = TrackRecord(Path("/m/c/3.mp3"), "c", "3", "https://soundcloud.com/c/3")
        crawl = CrawlResult(
            local_by_id={},
            stations={
                99: [99, 2],
            },
            track_meta={
                2: SCTrack(2, "https://soundcloud.com/b/2", "b", "2", "dnb", []),
            },
            consistent_artists=set(),
        )
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            1 if u.endswith("/1") else 3, u, "x", "t", "dnb", []
        )
        client.fetch_station.side_effect = lambda sid: (
            [SCTrack(2, "https://soundcloud.com/b/2", "b", "2", "dnb", [])]
            if sid == 1
            else [SCTrack(50, "https://soundcloud.com/z/50", "z", "50", "dnb", [])]
        )
        crawl_unsorted([r1, r2, r3], [r1.path, r2.path, r3.path], crawl, client)
        self.assertIn(1, crawl.stations)
        self.assertIn(3, crawl.stations)
        self.assertNotIn(2, crawl.stations)

    def test_crawl_library_loads_extra_cached_stations_beyond_max_per_artist(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.sqlite"
            client = SoundCloudClient(db, offline=False, min_delay=0.0)
            client._client_id = "cid"
            records = [
                TrackRecord(Path(f"/m/artA/t{i}.mp3"), "artA", f"t{i}", f"https://soundcloud.com/a/t{i}")
                for i in range(4)
            ]
            conn = client._connect()
            try:
                for i in range(4):
                    payload = json.dumps({
                        "id": 100 + i,
                        "permalink_url": f"https://soundcloud.com/a/t{i}",
                        "user": {"username": "artA"},
                        "title": f"t{i}",
                        "genre": "dnb",
                        "tag_list": "",
                    })
                    conn.execute(
                        "INSERT INTO resolved_tracks (url, sc_id, json_payload, missing) VALUES (?, ?, ?, 0)",
                        (f"https://soundcloud.com/a/t{i}", 100 + i, payload),
                    )
                    conn.execute(
                        "INSERT INTO track_meta (sc_id, json_payload) VALUES (?, ?)",
                        (100 + i, payload),
                    )
                    conn.execute(
                        "INSERT INTO stations (sc_id, track_ids_json) VALUES (?, ?)",
                        (100 + i, json.dumps([100 + i])),
                    )
                conn.commit()
            finally:
                conn.close()

            offline_client = SoundCloudClient(db, offline=True, min_delay=0.0)
            res = crawl_library(records, offline_client, initial_per_artist=1, max_per_artist=2)
            self.assertEqual(set(res.stations.keys()), {100, 101, 102, 103})

    def test_crawl_library_does_not_early_stop_on_conflicting_tags(self):
        records = [
            TrackRecord(
                Path(f"/m/artA/t{i}.mp3"),
                "artA",
                f"t{i}",
                f"https://soundcloud.com/a/t{i}",
            )
            for i in range(4)
        ]
        genres = {"t0": "ambient", "t3": "breakcore", "t1": "ambient", "t2": "breakcore"}
        client = MagicMock()
        client.resolve_track.side_effect = lambda u: SCTrack(
            int(u[-1]), u, "artA", u[-2:], genres[u[-2:]], []
        )
        client.fetch_station.return_value = [
            SCTrack(10, "https://soundcloud.com/x/10", "x", "10", "", []),
            SCTrack(11, "https://soundcloud.com/x/11", "x", "11", "", []),
        ]
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=4,
            consistency_threshold=0.6,
        )
        self.assertNotIn("artA", res.consistent_artists)
        self.assertEqual(client.fetch_station.call_count, 4)

    def test_crawl_unsorted_skips_persistent_http_error_and_continues(self):
        import urllib.error
        from sc_sort.crawler import crawl_unsorted

        r1 = TrackRecord(Path("/m/a1/1.mp3"), "a1", "1", "https://soundcloud.com/a1/1")
        r2 = TrackRecord(Path("/m/a2/2.mp3"), "a2", "2", "https://soundcloud.com/a2/2")
        client = MagicMock()

        def resolve_side_effect(url: str):
            if url.endswith("/1"):
                raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
            return SCTrack(2, url, "a2", "2", "breakcore", [])

        client.resolve_track.side_effect = resolve_side_effect
        client.fetch_station.return_value = [
            SCTrack(2, "https://soundcloud.com/a2/2", "a2", "2", "breakcore", []),
            SCTrack(20, "https://soundcloud.com/x/20", "x", "20", "breakcore", []),
        ]
        crawl = CrawlResult({}, {}, {}, set())
        res = crawl_unsorted([r1, r2], [r1.path, r2.path], crawl, client)
        self.assertNotIn(1, res.stations)
        self.assertIn(2, res.stations)

    def test_crawl_library_crawl_all_fetches_every_track_beyond_cap(self):
        import urllib.error
        from sc_sort.cli import _build_parser

        args = _build_parser().parse_args(["--crawl-all"])
        self.assertTrue(args.crawl_all)

        records = [
            TrackRecord(
                Path(f"/m/artA/t{i}.mp3"),
                "artA",
                f"t{i}",
                f"https://soundcloud.com/a/t{i}",
            )
            for i in range(12)
        ]
        client = MagicMock()

        def resolve_side_effect(url: str):
            idx = int(url.rsplit("/t", 1)[1])
            if idx == 5:
                raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
            return SCTrack(idx, url, "artA", f"t{idx}", "trashwave", [])

        client.resolve_track.side_effect = resolve_side_effect
        client.fetch_station.return_value = [
            SCTrack(100, "https://soundcloud.com/x/100", "x", "100", "trashwave", []),
        ]
        res = crawl_library(
            records,
            client,
            initial_per_artist=2,
            max_per_artist=8,
            consistency_threshold=0.6,
            crawl_all=True,
        )
        self.assertEqual(len(res.stations), 11)
        self.assertEqual(client.fetch_station.call_count, 11)


if __name__ == "__main__":
    unittest.main()
