from collections import Counter
import math
import unittest
from pathlib import Path

from sc_sort.cluster import (
    PlaylistPlan,
    _build_idf_graph,
    _build_tag_sets,
    _louvain,
    _score_track_clusters,
    build_playlists,
    sanitize_genre_name,
)
from sc_sort.crawler import CrawlResult
from sc_sort.indexer import TrackRecord
from sc_sort.soundcloud import SCTrack


class TestCluster(unittest.TestCase):
    def test_sanitize_genre_name(self):
        self.assertEqual(
            sanitize_genre_name("Drum & Bass / Jungle"), "drum-and-bass-jungle"
        )
        self.assertEqual(sanitize_genre_name("   "), "genre")
        self.assertEqual(sanitize_genre_name("!!!---"), "genre")
        self.assertEqual(sanitize_genre_name("Lo-Fi Hip Hop"), "lo-fi-hip-hop")
        self.assertEqual(sanitize_genre_name("Música Electrónica"), "musica-electronica")

    def test_separates_clusters_and_rejects_isolated_outlier(self):
        recs = [
            TrackRecord(Path("/m/a1/1.mp3"), "a1", "1", "u1"),
            TrackRecord(Path("/m/a2/2.mp3"), "a2", "2", "u2"),
            TrackRecord(Path("/m/b1/3.mp3"), "b1", "3", "u3"),
            TrackRecord(Path("/m/b2/4.mp3"), "b2", "4", "u4"),
            TrackRecord(Path("/m/weird/5.mp3"), "weird", "5", "u5"),
        ]
        meta = {
            1: SCTrack(1, "u1", "a1", "1", "dnb", []),
            2: SCTrack(2, "u2", "a2", "2", "dnb", []),
            3: SCTrack(3, "u3", "b1", "3", "phonk", []),
            4: SCTrack(4, "u4", "b2", "4", "phonk", []),
            5: SCTrack(5, "u5", "weird", "5", "noise", []),
        }
        stations = {
            1: [1, 2, 100],
            2: [1, 2, 100],
            3: [3, 4, 200],
            4: [3, 4, 200],
            5: [5, 999],
        }
        crawl = CrawlResult(
            {1: recs[0], 2: recs[1], 3: recs[2], 4: recs[3], 5: recs[4]},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=5, confidence=0.2)
        self.assertIsInstance(plan, PlaylistPlan)
        self.assertIn(Path("/m/weird/5.mp3"), plan.unsorted)
        self.assertIn("dnb", plan.playlists)
        self.assertIn("phonk", plan.playlists)
        self.assertEqual(
            set(plan.playlists["dnb"]),
            {Path("/m/a1/1.mp3"), Path("/m/a2/2.mp3")},
        )
        self.assertEqual(
            set(plan.playlists["phonk"]),
            {Path("/m/b1/3.mp3"), Path("/m/b2/4.mp3")},
        )

    def test_idf_prevents_ultra_common_track_from_gluing_genres(self):
        recs = [
            TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}")
            for i in range(1, 5)
        ] + [
            TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"u{i}")
            for i in range(5, 9)
        ]
        meta = {
            i: SCTrack(i, f"u{i}", f"a{i}", str(i), "techno", [])
            for i in range(1, 5)
        } | {
            i: SCTrack(i, f"u{i}", f"b{i}", str(i), "ambient", [])
            for i in range(5, 9)
        }
        stations = {
            1: [101, 102, 103, 9999],
            2: [101, 102, 103, 9999],
            3: [101, 102, 103, 9999],
            4: [101, 102, 103, 9999],
            5: [201, 202, 203, 9999],
            6: [201, 202, 203, 9999],
            7: [201, 202, 203, 9999],
            8: [201, 202, 203, 9999],
        }
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 9)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=5, confidence=0.25)
        self.assertIn("techno", plan.playlists)
        self.assertIn("ambient", plan.playlists)
        self.assertEqual(len(plan.playlists["techno"]), 4)
        self.assertEqual(len(plan.playlists["ambient"]), 4)
        self.assertEqual(plan.unsorted, [])

    def test_bridge_track_joins_both_and_weak_outlier_rejected(self):
        recs = [
            TrackRecord(Path("/m/d1/1.mp3"), "d1", "1", "u1"),
            TrackRecord(Path("/m/d2/2.mp3"), "d2", "2", "u2"),
            TrackRecord(Path("/m/d3/3.mp3"), "d3", "3", "u3"),
            TrackRecord(Path("/m/p1/4.mp3"), "p1", "4", "u4"),
            TrackRecord(Path("/m/p2/5.mp3"), "p2", "5", "u5"),
            TrackRecord(Path("/m/p3/6.mp3"), "p3", "6", "u6"),
            TrackRecord(Path("/m/br/7.mp3"), "br", "7", "u7"),
            TrackRecord(Path("/m/out/8.mp3"), "out", "8", "u8"),
        ]
        meta = {
            1: SCTrack(1, "u1", "d1", "1", "dnb", []),
            2: SCTrack(2, "u2", "d2", "2", "dnb", []),
            3: SCTrack(3, "u3", "d3", "3", "dnb", []),
            4: SCTrack(4, "u4", "p1", "4", "phonk", []),
            5: SCTrack(5, "u5", "p2", "5", "phonk", []),
            6: SCTrack(6, "u6", "p3", "6", "phonk", []),
            7: SCTrack(7, "u7", "br", "7", "hybrid", []),
            8: SCTrack(8, "u8", "out", "8", "random", []),
        }
        stations = {
            1: [101, 102, 103, 104],
            2: [101, 102, 103, 104],
            3: [101, 102, 103, 104],
            4: [201, 202, 203, 204],
            5: [201, 202, 203, 204],
            6: [201, 202, 203, 204],
            7: [101, 102, 201, 202],
            8: [101, 801, 802, 803, 804, 805, 806, 807, 808, 809],
        }
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 9)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/br/7.mp3"), plan.playlists["dnb"])
        self.assertIn(Path("/m/br/7.mp3"), plan.playlists["phonk"])
        self.assertNotIn(Path("/m/br/7.mp3"), plan.unsorted)
        self.assertEqual(plan.unsorted, [Path("/m/out/8.mp3")])

    def test_consistent_artist_propagation_and_missing_url(self):
        recs = [
            TrackRecord(Path("/m/artA/1.mp3"), "artA", "1", "https://soundcloud.com/a/1"),
            TrackRecord(Path("/m/artA/2.mp3"), "artA", "2", "https://soundcloud.com/a/2"),
            TrackRecord(Path("/m/artA/3.mp3"), "artA", "3", "https://soundcloud.com/a/3"),
            TrackRecord(Path("/m/artA/4.mp3"), "artA", "4", None),
            TrackRecord(Path("/m/artB/5.mp3"), "artB", "5", "https://soundcloud.com/b/5"),
            TrackRecord(Path("/m/artB/6.mp3"), "artB", "6", "https://soundcloud.com/b/6"),
            TrackRecord(Path("/m/artC/7.mp3"), "artC", "7", "https://soundcloud.com/c/7"),
        ]
        meta = {
            1: SCTrack(1, "https://soundcloud.com/a/1", "artA", "1", "house", []),
            2: SCTrack(2, "https://soundcloud.com/a/2", "artA", "2", "house", []),
            5: SCTrack(5, "https://soundcloud.com/b/5", "artB", "5", "trance", []),
            6: SCTrack(6, "https://soundcloud.com/b/6", "artB", "6", "trance", []),
        }
        stations = {
            1: [1, 2, 100],
            2: [1, 2, 100],
            5: [5, 6, 200],
            6: [5, 6, 200],
        }
        crawl = CrawlResult(
            {1: recs[0], 2: recs[1], 5: recs[4], 6: recs[5]},
            stations,
            meta,
            {"artA"},
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertEqual(
            set(plan.playlists["house"]),
            {
                Path("/m/artA/1.mp3"),
                Path("/m/artA/2.mp3"),
                Path("/m/artA/3.mp3"),
            },
        )
        self.assertEqual(
            set(plan.playlists["trance"]),
            {Path("/m/artB/5.mp3"), Path("/m/artB/6.mp3")},
        )
        self.assertEqual(
            set(plan.unsorted),
            {Path("/m/artA/4.mp3"), Path("/m/artC/7.mp3")},
        )

    def test_genre_name_deduplication_and_tag_fallback(self):
        recs = [
            TrackRecord(Path(f"/m/c1/{i}.mp3"), f"c1_{i}", str(i), f"u{i}")
            for i in range(1, 4)
        ] + [
            TrackRecord(Path(f"/m/c2/{i}.mp3"), f"c2_{i}", str(i), f"u{i}")
            for i in range(4, 7)
        ] + [
            TrackRecord(Path(f"/m/c3/{i}.mp3"), f"c3_{i}", str(i), f"u{i}")
            for i in range(7, 10)
        ]
        meta = {
            1: SCTrack(1, "u1", "c1_1", "1", "Techno", []),
            2: SCTrack(2, "u2", "c1_2", "2", "techno", []),
            3: SCTrack(3, "u3", "c1_3", "3", "Techno", []),
            4: SCTrack(4, "u4", "c2_4", "4", "", ["TECHNO", "dark"]),
            5: SCTrack(5, "u5", "c2_5", "5", "", ["techno"]),
            6: SCTrack(6, "u6", "c2_6", "6", "", ["techno"]),
            7: SCTrack(7, "u7", "c3_7", "7", "", []),
            8: SCTrack(8, "u8", "c3_8", "8", "", []),
            9: SCTrack(9, "u9", "c3_9", "9", "", []),
            300: SCTrack(300, "u300", "ext", "300", "Breakbeat", []),
        }
        stations = {
            1: [101, 102],
            2: [101, 102],
            3: [101, 102],
            4: [201, 202],
            5: [201, 202],
            6: [201, 202],
            7: [300, 301],
            8: [300, 301],
            9: [300, 301],
        }
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 10)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=5, confidence=0.25)
        self.assertIn("techno", plan.playlists)
        self.assertIn("techno-2", plan.playlists)
        self.assertIn("breakbeat", plan.playlists)

    def test_resolution_sweep_splits_and_caps_clusters(self):
        recs = [
            TrackRecord(Path(f"/m/g{i}/{i}.mp3"), f"g{i}", str(i), f"u{i}")
            for i in range(1, 13)
        ]
        meta = {}
        for i in range(1, 5):
            meta[i] = SCTrack(i, f"u{i}", f"g{i}", str(i), "deep-house", [])
        for i in range(5, 9):
            meta[i] = SCTrack(i, f"u{i}", f"g{i}", str(i), "tech-house", [])
        for i in range(9, 13):
            meta[i] = SCTrack(i, f"u{i}", f"g{i}", str(i), "acid", [])

        stations = {}
        for i in range(1, 5):
            stations[i] = [100 + j for j in range(1, 9)] + ([500] if i == 1 else [])
        for i in range(5, 9):
            stations[i] = [200 + j for j in range(1, 9)] + ([500] if i == 5 else [])
        for i in range(9, 13):
            stations[i] = [300 + j for j in range(1, 9)]

        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 13)},
            stations,
            meta,
            set(),
        )
        plan_split = build_playlists(
            recs, crawl, min_clusters=3, max_clusters=5, confidence=0.25
        )
        self.assertGreaterEqual(len(plan_split.playlists), 3)
        self.assertLessEqual(len(plan_split.playlists), 5)

        plan_cap = build_playlists(
            recs, crawl, min_clusters=1, max_clusters=2, confidence=0.25
        )
        self.assertLessEqual(len(plan_cap.playlists), 2)
        self.assertGreaterEqual(len(plan_cap.playlists), 1)

    def test_resolution_sweep_merges_and_splits_linked_subclusters(self):
        recs = [
            TrackRecord(Path(f"/m/s{i}/{i}.mp3"), f"s{i}", str(i), f"u{i}")
            for i in range(1, 17)
        ]
        meta = {
            i: SCTrack(
                i,
                f"u{i}",
                f"s{i}",
                str(i),
                ["deep", "tech", "acid", "dub"][(i - 1) // 4],
                [],
            )
            for i in range(1, 17)
        }
        stations = {}
        for g in range(4):
            base = (g + 1) * 100
            pair_bridge = 900 + (g // 2)
            for k in range(4):
                tid = g * 4 + k + 1
                stations[tid] = [base + j for j in range(1, 6)] + [pair_bridge]
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 17)},
            stations,
            meta,
            set(),
        )
        plan_four = build_playlists(
            recs, crawl, min_clusters=4, max_clusters=6, confidence=0.25
        )
        self.assertEqual(len(plan_four.playlists), 4)
        plan_two = build_playlists(
            recs, crawl, min_clusters=1, max_clusters=2, confidence=0.25
        )
        self.assertEqual(len(plan_two.playlists), 2)

    def test_empty_records_and_all_unlinked_records(self):
        empty_crawl = CrawlResult({}, {}, {}, set())
        self.assertEqual(
            build_playlists([], empty_crawl),
            PlaylistPlan(playlists={}, unsorted=[]),
        )
        recs = [
            TrackRecord(Path("/m/a/1.mp3"), "a", "1", None),
            TrackRecord(Path("/m/b/2.mp3"), "b", "2", "https://soundcloud.com/b/2"),
        ]
        plan = build_playlists(recs, empty_crawl)
        self.assertEqual(plan.playlists, {})
        self.assertEqual(plan.unsorted, [Path("/m/a/1.mp3"), Path("/m/b/2.mp3")])

    def test_unclustered_track_leave_one_out_does_not_inflate_score(self):
        station_sets = {
            1: {1, 2, 100},
            2: {1, 2, 100},
            99: {99, 100},
        }
        idf = {1: 1.0, 2: 1.0, 99: 1.0, 100: 1.0}
        cluster_ids = [{1, 2}]
        cluster_tf = [Counter({1: 2, 2: 2, 100: 2})]
        total_tf = Counter({1: 2, 2: 2, 100: 2})
        clustered_sids = {1, 2}

        scores = _score_track_clusters(
            station_sets[99],
            99,
            station_sets,
            idf,
            cluster_ids,
            cluster_tf,
            total_tf,
            clustered_sids,
        )
        self.assertAlmostEqual(scores[0], 0.5)

    def test_select_clusters_scales_min_cluster_size_for_large_library(self):
        recs: list[TrackRecord] = []
        url_to_record: dict[int, TrackRecord] = {}
        for i in range(299):
            sid = 1 if i < 150 else 2
            rec = TrackRecord(Path(f"/m/a/{i}.mp3"), f"a{i}", str(i), f"u{sid}")
            recs.append(rec)
            url_to_record.setdefault(sid, rec)
        for i in range(299):
            sid = 3 if i < 150 else 4
            rec = TrackRecord(Path(f"/m/b/{i}.mp3"), f"b{i}", str(i), f"u{sid}")
            recs.append(rec)
            url_to_record.setdefault(sid, rec)
        for i in range(2):
            sid = 5 + i
            rec = TrackRecord(Path(f"/m/n/{i}.mp3"), f"n{i}", str(i), f"u{sid}")
            recs.append(rec)
            url_to_record[sid] = rec

        meta = {
            1: SCTrack(1, "u1", "a1", "1", "dnb", []),
            2: SCTrack(2, "u2", "a2", "2", "dnb", []),
            3: SCTrack(3, "u3", "b1", "3", "techno", []),
            4: SCTrack(4, "u4", "b2", "4", "techno", []),
            5: SCTrack(5, "u5", "n1", "5", "noise", []),
            6: SCTrack(6, "u6", "n2", "6", "noise", []),
        }
        stations = {
            1: [1, 2, 100, 101],
            2: [1, 2, 100, 101],
            3: [3, 4, 200, 201],
            4: [3, 4, 200, 201],
            5: [5, 6, 300],
            6: [5, 6, 300],
        }
        crawl = CrawlResult(url_to_record, stations, meta, set())
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=5, confidence=0.25)
        self.assertEqual(set(plan.playlists.keys()), {"dnb", "techno", "noise"})
        self.assertEqual(plan.unsorted, [])

    def test_post_cluster_artist_propagation_respects_purity(self):
        recs = [
            TrackRecord(Path(f"/m/pure/{i}.mp3"), "pure", str(i), f"u{i}")
            for i in range(1, 7)
        ] + [
            TrackRecord(Path(f"/m/split/{i}.mp3"), "split", str(i), f"u{i}")
            for i in range(10, 16)
        ] + [
            TrackRecord(Path("/m/other/20.mp3"), "other", "20", "u20"),
            TrackRecord(Path("/m/other/21.mp3"), "other", "21", "u21"),
        ]
        meta = {
            i: SCTrack(i, f"u{i}", "pure", str(i), "dnb", [])
            for i in range(1, 6)
        } | {
            10: SCTrack(10, "u10", "split", "10", "dnb", []),
            11: SCTrack(11, "u11", "split", "11", "dnb", []),
            12: SCTrack(12, "u12", "split", "12", "dnb", []),
            13: SCTrack(13, "u13", "split", "13", "dnb", []),
            14: SCTrack(14, "u14", "split", "14", "phonk", []),
            20: SCTrack(20, "u20", "other", "20", "phonk", []),
            21: SCTrack(21, "u21", "other", "21", "phonk", []),
        }
        stations = {
            i: [1, 2, 3, 4, 5, 100]
            for i in range(1, 6)
        } | {
            10: [1, 2, 3, 10],
            11: [1, 2, 3, 11],
            12: [1, 2, 3, 12],
            13: [1, 2, 3, 13],
            14: [14, 20, 21],
            20: [20, 21, 200],
            21: [20, 21, 201],
        }
        crawl_recs = {i: recs[i - 1] for i in range(1, 6)}
        crawl_recs.update({10 + idx: recs[6 + idx] for idx in range(5)})
        crawl_recs[20] = recs[12]
        crawl_recs[21] = recs[13]
        crawl = CrawlResult(
            crawl_recs,
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/pure/6.mp3"), plan.playlists["dnb"])
        self.assertIn(Path("/m/split/15.mp3"), plan.unsorted)

    def test_reverse_station_scoring_places_unsampled_track_with_2plus_hits(self):
        recs = [
            TrackRecord(Path("/m/a/1.mp3"), "a", "1", "https://soundcloud.com/a/1"),
            TrackRecord(Path("/m/a/2.mp3"), "a", "2", "https://soundcloud.com/a/2"),
            TrackRecord(Path("/m/b/3.mp3"), "b", "3", "https://soundcloud.com/b/3"),
            TrackRecord(Path("/m/b/4.mp3"), "b", "4", "https://soundcloud.com/b/4"),
            TrackRecord(Path("/m/split/9.mp3"), "split", "9", "https://soundcloud.com/split/9"),
        ]
        meta = {
            1: SCTrack(1, "https://soundcloud.com/a/1", "a", "1", "dnb", []),
            2: SCTrack(2, "https://soundcloud.com/a/2", "a", "2", "dnb", []),
            3: SCTrack(3, "https://soundcloud.com/b/3", "b", "3", "phonk", []),
            4: SCTrack(4, "https://soundcloud.com/b/4", "b", "4", "phonk", []),
            9: SCTrack(9, "https://soundcloud.com/split/9", "split", "9", "dnb", []),
        }
        stations = {
            1: [1, 2, 9, 100],
            2: [1, 2, 9, 101],
            3: [3, 4, 200],
            4: [3, 4, 201],
        }
        crawl = CrawlResult(
            {1: recs[0], 2: recs[1], 3: recs[2], 4: recs[3]},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/split/9.mp3"), plan.playlists["dnb"])
        self.assertNotIn(Path("/m/split/9.mp3"), plan.unsorted)

    def test_specific_subgenre_tag_beats_generic_electronic_umbrella(self):
        recs = [
            TrackRecord(Path("/m/a/1.mp3"), "a", "1", "u1"),
            TrackRecord(Path("/m/a/2.mp3"), "a", "2", "u2"),
            TrackRecord(Path("/m/b/3.mp3"), "b", "3", "u3"),
            TrackRecord(Path("/m/b/4.mp3"), "b", "4", "u4"),
        ]
        meta = {
            1: SCTrack(1, "u1", "a", "1", "Electronic", ["trashwave"]),
            2: SCTrack(2, "u2", "a", "2", "Electronic", ["trashwave"]),
            3: SCTrack(3, "u3", "b", "3", "Electronic", ["jumpstyle"]),
            4: SCTrack(4, "u4", "b", "4", "Electronic", ["jumpstyle"]),
        }
        stations = {
            1: [1, 2, 100],
            2: [1, 2, 101],
            3: [3, 4, 200],
            4: [3, 4, 201],
        }
        crawl = CrawlResult(
            {1: recs[0], 2: recs[1], 3: recs[2], 4: recs[3]},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn("trashwave", plan.playlists)
        self.assertIn("jumpstyle", plan.playlists)
        self.assertNotIn("electronic", plan.playlists)

    def test_split_above_subclusters_oversized_cluster(self):
        recs = [
            TrackRecord(Path(f"/m/a/{i}.mp3"), "a", str(i), f"u{i}")
            for i in range(6)
        ]
        meta = {
            0: SCTrack(0, "u0", "a", "0", "hardstyle", []),
            1: SCTrack(1, "u1", "a", "1", "hardstyle", []),
            2: SCTrack(2, "u2", "a", "2", "hardstyle", []),
            3: SCTrack(3, "u3", "a", "3", "breakcore", []),
            4: SCTrack(4, "u4", "a", "4", "breakcore", []),
            5: SCTrack(5, "u5", "a", "5", "breakcore", []),
        }
        stations = {
            0: [0, 1, 2, 3],
            1: [0, 1, 2],
            2: [0, 1, 2],
            3: [3, 4, 5, 0],
            4: [3, 4, 5],
            5: [3, 4, 5],
        }
        crawl = CrawlResult(
            {i: recs[i] for i in range(6)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=1,
            max_clusters=0,
            confidence=0.25,
            split_above=4,
        )
        self.assertIn("hardstyle", plan.playlists)
        self.assertIn("breakcore", plan.playlists)

    def test_graph_per_artist_caps_graph_nodes_while_scoring_all_stations(self):
        recs = [
            TrackRecord(Path(f"/m/a/{i}.mp3"), "a", str(i), f"u{i}")
            for i in range(4)
        ] + [
            TrackRecord(Path(f"/m/b/{i}.mp3"), "b", str(i), f"u{4 + i}")
            for i in range(2)
        ]
        meta = {
            i: SCTrack(i, f"u{i}", "a" if i < 4 else "b", str(i), "dnb" if i < 4 else "phonk", [])
            for i in range(6)
        }
        stations = {
            0: [0, 1, 2, 3],
            1: [0, 1, 2, 3],
            2: [0, 1, 2, 3],
            3: [0, 1, 2, 3],
            4: [4, 5],
            5: [4, 5],
        }
        crawl = CrawlResult(
            {i: recs[i] for i in range(6)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=4,
            confidence=0.25,
            graph_per_artist=2,
        )
        self.assertEqual(len(plan.playlists["dnb"]), 4)
        self.assertEqual(len(plan.playlists["phonk"]), 2)
        self.assertEqual(plan.unsorted, [])

    def test_cluster_naming_excludes_artist_usernames(self):
        recs = [
            TrackRecord(Path(f"/m/x/{i}.mp3"), "XelisHurt", str(i), f"u{i}")
            for i in range(1, 4)
        ] + [
            TrackRecord(Path(f"/m/y/{i}.mp3"), "OtherArtist", str(i), f"u{i}")
            for i in range(4, 7)
        ]
        meta = {
            1: SCTrack(1, "u1", "XelisHurt", "1", "xelishurt", ["necrotrap"]),
            2: SCTrack(2, "u2", "XelisHurt", "2", "xelishurt", ["necrotrap"]),
            3: SCTrack(3, "u3", "XelisHurt", "3", "xelishurt", ["necrotrap"]),
            4: SCTrack(4, "u4", "OtherArtist", "4", "phonk", []),
            5: SCTrack(5, "u5", "OtherArtist", "5", "phonk", []),
            6: SCTrack(6, "u6", "OtherArtist", "6", "phonk", []),
        }
        stations = {
            1: [101, 102],
            2: [101, 102],
            3: [101, 102],
            4: [201, 202],
            5: [201, 202],
            6: [201, 202],
        }
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 7)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn("necrotrap", plan.playlists)
        self.assertNotIn("xelishurt", plan.playlists)

    def test_pre_scoring_merge_reunites_split_genre_shards(self):
        recs = [
            TrackRecord(Path(f"/m/a/{i}.mp3"), f"a{i}", str(i), f"u{i}")
            for i in range(1, 7)
        ] + [
            TrackRecord(Path(f"/m/b/{i}.mp3"), f"b{i}", str(i), f"u{i}")
            for i in range(7, 13)
        ] + [
            TrackRecord(Path("/m/u/99.mp3"), "u99", "99", "u99"),
        ]
        meta = {
            i: SCTrack(i, f"u{i}", f"a{i}", str(i), "Electronic", ["trashwave"])
            for i in range(1, 7)
        }
        for i in range(7, 13):
            meta[i] = SCTrack(i, f"u{i}", f"b{i}", str(i), "breakcore", ["breakcore"])
        meta[99] = SCTrack(99, "u99", "u99", "99", "Electronic", ["trashwave"])
        stations = {
            1: [1, 2, 3, 101, 102, 103, 104, 105, 99, 500],
            2: [1, 2, 3, 101, 102, 103, 104, 105],
            3: [1, 2, 3, 101, 102, 103, 104, 105],
            4: [4, 5, 6, 101, 102, 103, 104, 105, 99, 500],
            5: [4, 5, 6, 101, 102, 103, 104, 105],
            6: [4, 5, 6, 101, 102, 103, 104, 105],
            **{i: list(range(7, 13)) + [201, 202, 203] for i in range(7, 13)},
        }
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 13)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=4,
            confidence=0.6,
            split_above=4,
        )
        self.assertEqual(set(plan.playlists.keys()), {"trashwave", "breakcore"})
        self.assertIn(Path("/m/u/99.mp3"), plan.playlists["trashwave"])
        self.assertEqual(plan.unsorted, [])

    def test_pre_scoring_merge_keeps_distinct_genres_separate(self):
        recs = [
            TrackRecord(Path(f"/m/a/{i}.mp3"), f"a{i}", str(i), f"u{i}")
            for i in range(1, 4)
        ] + [
            TrackRecord(Path(f"/m/b/{i}.mp3"), f"b{i}", str(i), f"u{i}")
            for i in range(4, 7)
        ]
        meta = {
            1: SCTrack(1, "u1", "a1", "1", "breakcore", ["glitch"]),
            2: SCTrack(2, "u2", "a2", "2", "breakcore", ["glitch"]),
            3: SCTrack(3, "u3", "a3", "3", "breakcore", ["glitch"]),
            4: SCTrack(4, "u4", "b4", "4", "ambient", ["drone"]),
            5: SCTrack(5, "u5", "b5", "5", "ambient", ["drone"]),
            6: SCTrack(6, "u6", "b6", "6", "ambient", ["drone"]),
        }
        stations = {
            1: [101, 102, 103, 104, 500],
            2: [101, 102, 103, 104],
            3: [101, 102, 103, 104],
            4: [201, 202, 203, 204, 500],
            5: [201, 202, 203, 204],
            6: [201, 202, 203, 204],
        }
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 7)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=4,
            confidence=0.25,
        )
        self.assertIn("breakcore", plan.playlists)
        self.assertIn("ambient", plan.playlists)
        self.assertEqual(len(plan.playlists), 2)

    def test_tier3_tag_first_overrides_artist_majority(self):
        recs = [
            TrackRecord(Path(f"/m/brk/{i}.mp3"), "brk", str(i), f"u{i}")
            for i in range(1, 7)
        ] + [
            TrackRecord(Path(f"/m/amb/{i}.mp3"), "amb", str(i), f"u{i}")
            for i in range(10, 13)
        ]
        meta = {
            i: SCTrack(i, f"u{i}", "brk", str(i), "breakcore", [])
            for i in range(1, 6)
        } | {
            6: SCTrack(6, "u6", "brk", "6", "ambient", []),
            10: SCTrack(10, "u10", "amb", "10", "ambient", []),
            11: SCTrack(11, "u11", "amb", "11", "ambient", []),
            12: SCTrack(12, "u12", "amb", "12", "ambient", []),
        }
        stations = {
            i: [1, 2, 3, 4, 5, 100]
            for i in range(1, 6)
        } | {
            10: [10, 11, 12, 200],
            11: [10, 11, 12, 200],
            12: [10, 11, 12, 200],
        }
        crawl_recs = {i: recs[i - 1] for i in range(1, 6)}
        crawl_recs.update({10 + idx: recs[6 + idx] for idx in range(3)})
        crawl = CrawlResult(crawl_recs, stations, meta, set())
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/brk/6.mp3"), plan.playlists["ambient"])
        self.assertNotIn(Path("/m/brk/6.mp3"), plan.playlists["breakcore"])

    def test_tier3_conflicting_tag_goes_to_unsorted(self):
        recs = [
            TrackRecord(Path(f"/m/brk/{i}.mp3"), "brk", str(i), f"u{i}")
            for i in range(1, 7)
        ] + [
            TrackRecord(Path(f"/m/amb/{i}.mp3"), "amb", str(i), f"u{i}")
            for i in range(10, 13)
        ]
        meta = {
            i: SCTrack(i, f"u{i}", "brk", str(i), "breakcore", [])
            for i in range(1, 6)
        } | {
            6: SCTrack(6, "u6", "brk", "6", "metal", []),
            10: SCTrack(10, "u10", "amb", "10", "ambient", []),
            11: SCTrack(11, "u11", "amb", "11", "ambient", []),
            12: SCTrack(12, "u12", "amb", "12", "ambient", []),
        }
        stations = {
            i: [1, 2, 3, 4, 5, 100]
            for i in range(1, 6)
        } | {
            10: [10, 11, 12, 200],
            11: [10, 11, 12, 200],
            12: [10, 11, 12, 200],
        }
        crawl_recs = {i: recs[i - 1] for i in range(1, 6)}
        crawl_recs.update({10 + idx: recs[6 + idx] for idx in range(3)})
        crawl = CrawlResult(crawl_recs, stations, meta, set())
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/brk/6.mp3"), plan.unsorted)
        self.assertNotIn(Path("/m/brk/6.mp3"), plan.playlists["breakcore"])

    def test_consistent_artist_conflicting_tag_goes_to_unsorted(self):
        recs = [
            TrackRecord(Path("/m/artA/1.mp3"), "artA", "1", "u1"),
            TrackRecord(Path("/m/artA/2.mp3"), "artA", "2", "u2"),
            TrackRecord(Path("/m/artA/3.mp3"), "artA", "3", "u3"),
            TrackRecord(Path("/m/artB/4.mp3"), "artB", "4", "u4"),
            TrackRecord(Path("/m/artB/5.mp3"), "artB", "5", "u5"),
        ]
        meta = {
            1: SCTrack(1, "u1", "artA", "1", "house", []),
            2: SCTrack(2, "u2", "artA", "2", "house", []),
            3: SCTrack(3, "u3", "artA", "3", "metal", []),
            4: SCTrack(4, "u4", "artB", "4", "trance", []),
            5: SCTrack(5, "u5", "artB", "5", "trance", []),
        }
        stations = {
            1: [1, 2, 100],
            2: [1, 2, 100],
            4: [4, 5, 200],
            5: [4, 5, 200],
        }
        crawl = CrawlResult(
            {1: recs[0], 2: recs[1], 4: recs[3], 5: recs[4]},
            stations,
            meta,
            {"artA"},
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/artA/3.mp3"), plan.unsorted)
        self.assertNotIn(Path("/m/artA/3.mp3"), plan.playlists["house"])

    def test_artist_with_consistent_stations_propagates_despite_meme_tag(self):
        recs = [
            TrackRecord(Path("/m/mixed/1.mp3"), "mixed", "1", "u1"),
            TrackRecord(Path("/m/mixed/2.mp3"), "mixed", "2", "u2"),
            TrackRecord(Path("/m/mixed/3.mp3"), "mixed", "3", "u3"),
            TrackRecord(Path("/m/mixed/4.mp3"), "mixed", "4", "u4"),
            TrackRecord(Path("/m/mixed/5.mp3"), "mixed", "5", "u5"),
            TrackRecord(Path("/m/mixed/6.mp3"), "mixed", "6", "u6"),
            TrackRecord(Path("/m/other/7.mp3"), "other", "7", "u7"),
            TrackRecord(Path("/m/other/8.mp3"), "other", "8", "u8"),
        ]
        meta = {
            1: SCTrack(1, "u1", "mixed", "1", "jumpstyle", []),
            2: SCTrack(2, "u2", "mixed", "2", "jumpstyle", []),
            3: SCTrack(3, "u3", "mixed", "3", "jumpstyle", []),
            4: SCTrack(4, "u4", "mixed", "4", "jumpstyle", []),
            5: SCTrack(5, "u5", "mixed", "5", "car-music", []),
            7: SCTrack(7, "u7", "other", "7", "techno", []),
            8: SCTrack(8, "u8", "other", "8", "techno", []),
        }
        stations = {
            1: [1, 2, 3, 4, 5, 100],
            2: [1, 2, 3, 4, 5, 101],
            3: [1, 2, 3, 4, 5, 102],
            4: [1, 2, 3, 4, 5, 103],
            5: [1, 2, 3, 4, 5, 104],
            7: [7, 8, 200],
            8: [7, 8, 201],
        }
        crawl = CrawlResult(
            {1: recs[0], 2: recs[1], 3: recs[2], 4: recs[3], 5: recs[4], 7: recs[6], 8: recs[7]},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.20, artist_purity=0.75)
        self.assertIn(Path("/m/mixed/6.mp3"), plan.playlists["jumpstyle"])

    def test_split_above_triggers_on_competing_genres(self):
        from sc_sort.cluster import _split_oversized_clusters

        n_a = 12
        n_b = 12
        graph_ids = list(range(1, n_a + n_b + 1))
        tag_sets = {
            **{i: {"jumpstyle"} for i in range(1, n_a + 1)},
            **{i: {"ambient"} for i in range(n_a + 1, n_a + n_b + 1)},
        }
        adj = [{} for _ in range(n_a + n_b)]
        for i in range(n_a):
            for j in range(i + 1, n_a):
                adj[i][j] = adj[j][i] = 10.0
        for i in range(n_a, n_a + n_b):
            for j in range(i + 1, n_a + n_b):
                adj[i][j] = adj[j][i] = 10.0
        adj[0][n_a] = adj[n_a][0] = 0.05
        node_weights = [1.0] * (n_a + n_b)
        parts = _split_oversized_clusters(
            [list(range(n_a + n_b))],
            adj,
            node_weights,
            min_cluster_size=5,
            split_above=1200,
            graph_ids=graph_ids,
            tag_sets=tag_sets,
        )
        self.assertEqual(len(parts), 2)

    def test_unsorted_track_with_single_station_hit_is_placed_in_genre(self):
        recs = [
            TrackRecord(Path("/m/a/1.mp3"), "a", "1", "u1"),
            TrackRecord(Path("/m/a/2.mp3"), "a", "2", "u2"),
            TrackRecord(Path("/m/b/3.mp3"), "b", "3", "u3"),
            TrackRecord(Path("/m/b/4.mp3"), "b", "4", "u4"),
            TrackRecord(Path("/m/c/5.mp3"), "c", "5", "u5"),
        ]
        meta = {
            1: SCTrack(1, "u1", "a", "1", "dnb", []),
            2: SCTrack(2, "u2", "a", "2", "dnb", []),
            3: SCTrack(3, "u3", "b", "3", "phonk", []),
            4: SCTrack(4, "u4", "b", "4", "phonk", []),
            5: SCTrack(5, "u5", "c", "5", "", []),
        }
        stations = {
            1: [1, 2, 5, 100],
            2: [1, 2, 101],
            3: [3, 4, 200],
            4: [3, 4, 201],
        }
        crawl = CrawlResult(
            {1: recs[0], 2: recs[1], 3: recs[2], 4: recs[3]},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/c/5.mp3"), plan.playlists["dnb"])
        self.assertNotIn(Path("/m/c/5.mp3"), plan.unsorted)

    def test_artist_purity_aggregates_across_same_base_genre_shards(self):
        recs = [
            TrackRecord(Path("/m/a/1.mp3"), "a", "1", "u1"),
            TrackRecord(Path("/m/a/2.mp3"), "a", "2", "u2"),
            TrackRecord(Path("/m/b/3.mp3"), "b", "3", "u3"),
            TrackRecord(Path("/m/b/4.mp3"), "b", "4", "u4"),
            TrackRecord(Path("/m/uni/5.mp3"), "uni", "5", "u5"),
            TrackRecord(Path("/m/uni/6.mp3"), "uni", "6", "u6"),
            TrackRecord(Path("/m/uni/7.mp3"), "uni", "7", "u7"),
            TrackRecord(Path("/m/uni/8.mp3"), "uni", "8", "u8"),
            TrackRecord(Path("/m/uni/9.mp3"), "uni", "9", "u9"),
            TrackRecord(Path("/m/uni/10.mp3"), "uni", "10", "u10"),
        ]
        meta = {
            1: SCTrack(1, "u1", "a", "1", "necrotrap", []),
            2: SCTrack(2, "u2", "a", "2", "necrotrap", []),
            3: SCTrack(3, "u3", "b", "3", "necrotrap", []),
            4: SCTrack(4, "u4", "b", "4", "necrotrap", []),
            5: SCTrack(5, "u5", "uni", "5", "necrotrap", []),
            6: SCTrack(6, "u6", "uni", "6", "necrotrap", []),
            7: SCTrack(7, "u7", "uni", "7", "necrotrap", []),
            8: SCTrack(8, "u8", "uni", "8", "necrotrap", []),
            9: SCTrack(9, "u9", "uni", "9", "necrotrap", []),
        }
        stations = {
            1: [1, 2, 100],
            2: [1, 2, 101],
            3: [3, 4, 200],
            4: [3, 4, 201],
            5: [1, 2, 100],
            6: [1, 2, 101],
            7: [1, 2, 100],
            8: [3, 4, 200],
            9: [3, 4, 201],
        }
        crawl = CrawlResult(
            {i: recs[i - 1] for i in range(1, 10)},
            stations,
            meta,
            set(),
        )
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.20, artist_purity=0.75)
        self.assertNotIn(Path("/m/uni/10.mp3"), plan.unsorted)
        self.assertIn(Path("/m/uni/10.mp3"), plan.playlists["necrotrap"])

    def test_split_oversized_tagless_community_by_seed_weight(self):
        recs = [
            TrackRecord(Path(f"/m/a{i // 10}/{i}.mp3"), f"a{i // 10}", f"t{i}", f"u{i}")
            for i in range(1, 81)
        ]
        stations = {}
        for i in range(1, 41):
            st = list(range(1000, 1015))
            if i == 1:
                st.append(9999)
            stations[i] = st
        for i in range(41, 81):
            st = list(range(2000, 2015))
            if i == 41:
                st.append(9999)
            stations[i] = st
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 81)}, stations, {}, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=1,
            max_clusters=0,
            confidence=0.20,
            split_above=120,
            graph_per_artist=0,
        )
        self.assertGreaterEqual(len(plan.playlists), 2)

    def test_single_hit_fallback_rejects_conflicting_core_tags(self):
        recs = [
            TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}")
            for i in range(1, 6)
        ] + [
            TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"u{i}")
            for i in range(6, 11)
        ] + [
            TrackRecord(Path("/m/c1/11.mp3"), "c1", "11", "u11"),
        ]
        meta = {
            **{i: SCTrack(i, f"u{i}", f"a{i}", str(i), "breakcore", []) for i in range(1, 6)},
            **{i: SCTrack(i, f"u{i}", f"b{i}", str(i), "trance", []) for i in range(6, 11)},
            11: SCTrack(11, "u11", "c1", "11", "necrotrap", []),
        }
        stations = {
            1: [1, 2, 3, 4, 5, 11, 100, 101],
            **{i: [1, 2, 3, 4, 5, 100, 101] for i in range(2, 6)},
            **{i: [6, 7, 8, 9, 10, 200, 201] for i in range(6, 11)},
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 11)}, stations, meta, set())
        plan = build_playlists(recs, crawl, min_clusters=2, max_clusters=4, confidence=0.25)
        self.assertIn(Path("/m/c1/11.mp3"), plan.unsorted)
        self.assertNotIn(Path("/m/c1/11.mp3"), plan.playlists.get("breakcore", []))

    def test_isolated_two_track_clique_survives_in_large_library(self):
        recs = [
            TrackRecord(Path(f"/m/a{i // 5}/{i}.mp3"), f"a{i // 5}", str(i), f"u{i}")
            for i in range(1, 601)
        ]
        meta = {
            **{i: SCTrack(i, f"u{i}", f"a{i // 5}", str(i), "breakcore", []) for i in range(1, 300)},
            **{i: SCTrack(i, f"u{i}", f"a{i // 5}", str(i), "trance", []) for i in range(300, 599)},
            599: SCTrack(599, "u599", "gabber1", "599", "gabber", []),
            600: SCTrack(600, "u600", "gabber2", "600", "gabber", []),
        }
        stations = {
            **{i: [1, 2, 3, 1000, 1001] for i in range(1, 300)},
            **{i: [300, 301, 302, 2000, 2001] for i in range(300, 599)},
            599: [599, 600, 9001],
            600: [599, 600, 9001],
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 601)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=0,
            confidence=0.20,
            graph_per_artist=0,
        )
        self.assertIn("gabber", plan.playlists)
        self.assertEqual(
            set(plan.playlists["gabber"]),
            {Path("/m/a119/599.mp3"), Path("/m/a120/600.mp3")},
        )

    def test_plurality_dominant_artist_propagates_while_flat_multigenre_blocked(self):
        recs = (
            [TrackRecord(Path(f"/m/split/{i}.mp3"), "split", str(i), f"us{i}") for i in range(1, 12)]
            + [TrackRecord(Path(f"/m/flat/{i}.mp3"), "flat", str(i), f"uf{i}") for i in range(1, 14)]
            + [TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"ub{i}") for i in range(101, 105)]
            + [TrackRecord(Path(f"/m/h{i}/{i}.mp3"), f"h{i}", str(i), f"uh{i}") for i in range(201, 205)]
            + [TrackRecord(Path(f"/m/t{i}/{i}.mp3"), f"t{i}", str(i), f"ut{i}") for i in range(301, 305)]
            + [TrackRecord(Path(f"/m/n{i}/{i}.mp3"), f"n{i}", str(i), f"un{i}") for i in range(401, 405)]
        )
        meta = {}
        stations = {}
        local_by_id = {}
        for i in range(1, 11):
            sid = 1000 + i
            genre = "breakcore" if i <= 7 else "happy-hardcore"
            meta[sid] = SCTrack(sid, f"us{i}", "split", str(i), genre, [])
            stations[sid] = [101, 102, 10000] if i <= 7 else [201, 202, 20000]
            local_by_id[sid] = recs[i - 1]
        for i in range(1, 13):
            sid = 2000 + i
            idx = (i - 1) % 4
            genre = ["breakcore", "happy-hardcore", "trance", "necrotrap"][idx]
            seed = [101, 201, 301, 401][idx]
            meta[sid] = SCTrack(sid, f"uf{i}", "flat", str(i), genre, [])
            stations[sid] = [seed, seed + 1, (idx + 1) * 10000]
            local_by_id[sid] = recs[11 + i - 1]
        offset = 24
        for base, genre in [(100, "breakcore"), (200, "happy-hardcore"), (300, "trance"), (400, "necrotrap")]:
            for j in range(1, 5):
                sid = base + j
                rec = recs[offset]
                offset += 1
                meta[sid] = SCTrack(sid, rec.sc_url, rec.artist, rec.title, genre, [])
                stations[sid] = [base + 1, base + 2, base + 3, base + 4, base * 100]
                local_by_id[sid] = rec
        crawl = CrawlResult(local_by_id, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=4,
            max_clusters=8,
            confidence=0.20,
            artist_purity=0.75,
            graph_per_artist=0,
        )
        self.assertIn(Path("/m/split/11.mp3"), plan.playlists["breakcore"])
        self.assertNotIn(Path("/m/split/11.mp3"), plan.unsorted)
        self.assertIn(Path("/m/flat/13.mp3"), plan.unsorted)

    def test_artist_idf_score_aggregation_places_boundary_artist(self):
        recs = (
            [TrackRecord(Path(f"/m/bnd/{i}.mp3"), "bnd", str(i), f"ubnd{i}") for i in range(1, 8)]
            + [TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"ub{i}") for i in range(101, 106)]
            + [TrackRecord(Path(f"/m/t{i}/{i}.mp3"), f"t{i}", str(i), f"ut{i}") for i in range(201, 206)]
        )
        meta = {}
        stations = {}
        local_by_id = {}
        for i in range(1, 7):
            sid = 1000 + i
            meta[sid] = SCTrack(sid, f"ubnd{i}", "bnd", str(i), "", [])
            stations[sid] = [101, 102, 103, 9000 + i, 9100 + i, 9200 + i, 9300 + i, 9400 + i, 9500 + i, 9600 + i]
            local_by_id[sid] = recs[i - 1]
        for j in range(1, 6):
            sid = 100 + j
            rec = recs[6 + j]
            meta[sid] = SCTrack(sid, rec.sc_url, rec.artist, rec.title, "breakcore", [])
            stations[sid] = [101, 102, 103, 104, 105, 50000]
            local_by_id[sid] = rec
        for j in range(1, 6):
            sid = 200 + j
            rec = recs[11 + j]
            meta[sid] = SCTrack(sid, rec.sc_url, rec.artist, rec.title, "trance", [])
            stations[sid] = [201, 202, 203, 204, 205, 60000]
            local_by_id[sid] = rec
        crawl = CrawlResult(local_by_id, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=4,
            confidence=0.40,
            artist_purity=0.75,
            graph_per_artist=0,
        )
        self.assertIn(Path("/m/bnd/7.mp3"), plan.playlists["breakcore"])
        self.assertNotIn(Path("/m/bnd/7.mp3"), plan.unsorted)

    def test_station_idf_fallback_places_track_with_positive_cluster_score(self):
        recs = (
            [TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"ub{i}") for i in range(1, 6)]
            + [TrackRecord(Path(f"/m/t{i}/{i}.mp3"), f"t{i}", str(i), f"ut{i}") for i in range(6, 11)]
            + [TrackRecord(Path("/m/solo/11.mp3"), "solo", "11", "us11")]
        )
        meta = {
            **{i: SCTrack(i, f"ub{i}", f"b{i}", str(i), "breakcore", []) for i in range(1, 6)},
            **{i: SCTrack(i, f"ut{i}", f"t{i}", str(i), "trance", []) for i in range(6, 11)},
            11: SCTrack(11, "us11", "solo", "11", "", []),
        }
        stations = {
            **{i: [1, 2, 3, 4, 5, 1000, 1001, 1002] for i in range(1, 6)},
            **{i: [6, 7, 8, 9, 10, 2000] for i in range(6, 11)},
            11: [1000, 1001, 1002, 9001, 9002, 9003],
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 12)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=4,
            confidence=0.40,
            graph_per_artist=0,
        )
        self.assertIn(Path("/m/solo/11.mp3"), plan.playlists["breakcore"])
        self.assertNotIn(Path("/m/solo/11.mp3"), plan.unsorted)

    def test_no_unsorted_places_all_tracks_nearest_cluster(self):
        recs = (
            [TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"ub{i}") for i in range(1, 7)]
            + [TrackRecord(Path(f"/m/t{i}/{i}.mp3"), f"t{i}", str(i), f"ut{i}") for i in range(7, 12)]
            + [
                TrackRecord(Path("/m/b1/12.mp3"), "b1", "12", None),
                TrackRecord(Path("/m/z/13.mp3"), "z", "13", "uz13"),
                TrackRecord(Path("/m/z2/14.mp3"), "z2", "14", None),
            ]
        )
        meta = {
            **{i: SCTrack(i, f"ub{i}", f"b{i}", str(i), "breakcore", []) for i in range(1, 7)},
            **{i: SCTrack(i, f"ut{i}", f"t{i}", str(i), "trance", []) for i in range(7, 12)},
            13: SCTrack(13, "uz13", "z", "13", "trance", []),
        }
        stations = {
            **{i: [1, 2, 3, 4, 5, 6, 1000] for i in range(1, 7)},
            **{i: [7, 8, 9, 10, 11, 2000] for i in range(7, 12)},
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 12)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=4,
            confidence=0.25,
            graph_per_artist=0,
            no_unsorted=True,
        )
        self.assertEqual(plan.unsorted, [])
        self.assertIn(Path("/m/b1/12.mp3"), plan.playlists["breakcore"])
        self.assertIn(Path("/m/z/13.mp3"), plan.playlists["trance"])
        self.assertIn(Path("/m/z2/14.mp3"), plan.playlists["breakcore"])

    def test_single_stray_house_tag_does_not_beat_electronic_majority(self):
        recs = (
            [TrackRecord(Path(f"/m/ea{i}/{i}.mp3"), f"ea{i}", str(i), f"uea{i}") for i in range(1, 16)]
            + [TrackRecord(Path(f"/m/eb{i}/{i}.mp3"), f"eb{i}", str(i), f"ueb{i}") for i in range(16, 21)]
            + [TrackRecord(Path(f"/m/br{i}/{i}.mp3"), f"br{i}", str(i), f"ubr{i}") for i in range(21, 26)]
        )
        meta = {
            **{i: SCTrack(i, f"uea{i}", f"ea{i}", str(i), "Electronic", []) for i in range(1, 15)},
            15: SCTrack(15, "uea15", "ea15", "15", "House", []),
            **{i: SCTrack(i, f"ueb{i}", f"eb{i}", str(i), "Electronic", []) for i in range(16, 21)},
            **{i: SCTrack(i, f"ubr{i}", f"br{i}", str(i), "breakcore", []) for i in range(21, 26)},
        }
        stations = {
            **{i: list(range(1, 16)) + [5000 + i] for i in range(1, 16)},
            **{i: list(range(16, 21)) + [6000 + i] for i in range(16, 21)},
            **{i: list(range(21, 26)) + [7000 + i] for i in range(21, 26)},
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 26)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=3,
            max_clusters=3,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertNotIn("house", plan.playlists)
        self.assertIn("electronic", plan.playlists)

    def test_raw_support_beats_unique_cluster_idf_boost(self):
        recs = (
            [TrackRecord(Path(f"/m/t1_{i}/{i}.mp3"), f"t1_{i}", str(i), f"u{i}") for i in range(1, 10)]
            + [TrackRecord(Path(f"/m/t2_{i}/{i}.mp3"), f"t2_{i}", str(i), f"u{i}") for i in range(10, 16)]
            + [TrackRecord(Path(f"/m/t3_{i}/{i}.mp3"), f"t3_{i}", str(i), f"u{i}") for i in range(16, 22)]
            + [TrackRecord(Path(f"/m/t4_{i}/{i}.mp3"), f"t4_{i}", str(i), f"u{i}") for i in range(22, 28)]
            + [TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"u{i}") for i in range(28, 34)]
        )
        meta = {}
        for i in range(1, 5):
            meta[i] = SCTrack(i, f"u{i}", f"t1_{i}", str(i), "derealizationcore", ["trashwave"])
        for i in range(5, 9):
            meta[i] = SCTrack(i, f"u{i}", f"t1_{i}", str(i), "trashwave", [])
        meta[9] = SCTrack(9, "u9", "t1_9", "9", "", ["trashwave"])
        for i in range(10, 28):
            meta[i] = SCTrack(i, f"u{i}", f"tx{i}", str(i), "trashwave", [])
        for i in range(28, 34):
            meta[i] = SCTrack(i, f"u{i}", f"b{i}", str(i), "breakcore", [])
        stations = {
            **{i: list(range(1, 10)) + [5000 + k for k in range(10)] for i in range(1, 10)},
            **{i: list(range(10, 16)) + [6000 + k for k in range(10)] for i in range(10, 16)},
            **{i: list(range(16, 22)) + [7000 + k for k in range(10)] for i in range(16, 22)},
            **{i: list(range(22, 28)) + [8000 + k for k in range(10)] for i in range(22, 28)},
            **{i: list(range(28, 34)) + [9000 + k for k in range(10)] for i in range(28, 34)},
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 34)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=5,
            max_clusters=5,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertNotIn("derealizationcore", plan.playlists)
        self.assertIn("trashwave", plan.playlists)

    def test_weakly_tagged_cluster_inherits_station_neighbor_genre(self):
        recs = (
            [TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}") for i in range(1, 7)]
            + [TrackRecord(Path(f"/m/c{i}/{i}.mp3"), f"c{i}", str(i), f"u{i}") for i in range(7, 13)]
            + [TrackRecord(Path(f"/m/d{i}/{i}.mp3"), f"d{i}", str(i), f"u{i}") for i in range(13, 19)]
        )
        meta = {
            **{i: SCTrack(i, f"u{i}", f"a{i}", str(i), "trashwave", []) for i in range(1, 7)},
            7: SCTrack(7, "u7", "c7", "7", "6996", []),
            **{i: SCTrack(i, f"u{i}", f"c{i}", str(i), "", []) for i in range(8, 13)},
            **{i: SCTrack(i, f"u{i}", f"d{i}", str(i), "breakcore", []) for i in range(13, 19)},
        }
        stations = {
            **{i: list(range(1, 7)) + [1001, 1002, 1003, 5001, 5002, 5003, 5004] for i in range(1, 7)},
            **{i: list(range(7, 13)) + [1001, 1002, 1003, 6001, 6002, 6003, 6004] for i in range(7, 13)},
            **{i: list(range(13, 19)) + [7001, 7002, 7003, 7004] for i in range(13, 19)},
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 19)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=3,
            max_clusters=3,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertNotIn("6996", plan.playlists)
        self.assertIn("trashwave", plan.playlists)
        self.assertIn("trashwave-2", plan.playlists)

    def test_one_artist_small_island_folds_into_station_linked_cluster(self):
        recs = (
            [TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}") for i in range(1, 7)]
            + [TrackRecord(Path(f"/m/solo/{i}.mp3"), "solo", str(i), f"u{i}") for i in range(7, 10)]
            + [TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"u{i}") for i in range(10, 16)]
        )
        meta = {
            **{i: SCTrack(i, f"u{i}", f"a{i}", str(i), "trashwave", []) for i in range(1, 7)},
            **{i: SCTrack(i, f"u{i}", "solo", str(i), "solotag", []) for i in range(7, 10)},
            **{i: SCTrack(i, f"u{i}", f"b{i}", str(i), "breakcore", []) for i in range(10, 16)},
        }
        stations = {
            **{i: list(range(1, 7)) + [1001, 1002, 5001, 5002, 5003, 5004] for i in range(1, 7)},
            **{i: [7, 8, 9, 1001, 1002, 6001, 6002, 6003, 6004] for i in range(7, 10)},
            **{i: list(range(10, 16)) + [7001, 7002, 7003, 7004] for i in range(10, 16)},
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 16)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=3,
            max_clusters=3,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertNotIn("solotag", plan.playlists)
        self.assertEqual(set(plan.playlists.keys()), {"trashwave", "breakcore"})
        for i in range(7, 10):
            self.assertIn(Path(f"/m/solo/{i}.mp3"), plan.playlists["trashwave"])

    def test_isolated_one_artist_small_island_goes_to_unsorted(self):
        recs = (
            [TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}") for i in range(1, 7)]
            + [TrackRecord(Path(f"/m/b{i}/{i}.mp3"), f"b{i}", str(i), f"u{i}") for i in range(7, 13)]
            + [TrackRecord(Path(f"/m/iso/{i}.mp3"), "iso", str(i), f"u{i}") for i in range(13, 15)]
        )
        meta = {
            **{i: SCTrack(i, f"u{i}", f"a{i}", str(i), "trashwave", []) for i in range(1, 7)},
            **{i: SCTrack(i, f"u{i}", f"b{i}", str(i), "breakcore", []) for i in range(7, 13)},
            13: SCTrack(13, "u13", "iso", "13", "isotag", []),
            14: SCTrack(14, "u14", "iso", "14", "isotag", []),
        }
        stations = {
            **{i: list(range(1, 7)) + [5001, 5002, 5003] for i in range(1, 7)},
            **{i: list(range(7, 13)) + [6001, 6002, 6003] for i in range(7, 13)},
            13: [13, 14, 7001, 7002],
            14: [13, 14, 7001, 7002],
        }
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 15)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=3,
            max_clusters=3,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertNotIn("isotag", plan.playlists)
        self.assertEqual(set(plan.playlists.keys()), {"trashwave", "breakcore"})
        self.assertEqual(set(plan.unsorted), {Path("/m/iso/13.mp3"), Path("/m/iso/14.mp3")})

    def test_disjoint_tags_do_not_split_shared_station(self):
        recs = [TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}") for i in range(1, 9)]
        meta = {
            **{i: SCTrack(i, f"u{i}", f"a{i}", str(i), "joke-tag-a", ["joke-tag-a"]) for i in range(1, 5)},
            **{i: SCTrack(i, f"u{i}", f"a{i}", str(i), "joke-tag-b", ["joke-tag-b"]) for i in range(5, 9)},
        }
        shared = list(range(1, 9)) + [9001, 9002, 9003, 9004]
        stations = {i: list(shared) for i in range(1, 9)}
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 9)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=1,
            max_clusters=0,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertEqual(len(plan.playlists), 1)
        all_paths = next(iter(plan.playlists.values()))
        self.assertEqual(len(all_paths), 8)

    def test_shared_tag_does_not_merge_distinct_stations(self):
        recs = [TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}") for i in range(1, 13)]
        meta = {
            **{i: SCTrack(i, f"u{i}", f"a{i}", str(i), "necrotrap", ["necrotrap"]) for i in range(1, 13)},
        }
        stations = {
            **{i: list(range(1, 7)) + [5001, 5002, 5003] for i in range(1, 7)},
            **{i: list(range(7, 13)) + [6001, 6002, 6003] for i in range(7, 13)},
        }
        stations[1].append(7)
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, 13)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=2,
            max_clusters=2,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertEqual(len(plan.playlists), 2)

    def test_large_dense_cluster_stays_unsplit(self):
        n = 500
        recs = [TrackRecord(Path(f"/m/a{i}/{i}.mp3"), f"a{i}", str(i), f"u{i}") for i in range(1, n + 1)]
        meta = {i: SCTrack(i, f"u{i}", f"a{i}", str(i), "trashwave", ["trashwave"]) for i in range(1, n + 1)}
        shared = list(range(1, 31)) + [9001, 9002]
        stations = {i: list(shared) for i in range(1, n + 1)}
        crawl = CrawlResult({i: recs[i - 1] for i in range(1, n + 1)}, stations, meta, set())
        plan = build_playlists(
            recs,
            crawl,
            min_clusters=1,
            max_clusters=0,
            confidence=0.25,
            graph_per_artist=0,
        )
        self.assertEqual(len(plan.playlists), 1)
        self.assertEqual(len(next(iter(plan.playlists.values()))), n)

    def test_weakly_bridged_cluster_splits_on_cohesion(self):
        adj = [{} for _ in range(30)]
        for i in range(15):
            for j in range(i + 1, 15):
                adj[i][j] = adj[j][i] = 1.0
        for i in range(15, 30):
            for j in range(i + 1, 30):
                adj[i][j] = adj[j][i] = 1.0
        adj[0][15] = adj[15][0] = 0.05
        from sc_sort.cluster import _split_low_cohesion_clusters
        parts = _split_low_cohesion_clusters(
            [list(range(30))],
            adj,
            [1.0] * 30,
            min_cluster_size=2,
            split_above=0,
        )
        self.assertEqual(len(parts), 2)
        self.assertEqual({frozenset(p) for p in parts}, {frozenset(range(15)), frozenset(range(15, 30))})


if __name__ == "__main__":
    unittest.main()
