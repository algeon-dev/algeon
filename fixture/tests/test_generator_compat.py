#!/usr/bin/env python3
"""Compatibility tests for the public fixture entrypoints.

The tests use /bin/true and /bin/false as generator backends so they validate
argument routing, defaults, and verification behavior without generating large
benchmark datasets.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_SH = REPO_ROOT / "fixture" / "fixture.sh"
GEN_TPCH = REPO_ROOT / "fixture" / "tpc-h" / "generate.py"
GEN_TPCDS = REPO_ROOT / "fixture" / "tpc-ds" / "generate.py"
TPC_PARQUET_LAYOUT = REPO_ROOT / "fixture" / "tpc" / "parquet_layout.py"
TPC_ICEBERG_FIXTURE = REPO_ROOT / "fixture" / "tpc" / "iceberg_fixture.py"
CITATION_NETWORK_PREPARE = REPO_ROOT / "fixture" / "demo" / "citation_network" / "scripts" / "prepare.py"
AMAZON_REVIEWS_PREPARE = REPO_ROOT / "fixture" / "demo" / "amazon_reviews_2023" / "scripts" / "prepare.py"
KUAIRAND_PREPARE = REPO_ROOT / "fixture" / "demo" / "kuairand" / "scripts" / "prepare.py"
MERREC_PREPARE = REPO_ROOT / "fixture" / "demo" / "merrec" / "scripts" / "prepare.py"
MERREC_RUN = REPO_ROOT / "scripts" / "dev" / "merrec_run.py"


def run_cmd(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        args,
        cwd=REPO_ROOT,
        env=merged_env,
        text=True,
        capture_output=True,
        check=False,
    )


def load_script_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fake_tpcgen_root(root: Path, backend: str) -> Path:
    tpcgen_root = root / f"fake_tpcgen_{Path(backend).name}"
    bin_dir = tpcgen_root / "target" / "release"
    bin_dir.mkdir(parents=True)
    (bin_dir / "tpcgen-cli").symlink_to(backend)
    return tpcgen_root


def amazon_review(parent_asin: str, user_id: str, timestamp: int, rating: float, images: int = 0) -> dict:
    return {
        "rating": rating,
        "title": "t",
        "text": "body",
        "images": [{"small_image_url": "u", "attachment_type": "IMAGE"}] * images,
        "asin": parent_asin,
        "parent_asin": parent_asin,
        "user_id": user_id,
        "timestamp": timestamp,
        "helpful_vote": 0,
        "verified_purchase": True,
    }


def write_amazon_reviews_source(root: Path) -> tuple[Path, Path]:
    meta = root / "meta.jsonl"
    products = [
        {"parent_asin": "P2", "title": "b", "price": "from 1.00", "categories": [], "details": {}},
        {"parent_asin": "P1", "title": "a", "price": 9.5, "categories": ["Electronics", "Audio"],
         "details": {"Brand": "X", "Date First Available": "August 2, 2014"}, "author": {"name": "n"}},
        {"parent_asin": "P3", "title": "c", "price": None, "categories": [], "details": {}},
    ]
    meta.write_text("".join(json.dumps(product) + "\n" for product in products), encoding="utf-8")
    reviews = root / "reviews.jsonl"
    rows = [
        amazon_review("P2", "U2", 1_600_000_000_000, 5.0, images=2),
        amazon_review("P2", "U1", 1_700_000_000_000, 1.0),
        amazon_review("P3", "U1", 1_500_000_000_000, 3.0),
    ]
    reviews.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return meta, reviews


def amazon_reviews_prepare_command(root: Path, meta: Path, reviews: Path) -> list[str]:
    return [
        sys.executable,
        str(AMAZON_REVIEWS_PREPARE),
        "--meta-jsonl",
        str(meta),
        "--reviews-jsonl",
        str(reviews),
        "--out-dir",
        str(root / "out"),
        "--review-row-group-rows",
        "2",
        "--product-row-group-rows",
        "2",
        "--skip-sha256",
    ]


def write_kuairand_source(root: Path) -> tuple[Path, Path, Path, Path, Path]:
    users_csv = root / "user_features_pure.csv"
    user_header = (
        "user_id,user_active_degree,is_lowactive_period,is_live_streamer,is_video_author,"
        "follow_user_num,follow_user_num_range,fans_user_num,fans_user_num_range,"
        "friend_user_num,friend_user_num_range,register_days,register_days_range,"
        + ",".join(f"onehot_feat{i}" for i in range(18))
        + "\n"
    )
    user_rows = [
        '1,full_active,0,1,1,514,500+,150,"[100,1k)",34,"[30,60)",799,730+,' + ",".join(["1"] * 18) + "\n",
        '2,full_active,0,0,1,457,"(250,500]",20,"[10,100)",3,"[1,5)",1474,730+,' + ",".join(["0"] * 18) + "\n",
    ]
    users_csv.write_text(user_header + "".join(user_rows), encoding="utf-8")

    videos_csv = root / "video_features_basic_pure.csv"
    video_header = "video_id,author_id,video_type,upload_dt,upload_type,visible_status,video_duration,server_width,server_height,music_id,music_type,tag\n"
    video_rows = [
        "10,7349781,NORMAL,2022-04-10,LongImport,0.0,87433.0,720.0,1280.0,9155697141,9.0,39\n",
        "20,2103883,NORMAL,2022-04-11,Kmovie,0.0,218066.0,720.0,1280.0,6355810746,9.0,2\n",
    ]
    videos_csv.write_text(video_header + "".join(video_rows), encoding="utf-8")

    stat_cols = [
        "show_cnt", "show_user_num", "play_cnt", "play_user_num", "play_duration",
        "complete_play_cnt", "complete_play_user_num", "valid_play_cnt", "valid_play_user_num",
        "long_time_play_cnt", "long_time_play_user_num", "short_time_play_cnt", "short_time_play_user_num",
        "play_progress", "comment_stay_duration", "like_cnt", "like_user_num",
        "click_like_cnt", "double_click_cnt", "cancel_like_cnt", "cancel_like_user_num",
        "comment_cnt", "comment_user_num", "direct_comment_cnt", "reply_comment_cnt",
        "delete_comment_cnt", "delete_comment_user_num", "comment_like_cnt", "comment_like_user_num",
        "follow_cnt", "follow_user_num", "cancel_follow_cnt", "cancel_follow_user_num",
        "share_cnt", "share_user_num", "download_cnt", "download_user_num",
        "report_cnt", "report_user_num", "reduce_similar_cnt", "reduce_similar_user_num",
        "collect_cnt", "collect_user_num", "cancel_collect_cnt", "cancel_collect_user_num",
        "direct_comment_user_num", "reply_comment_user_num", "share_all_cnt", "share_all_user_num",
        "outsite_share_all_cnt",
    ]
    video_stats_csv = root / "video_features_statistic_pure.csv"
    stat_header = "video_id,counts," + ",".join(stat_cols) + "\n"
    stat_rows = [
        "10,100," + ",".join(["1.0"] * len(stat_cols)) + "\n",
        "20,200," + ",".join(["2.0"] * len(stat_cols)) + "\n",
    ]
    video_stats_csv.write_text(stat_header + "".join(stat_rows), encoding="utf-8")

    log_header = "user_id,video_id,date,hourmin,time_ms,is_click,is_like,is_follow,is_comment,is_forward,is_hate,long_view,play_time_ms,duration_ms,profile_stay_time,comment_stay_time,is_profile_enter,is_rand,tab\n"
    rand_log = root / "log_random_4_22_to_5_08_pure.csv"
    rand_rows = [
        "1,10,20220422,1800,1650615878629,1,0,0,0,0,0,1,1000,87433,0,0,0,1,1\n",
        "2,20,20220423,1900,1650702278629,0,1,0,0,0,0,0,500,218066,0,0,0,1,1\n",
    ]
    rand_log.write_text(log_header + "".join(rand_rows), encoding="utf-8")

    std_log = root / "log_standard_4_08_to_4_21_pure.csv"
    std_rows = [
        "1,20,20220410,1200,1649577878629,0,0,0,0,0,0,0,300,218066,0,0,0,0,1\n",
    ]
    std_log.write_text(log_header + "".join(std_rows), encoding="utf-8")

    return users_csv, videos_csv, video_stats_csv, rand_log, std_log


def kuairand_prepare_command(
    root: Path, users: Path, videos: Path, stats: Path, rand_log: Path, std_log: Path
) -> list[str]:
    return [
        sys.executable,
        str(KUAIRAND_PREPARE),
        "--users-csv",
        str(users),
        "--videos-csv",
        str(videos),
        "--video-stats-csv",
        str(stats),
        "--log-random-csv",
        str(rand_log),
        "--log-standard-csv",
        str(std_log),
        "--out-dir",
        str(root / "out"),
        "--interaction-row-group-rows",
        "2",
        "--entity-row-group-rows",
        "2",
        "--skip-sha256",
    ]


def write_merrec_source(root: Path, *, invalid_price: bool = False) -> Path:
    source_file = root / "raw_events.parquet"
    rows = {
        "user_id": [101, 101, 102],
        "stime": [
            1_697_844_941_000_000,
            1_697_844_943_000_000,
            1_697_991_139_000_000,
        ],
        "session_id": ["s1", "s1", "s2"],
        "sequence_id": ["seq1", "seq1", "seq2"],
        "sequence_length": [2, 2, 1],
        "event_id": ["item_view", "item_like", "item_view"],
        "item_id": [201, 202, 201],
        "product_id": ["p1", "p2", "p1"],
        "name": ["Running Shoes", "Leather Jacket", "Running Shoes"],
        "price": [-55.0, 120.0, -55.0] if invalid_price else [55.0, 120.0, 55.0],
        "c0_name": ["Footwear", "Clothing", "Footwear"],
        "c0_id": [1, 2, 1],
        "c1_name": ["Athletic", "Outerwear", "Athletic"],
        "c1_id": [10, 20, 10],
        "c2_name": ["Sneakers", "Jackets", "Sneakers"],
        "c2_id": [100, 200, 100],
        "brand_name": ["Nike", "Zara", "Nike"],
        "brand_id": [50, 60, 50],
        "item_condition_id": [1, 2, 1],
        "item_condition_name": ["New", "Like New", "New"],
        "size_name": ["10", "L", "10"],
        "size_id": [5, 6, 5],
        "color": ["Black", "Brown", "Black"],
        "shipper_id": [1, 2, 1],
        "shipper_name": ["Buyer", "Seller", "Buyer"],
    }
    schema = pa.schema(
        [
            pa.field("user_id", pa.int64()),
            pa.field("stime", pa.timestamp("us")),
            pa.field("session_id", pa.string()),
            pa.field("sequence_id", pa.string()),
            pa.field("sequence_length", pa.int64()),
            pa.field("event_id", pa.string()),
            pa.field("item_id", pa.int64()),
            pa.field("product_id", pa.string()),
            pa.field("name", pa.string()),
            pa.field("price", pa.float64()),
            pa.field("c0_name", pa.string()),
            pa.field("c0_id", pa.int64()),
            pa.field("c1_name", pa.string()),
            pa.field("c1_id", pa.int64()),
            pa.field("c2_name", pa.string()),
            pa.field("c2_id", pa.int64()),
            pa.field("brand_name", pa.string()),
            pa.field("brand_id", pa.int64()),
            pa.field("item_condition_id", pa.int64()),
            pa.field("item_condition_name", pa.string()),
            pa.field("size_name", pa.string()),
            pa.field("size_id", pa.int64()),
            pa.field("color", pa.string()),
            pa.field("shipper_id", pa.int64()),
            pa.field("shipper_name", pa.string()),
        ]
    )
    table = pa.Table.from_pydict(rows, schema=schema)
    pq.write_table(table, source_file)
    return source_file


def merrec_prepare_command(root: Path, source_parquet: Path) -> list[str]:
    return [
        sys.executable,
        str(MERREC_PREPARE),
        "--input-parquet",
        str(source_parquet),
        "--out-dir",
        str(root / "out"),
        "--event-row-group-rows",
        "2",
        "--item-row-group-rows",
        "2",
        "--skip-sha256",
    ]


class FixtureGeneratorCompatibilityTests(unittest.TestCase):
    def test_dblp_edge_footer_carries_simple_topology_and_only_full_fixture_carries_vertex_bound(self) -> None:
        dblp = load_script_module("citation_network_footer_contract_under_test", CITATION_NETWORK_PREPARE)

        with tempfile.TemporaryDirectory(prefix="algeon_dblp_footer_contract.") as tmp:
            root = Path(tmp)
            source = root / "dblp.json"
            source.write_text(
                "[\n"
                '{"id": 101, "references": [202]},\n'
                '{"id": 202, "references": [101]}\n'
                "]\n",
                encoding="utf-8",
            )

            def convert_args(max_papers: int) -> SimpleNamespace:
                return SimpleNamespace(
                    source_json=source,
                    out_root=root / "output",
                    row_group_size=2,
                    profile_row_group_size=2,
                    bucket_width=10,
                    max_papers=max_papers,
                    overwrite=False,
                    sort_buffer_rows=2,
                    merge_fan_in=2,
                    sort_temp_dir=None,
                    keep_work=False,
                    skip_sha256=True,
                    progress_interval=0.0,
                    quiet=True,
                )

            full_manifest = dblp.convert(
                dblp.DatasetSpec(expected_papers=2, expected_edges=2),
                convert_args(max_papers=0),
            )
            metadata_key = dblp.GRAPH_VERTEX_UPPER_BOUND_METADATA_KEY
            footer_key = metadata_key.encode("ascii")
            topology_key = dblp.GRAPH_SIMPLE_DIRECTED_EDGE_TOPOLOGY_METADATA_KEY
            topology_footer_key = topology_key.encode("ascii")
            expected_topology = '{"destination_column_index":2,"source_column_index":1}'
            for order in ("src", "dst"):
                parquet_path = Path(full_manifest["root"]) / "parquet" / f"edges_by_{order}.parquet"
                parquet_footer = dblp.pq.ParquetFile(parquet_path).metadata.metadata
                self.assertEqual(parquet_footer[footer_key], b"2")
                self.assertEqual(parquet_footer[topology_footer_key], expected_topology.encode("utf-8"))
                self.assertEqual(
                    full_manifest["edge_layouts"][order]["footer_metadata"],
                    {metadata_key: "2", topology_key: expected_topology},
                )

            sample_manifest = dblp.convert(
                dblp.DatasetSpec(expected_papers=2, expected_edges=2),
                convert_args(max_papers=1),
            )
            self.assertEqual(sample_manifest["counts"]["papers"], 1)
            for order in ("src", "dst"):
                parquet_path = Path(sample_manifest["root"]) / "parquet" / f"edges_by_{order}.parquet"
                parquet_footer = dblp.pq.ParquetFile(parquet_path).metadata.metadata
                self.assertNotIn(footer_key, parquet_footer)
                self.assertEqual(parquet_footer[topology_footer_key], expected_topology.encode("utf-8"))
                self.assertEqual(
                    sample_manifest["edge_layouts"][order]["footer_metadata"],
                    {topology_key: expected_topology},
                )

    def test_dblp_vertex_bound_requires_every_citation_target_in_source(self) -> None:
        dblp = load_script_module("citation_network_vertex_bound_under_test", CITATION_NETWORK_PREPARE)

        with tempfile.TemporaryDirectory(prefix="algeon_dblp_vertex_bound.") as tmp:
            root = Path(tmp)
            source = root / "dblp.json"
            # Paper 101 cites 303, which is not a paper in the source.
            source.write_text(
                "[\n"
                '{"id": 101, "references": [202, 303]},\n'
                '{"id": 202, "references": [101]}\n'
                "]\n",
                encoding="utf-8",
            )
            args = SimpleNamespace(
                source_json=source,
                out_root=root / "output",
                row_group_size=2,
                profile_row_group_size=2,
                bucket_width=10,
                max_papers=0,
                overwrite=False,
                sort_buffer_rows=2,
                merge_fan_in=2,
                sort_temp_dir=None,
                keep_work=False,
                skip_sha256=True,
                progress_interval=0.0,
                quiet=True,
            )

            with self.assertRaisesRegex(SystemExit, "references paper 303"):
                dblp.convert(dblp.DatasetSpec(expected_papers=2, expected_edges=3), args)

            # A sample emits no vertex bound, so the dangling target is kept.
            args.max_papers = 1
            args.overwrite = True
            sample = dblp.convert(dblp.DatasetSpec(expected_papers=2, expected_edges=3), args)
            self.assertEqual(sample["counts"]["edges"], 2)

    def test_dblp_multi_graph_slices_are_disjoint_discoverable_and_rowset_distinct(self) -> None:
        dblp = load_script_module("citation_network_multigraph_contract_under_test", CITATION_NETWORK_PREPARE)

        with tempfile.TemporaryDirectory(prefix="algeon_dblp_multigraph_contract.") as tmp:
            root = Path(tmp)
            source = root / "dblp.json"
            papers = [
                {"id": paper_id, "references": [paper_id % 128 + 1], "title": f"paper-{paper_id}"}
                for paper_id in range(1, 129)
            ]
            source.write_text("[\n" + ",\n".join(json.dumps(paper) for paper in papers) + "\n]\n")

            args = SimpleNamespace(
                source_json=source,
                out_root=root / "output",
                row_group_size=16,
                profile_row_group_size=16,
                bucket_width=10,
                max_papers=0,
                overwrite=False,
                sort_buffer_rows=16,
                merge_fan_in=2,
                sort_temp_dir=None,
                keep_work=False,
                skip_sha256=True,
                edge_slice_count=4,
                edge_slice_seed=20_260_804,
                progress_interval=0.0,
                quiet=True,
            )
            manifest = dblp.convert(dblp.DatasetSpec(expected_papers=128, expected_edges=128), args)
            parent_root = Path(manifest["root"])
            slice_index = manifest["multi_graph_slices"]
            self.assertEqual(slice_index["partition"], dblp.MULTI_GRAPH_SLICE_PARTITION)
            self.assertEqual(slice_index["slice_count"], 4)
            self.assertEqual(len(slice_index["slices"]), 4)

            full_edge_ids = set(
                dblp.pq.read_table(parent_root / "parquet" / "edges_by_src.parquet").column("edge_id").to_pylist()
            )
            seen_edge_ids: set[int] = set()
            rowset_fingerprints: set[str] = set()
            footer_key = dblp.GRAPH_VERTEX_UPPER_BOUND_METADATA_KEY.encode("ascii")
            for entry in slice_index["slices"]:
                index = entry["index"]
                slice_root = Path(entry["root"])
                self.assertEqual(slice_root, parent_root / "slices" / f"source-hash-{index:02d}")
                self.assertTrue((slice_root / "manifest.json").is_file())
                self.assertTrue((slice_root / "source.json").is_file())
                for table in ("edges_by_src", "edges_by_dst", "profiles_by_paper_id", "paper_authors", "paper_fos"):
                    self.assertTrue((slice_root / "parquet" / f"{table}.parquet").is_file(), table)

                slice_manifest = json.loads((slice_root / "manifest.json").read_text())
                slice_contract = slice_manifest["multi_graph_slice"]
                self.assertEqual(slice_contract["slice_index"], index)
                self.assertEqual(slice_contract["slice_count"], 4)
                self.assertEqual(slice_contract["edge_rowset_sha256"], entry["edge_rowset_sha256"])
                rowset_fingerprints.add(entry["edge_rowset_sha256"])
                source_metadata = json.loads((slice_root / "source.json").read_text())
                self.assertEqual(source_metadata["derived_fixture"], slice_contract)

                edge_table = dblp.pq.read_table(slice_root / "parquet" / "edges_by_src.parquet")
                edge_ids = set(edge_table.column("edge_id").to_pylist())
                self.assertTrue(edge_ids)
                self.assertFalse(seen_edge_ids & edge_ids)
                seen_edge_ids.update(edge_ids)
                for src in edge_table.column("src").to_pylist():
                    self.assertEqual(dblp.edge_slice_index(src, 4, 20_260_804), index)
                for order in ("src", "dst"):
                    parquet_footer = dblp.pq.ParquetFile(
                        slice_root / "parquet" / f"edges_by_{order}.parquet"
                    ).metadata.metadata
                    self.assertNotIn(footer_key, parquet_footer)

            self.assertEqual(seen_edge_ids, full_edge_ids)
            self.assertEqual(len(rowset_fingerprints), 4)

            args.overwrite = True
            repeated = dblp.convert(dblp.DatasetSpec(expected_papers=128, expected_edges=128), args)
            self.assertEqual(
                [entry["edge_rowset_sha256"] for entry in repeated["multi_graph_slices"]["slices"]],
                [entry["edge_rowset_sha256"] for entry in slice_index["slices"]],
            )

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_amazon_reviews_prepare_writes_gpu_scannable_keyed_tables(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_amazon_reviews.") as tmp:
            root = Path(tmp)
            meta, reviews = write_amazon_reviews_source(root)
            result = run_cmd(amazon_reviews_prepare_command(root, meta, reviews))
            self.assertEqual(result.returncode, 0, result.stderr)

            products = pq.read_table(root / "out" / "parquet" / "products.parquet")
            self.assertEqual(products.column("parent_asin").to_pylist(), ["P1", "P2", "P3"])
            self.assertEqual(products.column("product_id").to_pylist(), [0, 1, 2])
            self.assertEqual(products.column("price").to_pylist(), [9.5, None, None])
            self.assertEqual(products.column("category_path").to_pylist()[0], "Electronics > Audio")

            review_file = pq.ParquetFile(root / "out" / "parquet" / "reviews.parquet")
            review_table = review_file.read()
            # review_id is the source line; rows are ordered by review_time.
            self.assertEqual(review_table.column("review_id").to_pylist(), [2, 0, 1])
            self.assertEqual(review_table.column("product_id").to_pylist(), [2, 1, 1])
            self.assertEqual(review_table.column("user_key").to_pylist(), [0, 1, 0])
            self.assertEqual(review_table.column("rating").to_pylist(), [3, 5, 1])
            self.assertEqual(review_table.column("image_count").to_pylist(), [0, 2, 0])

            # Timezone-aware timestamps and nested columns cannot be filtered,
            # grouped, or joined by the native GPU engine.
            for table in (products, review_table):
                for field in table.schema:
                    self.assertFalse(pa.types.is_nested(field.type), field)
                    self.assertFalse(pa.types.is_dictionary(field.type), field)
            self.assertEqual(review_table.schema.field("review_time").type, pa.timestamp("ms"))
            metadata = review_file.metadata
            for index in range(metadata.num_row_groups):
                for column in range(metadata.num_columns):
                    self.assertEqual(metadata.row_group(index).column(column).compression, "SNAPPY")
            self.assertEqual(metadata.row_group(0).sorting_columns, ())

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_amazon_reviews_prepare_rejects_reviews_without_metadata(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_amazon_reviews_orphan.") as tmp:
            root = Path(tmp)
            meta, reviews = write_amazon_reviews_source(root)
            with reviews.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(amazon_review("P9", "U1", 1_600_000_000_000, 4.0)) + "\n")
            result = run_cmd(amazon_reviews_prepare_command(root, meta, reviews))

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing from metadata", result.stderr)
            self.assertFalse((root / "out" / "parquet" / "reviews.parquet").exists())

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_kuairand_prepare_writes_gpu_scannable_keyed_tables(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_kuairand.") as tmp:
            root = Path(tmp)
            users, videos, stats, rand_log, std_log = write_kuairand_source(root)
            result = run_cmd(kuairand_prepare_command(root, users, videos, stats, rand_log, std_log))
            self.assertEqual(result.returncode, 0, result.stderr)

            out_dir = root / "out"
            parquet_dir = out_dir / "parquet"

            user_table = pq.read_table(parquet_dir / "users.parquet")
            self.assertEqual(user_table.column("user_id").to_pylist(), [1, 2])
            self.assertEqual(user_table.column("user_active_degree").to_pylist(), ["full_active", "full_active"])

            video_table = pq.read_table(parquet_dir / "videos.parquet")
            self.assertEqual(video_table.column("video_id").to_pylist(), [10, 20])
            self.assertEqual(video_table.column("video_type").to_pylist(), ["NORMAL", "NORMAL"])

            stat_table = pq.read_table(parquet_dir / "video_stats.parquet")
            self.assertEqual(stat_table.column("video_id").to_pylist(), [10, 20])
            self.assertEqual(stat_table.column("counts").to_pylist(), [100, 200])

            interaction_file = pq.ParquetFile(parquet_dir / "interactions.parquet")
            interaction_table = interaction_file.read()
            self.assertEqual(interaction_table.num_rows, 3)
            self.assertEqual(interaction_table.column("video_id").to_pylist(), [20, 10, 20])
            self.assertEqual(interaction_table.column("user_id").to_pylist(), [1, 1, 2])
            self.assertEqual(interaction_table.column("is_rand").to_pylist(), [0, 1, 1])
            self.assertEqual(interaction_table.column("is_click").to_pylist(), [0, 1, 0])
            self.assertEqual(interaction_table.column("is_like").to_pylist(), [0, 0, 1])

            for table in (user_table, video_table, stat_table, interaction_table):
                for field in table.schema:
                    self.assertFalse(pa.types.is_nested(field.type), field)
                    self.assertFalse(pa.types.is_dictionary(field.type), field)
            self.assertEqual(interaction_table.schema.field("interaction_time").type, pa.timestamp("ms"))

            metadata = interaction_file.metadata
            for index in range(metadata.num_row_groups):
                for column in range(metadata.num_columns):
                    self.assertEqual(metadata.row_group(index).column(column).compression, "SNAPPY")
            self.assertEqual(metadata.row_group(0).sorting_columns, ())

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_kuairand_prepare_rejects_orphan_foreign_keys(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_kuairand_orphan.") as tmp:
            root = Path(tmp)
            users, videos, stats, rand_log, std_log = write_kuairand_source(root)
            with rand_log.open("a", encoding="utf-8") as handle:
                handle.write("999,10,20220422,1800,1650615878629,1,0,0,0,0,0,1,1000,87433,0,0,0,1,1\n")
            result = run_cmd(kuairand_prepare_command(root, users, videos, stats, rand_log, std_log))

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing from users", result.stderr)
            self.assertFalse((root / "out" / "parquet" / "interactions.parquet").exists())

    def test_fixture_router_exposes_kuairand_prepare_help(self) -> None:
        result = run_cmd([str(FIXTURE_SH), "kuairand", "prepare", "--help"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--variant", result.stdout)
        self.assertIn("--download", result.stdout)

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_merrec_prepare_writes_gpu_scannable_tables(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_merrec.") as tmp:
            root = Path(tmp)
            source_parquet = write_merrec_source(root)
            table = pq.read_table(source_parquet)
            table = table.set_column(table.schema.get_field_index("name"), "name",
                                     pa.array(["Running Shoes", "Leather Jacket", "Updated Shoes"]))
            table = table.set_column(table.schema.get_field_index("price"), "price",
                                     pa.array([55.0, 120.0, 65.0]))
            table = table.set_column(table.schema.get_field_index("brand_name"), "brand_name",
                                     pa.array(["Nike", "Zara", None], type=pa.string()))
            source_dir = root / "shards"
            source_dir.mkdir()
            pq.write_table(table.take([2, 0]), source_dir / "first.parquet")
            pq.write_table(table.take([1]), source_dir / "second.parquet")
            result = run_cmd(merrec_prepare_command(root, source_dir))
            self.assertEqual(result.returncode, 0, result.stderr)

            out_dir = root / "out"
            parquet_dir = out_dir / "parquet"

            item_file = pq.ParquetFile(parquet_dir / "items.parquet")
            item_table = item_file.read()
            self.assertEqual(item_table.column("item_id").to_pylist(), [201, 202])
            self.assertEqual(item_table.column("name").to_pylist(), ["Updated Shoes", "Leather Jacket"])
            self.assertEqual(item_table.column("price").to_pylist(), [65.0, 120.0])
            self.assertEqual(
                item_table.column("category_path").to_pylist(),
                ["Footwear > Athletic > Sneakers", "Clothing > Outerwear > Jackets"],
            )
            self.assertEqual(item_table.column("brand_name").to_pylist(), [None, "Zara"])

            event_file = pq.ParquetFile(parquet_dir / "events.parquet")
            event_table = event_file.read()
            self.assertEqual(event_table.num_rows, 3)
            self.assertEqual(event_table.column("event_id").to_pylist(), [0, 1, 2])
            self.assertEqual(event_table.column("user_id").to_pylist(), [101, 101, 102])
            self.assertEqual(event_table.column("item_id").to_pylist(), [201, 202, 201])
            self.assertEqual(event_table.column("event_type").to_pylist(), ["item_view", "item_like", "item_view"])

            for table in (item_table, event_table):
                for field in table.schema:
                    self.assertFalse(pa.types.is_nested(field.type), field)
                    self.assertFalse(pa.types.is_dictionary(field.type), field)
            self.assertEqual(event_table.schema.field("event_time").type, pa.timestamp("ms"))

            for f in (item_file, event_file):
                metadata = f.metadata
                for index in range(metadata.num_row_groups):
                    for column in range(metadata.num_columns):
                        self.assertEqual(metadata.row_group(index).column(column).compression, "SNAPPY")
                self.assertEqual(metadata.row_group(0).sorting_columns, ())

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"]["events"], 3)
            self.assertEqual(manifest["counts"]["items"], 2)
            self.assertEqual(manifest["counts"]["users"], 2)
            self.assertEqual(manifest["dataset"]["selection"], "explicit")
            self.assertEqual(manifest["dataset"]["input_rows"], 3)
            self.assertEqual(len(manifest["sources"]), 2)

    def test_merrec_row_group_streaming_bounds_dictionary_reader_memory(self) -> None:
        module = load_script_module("merrec_streaming_under_test", MERREC_PREPARE)
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_streaming.") as tmp:
            path = Path(tmp) / "sorted.parquet"
            source = pa.table({
                "id": pa.array(range(32_768), type=pa.int64()),
                "payload": pa.array([f"{index:064x}" for index in range(32_768)]),
            })
            with pq.ParquetWriter(path, source.schema, use_dictionary=["payload"]) as writer:
                for _ in range(65):
                    writer.write_table(source)
            reader = pq.ParquetFile(path)
            baseline = pa.total_allocated_bytes()
            peak = 0
            group_rows = []
            for table in module.output_row_groups(reader, 65_536):
                peak = max(peak, pa.total_allocated_bytes() - baseline)
                group_rows.append(table.num_rows)
            self.assertEqual(group_rows, [65_536] * 32 + [32_768])
            self.assertLess(peak, source.nbytes * 8,
                            "decoded dictionaries must not accumulate across source row groups")

    def test_merrec_explicit_limit_and_empty_source_retain_event_counts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_limits.") as tmp:
            root = Path(tmp)
            source = write_merrec_source(root)
            result = run_cmd([*merrec_prepare_command(root, source), "--limit", "2"])
            self.assertEqual(result.returncode, 0, result.stderr)
            events = pq.read_table(root / "out/parquet/events.parquet")
            self.assertEqual(events.column("item_id").to_pylist(), [201, 202])
            manifest = json.loads((root / "out/manifest.json").read_text())
            self.assertEqual(manifest["dataset"]["input_rows"], 3)
            self.assertEqual(manifest["counts"]["events"], 2)
            pq.write_table(pq.read_table(source).slice(0, 0), source)
            result = run_cmd([*merrec_prepare_command(root, source), "--force"])
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ["items", "events"]:
                self.assertEqual(pq.ParquetFile(root / f"out/parquet/{name}.parquet").metadata.num_rows, 0)

    def test_merrec_prepare_requires_complete_sources_even_when_sample_exists(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_scope.") as tmp:
            root = Path(tmp)
            sample_dir = root / "raw" / "sample"
            sample_dir.mkdir(parents=True)
            source = write_merrec_source(root)
            shutil.copy2(source, sample_dir / "20231001_000000000000.parquet")
            result = run_cmd([sys.executable, str(MERREC_PREPARE), "--out-dir", str(root)])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("incomplete MerRec source", result.stderr)
            self.assertFalse((root / "manifest.json").exists())

    def test_merrec_managed_source_rejects_same_size_corruption(self) -> None:
        module = load_script_module("merrec_source_integrity_under_test", MERREC_PREPARE)
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_integrity.") as tmp:
            root = Path(tmp)
            source = write_merrec_source(root)
            original = source.read_bytes()
            directory = root / "raw" / "20231001"
            directory.mkdir(parents=True)
            damaged = bytearray(original)
            damaged[4] ^= 1
            (directory / "000000000000.parquet").write_bytes(damaged)
            inventory = {"20231001": [{"bytes": len(original), "sha256": hashlib.sha256(original).hexdigest()}]}
            with patch.object(module, "PARTITIONS", inventory):
                with self.assertRaisesRegex(SystemExit, "source integrity check failed"):
                    module.main(["--shards", "1", "--raw-dir", str(root / "raw"),
                                 "--out-dir", str(root / "out")])
            self.assertFalse((root / "out" / "manifest.json").exists())

    def test_merrec_runner_exports_results_outside_repository(self) -> None:
        module = load_script_module("merrec_runner_export_under_test", MERREC_RUN)
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_export.") as tmp:
            root = Path(tmp)
            module.REPORT = root / "report"
            module.DATA = root / "parquet"
            module.DATA.mkdir()
            pq.write_table(pa.table({"events": [494357]}), module.DATA / "counts.parquet")

            footer = {"record_type": "footer", "data": {"attempt_report": {
                "final_domain_usage": {"peak_bytes": 8192, "peak_aligned_bytes": 8448}}}}
            runtime_jsonl = (json.dumps(footer) + "\n").encode()
            control = {"query_id": "query-1", "runtime_jsonl_follows": True, "state": "sealed"}

            def do_action(action, options):
                self.assertEqual(action.type, "GetQueryRuntimeArtifact")
                self.assertEqual(bytes(action.body), b"query-1")
                return iter([SimpleNamespace(body=json.dumps(control).encode()),
                             SimpleNamespace(body=runtime_jsonl)])

            class Client:
                client = SimpleNamespace(do_action=do_action)
                options = None

                def run(self, name: str, sql: str) -> dict:
                    return {"name": name, "sql": sql, "status": "ok", "rows": 1, "query_id": "query-1"}

            record = module.run_and_export(Client(), "counts", "SELECT COUNT(*) AS events FROM merrec_events")
            self.assertEqual(record["csv_export"]["status"], "written")
            self.assertTrue(Path(record["csv_export"]["path"]).is_file())
            self.assertEqual(record["runtime_artifact"]["status"], "written")
            runtime_path = Path(record["runtime_artifact"]["path"])
            with gzip.open(runtime_path, "rb") as output:
                self.assertEqual(output.read(), runtime_jsonl)
            control.update(runtime_jsonl_follows=False, state="unavailable", reason="capture_disabled")
            record = module.run_and_export(Client(), "counts", "SELECT COUNT(*) AS events FROM merrec_events")
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["runtime_artifact"]["status"], "unavailable")
            self.assertEqual(record["runtime_artifact"]["control"]["reason"], "capture_disabled")
            self.assertFalse(runtime_path.exists(), "a new run must not retain an older runtime artifact")
            with patch.object(Client.client, "do_action", side_effect=RuntimeError("artifact expired")):
                record = module.run_and_export(Client(), "counts", "SELECT COUNT(*) AS events FROM merrec_events")
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["runtime_artifact"], {"status": "error", "error": "artifact expired"})

    def test_merrec_runner_waits_for_failed_query_runtime_artifact_without_rerunning(self) -> None:
        module = load_script_module("merrec_runner_pending_runtime_under_test", MERREC_RUN)
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_runtime_wait.") as tmp:
            module.REPORT = Path(tmp) / "report"
            pending = {"state": "active", "retryable": True, "runtime_jsonl_follows": False,
                       "attempt": None, "query_id": "failed-query"}
            sealed = {**pending, "state": "sealed", "retryable": False, "runtime_jsonl_follows": True}
            runtime_jsonl = b'{"record_type":"footer","data":{"peak_bytes":8192}}\n'
            responses = iter([
                [SimpleNamespace(body=json.dumps(pending).encode())],
                [SimpleNamespace(body=json.dumps(sealed).encode()), SimpleNamespace(body=runtime_jsonl)],
            ])
            calls = []
            runs = []

            def do_action(action, options):
                calls.append((action.type, bytes(action.body), options.timeout))
                self.assertEqual(options.headers, [(b"authorization", b"test-token")])
                return iter(next(responses))

            class Client:
                client = SimpleNamespace(do_action=do_action)
                options = module.flight.FlightCallOptions(timeout=1, headers=[(b"authorization", b"test-token")])

                def run(self, name, sql):
                    runs.append(sql)
                    return {"name": name, "sql": sql, "status": "error", "elapsed_s": 7.0,
                            "error": "query memory cap exceeded", "query_id": "failed-query"}

            clock = [0.0]
            with patch.object(module.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(module.time, "sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
                record = module.run_and_export(Client(), "graph", "SELECT * FROM graph")
            self.assertEqual(runs, ["SELECT * FROM graph"])
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["elapsed_s"], 7.0)
            self.assertEqual(record["error"], "query memory cap exceeded")
            self.assertEqual(record["runtime_artifact"]["status"], "written")
            self.assertEqual(record["csv_export"], {"status": "skipped", "reason": "query_failed"})
            self.assertEqual([call[:2] for call in calls], [("GetQueryRuntimeArtifact", b"failed-query")] * 2)
            self.assertAlmostEqual(calls[1][2], 0.9)
            with gzip.open(record["runtime_artifact"]["path"], "rb") as runtime:
                self.assertEqual(runtime.read(), runtime_jsonl)

    def test_merrec_runtime_artifact_deadline_preserves_original_pending_control(self) -> None:
        module = load_script_module("merrec_runner_runtime_deadline_under_test", MERREC_RUN)
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_runtime_deadline.") as tmp:
            module.REPORT = Path(tmp)
            initial = {"state": "pending", "retryable": True, "runtime_jsonl_follows": False,
                       "attempt": None, "query_id": "query-1"}
            later = {**initial, "state": "active"}
            clock = [0.0]
            calls = []

            def do_action(action, options):
                calls.append(options.timeout)
                control = initial if len(calls) == 1 else later
                return iter([SimpleNamespace(body=json.dumps(control).encode())])

            client = SimpleNamespace(client=SimpleNamespace(do_action=do_action),
                                     options=module.flight.FlightCallOptions(timeout=0.25))
            with patch.object(module.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(module.time, "sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
                artifact = module.capture_runtime_artifact(client, "graph", "query-1")
            self.assertEqual(artifact, {"status": "unavailable", "control": initial})
            self.assertEqual(len(calls), 3)
            self.assertAlmostEqual(clock[0], 0.25)
            self.assertFalse((module.REPORT / "results/graph.runtime.jsonl.gz").exists())

            def timed_out_action(action, options):
                if not calls:
                    calls.append(options.timeout)
                    return iter([SimpleNamespace(body=json.dumps(initial).encode())])
                clock[0] = 0.25
                raise TimeoutError("artifact call deadline expired")

            calls.clear()
            clock[0] = 0.0
            client.client.do_action = timed_out_action
            with patch.object(module.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(module.time, "sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
                artifact = module.capture_runtime_artifact(client, "graph", "query-1")
            self.assertEqual(artifact, {"status": "unavailable", "control": initial})

            calls.clear()
            clock[0] = 0.0
            client.options = module.flight.FlightCallOptions(timeout=1800)

            def long_query_timeout_action(action, options):
                calls.append(options.timeout)
                if len(calls) == 1:
                    return iter([SimpleNamespace(body=json.dumps(initial).encode())])
                clock[0] = 30.0
                raise TimeoutError("artifact cleanup deadline expired")

            client.client.do_action = long_query_timeout_action
            with patch.object(module.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(module.time, "sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
                artifact = module.capture_runtime_artifact(client, "graph", "query-1")
            self.assertEqual(artifact, {"status": "unavailable", "control": initial})
            self.assertEqual(calls[0], 30.0)
            self.assertAlmostEqual(calls[1], 29.9)

    def test_merrec_runner_records_registered_sources_and_rejects_scope_switch(self) -> None:
        module = load_script_module("merrec_runner_sources_under_test", MERREC_RUN)
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_runner.") as tmp:
            root = Path(tmp)
            sample = root / "sample's dataset"
            full = root / "full"
            manifests = []
            for directory, events in ((sample, 3), (full, 30)):
                (directory / "parquet").mkdir(parents=True)
                manifest = {"counts": {"events": events}, "tables": {
                    name: {"path": f"parquet/{name}.parquet"} for name in ("items", "events")}}
                (directory / "manifest.json").write_text(json.dumps(manifest))
                manifests.append(manifest)
            module.SOURCE_DATA = full / "parquet"
            query = root / "counts.sql"
            query.write_text("SELECT COUNT(*) AS events FROM merrec_events")
            executions = []

            class Client:
                def execute(self, sql):
                    if sql.startswith("SHOW CREATE TABLE"):
                        name = sql.removeprefix("SHOW CREATE TABLE merrec_")
                        location = str(sample / "parquet" / f"{name}.parquet").replace("'", "''")
                        return pa.table({"definition": [
                            f"CREATE EXTERNAL TABLE merrec_{name} STORED AS PARQUET LOCATION '{location}'"
                        ]}), "metadata"
                    return pa.table({}), "registration"

                def run(self, name, sql):
                    executions.append(sql)
                    pq.write_table(pa.table({"events": [3]}), module.DATA / f"{name}.parquet")
                    return {"name": name, "sql": sql, "status": "ok", "rows": 1}

            research = SimpleNamespace(ResearchClient=lambda uri: Client(), flight=SimpleNamespace(
                FlightCallOptions=lambda **kwargs: None))
            args = ["--report-dir", str(root / "report"), "--results-dir", str(root / "results"), str(query)]
            with patch.object(module, "load_research_client", return_value=research):
                self.assertEqual(module.main(args), 0)
                self.assertEqual(json.loads((root / "report/input_manifest.json").read_text()), manifests[0])
                self.assertEqual(module.main(["--register", "--data-dir", str(full / "parquet"), *args]), 1)
            self.assertEqual(len(executions), 1, "a conflicting registration must stop before executing the query")
            self.assertEqual(json.loads((root / "report/input_manifest.json").read_text()), manifests[0])

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_merrec_prepare_rejects_negative_price(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_merrec_invalid.") as tmp:
            root = Path(tmp)
            source_parquet = write_merrec_source(root, invalid_price=True)
            result = run_cmd(merrec_prepare_command(root, source_parquet))

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("negative price", result.stderr)
            self.assertFalse((root / "out" / "parquet" / "events.parquet").exists())

            source_parquet = write_merrec_source(root)
            result = run_cmd(merrec_prepare_command(root, source_parquet))
            self.assertEqual(result.returncode, 0, result.stderr)
            paths = [root / "out" / "manifest.json", root / "out" / "parquet" / "events.parquet",
                     root / "out" / "parquet" / "items.parquet"]
            previous = [path.read_bytes() for path in paths]
            write_merrec_source(root, invalid_price=True)
            result = run_cmd([*merrec_prepare_command(root, source_parquet), "--force"])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("negative price", result.stderr)
            self.assertEqual([path.read_bytes() for path in paths], previous)

    def test_fixture_router_exposes_merrec_prepare_help(self) -> None:
        result = run_cmd([str(FIXTURE_SH), "merrec", "prepare", "--help"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition", result.stdout)
        self.assertIn("--input-parquet", result.stdout)
        self.assertIn("--download-sample", result.stdout)

    def test_generators_default_to_repo_sf1_roots(self) -> None:
        layout = load_script_module("tpc_parquet_layout_under_test", TPC_PARQUET_LAYOUT)

        scales = layout.parse_scales(None)

        self.assertEqual(scales, [1.0])
        self.assertEqual(
            layout.resolve_output_dir(workload="tpch", scale=scales[0], out=None, out_root=None),
            REPO_ROOT / "fixture" / "tpc-h" / "data" / "sf1" / "parquet",
        )
        self.assertEqual(
            layout.resolve_output_dir(workload="tpcds", scale=scales[0], out=None, out_root=None),
            REPO_ROOT / "fixture" / "tpc-ds" / "data" / "sf1" / "parquet",
        )

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_sliced_sort_equals_one_global_sort_with_null_and_string_keys(self) -> None:
        layout_module = load_script_module("tpc_parquet_layout_sliced_sort", TPC_PARQUET_LAYOUT)
        rng = random.Random(7)
        ids = list(range(6000))
        rng.shuffle(ids)
        int_keys = [None if rng.random() < 0.03 else rng.randrange(40) for _ in ids]
        str_keys = [None if rng.random() < 0.03 else f"Brand#{rng.randrange(1, 6)}{rng.randrange(1, 6)}" for _ in ids]
        cases = (("int", "k", int_keys), ("string", "s", str_keys))

        with tempfile.TemporaryDirectory(prefix="algeon_sliced_sort.") as tmp:
            root = Path(tmp)
            for label, key, values in cases:
                with self.subTest(key=label):
                    raw = root / f"{label}-raw.parquet"
                    pq.write_table(pa.table({"id": ids, key: values, "pad": [f"row-{i}" for i in ids]}), raw, row_group_size=700)
                    layout = layout_module.TableLayout("t", (key, "id"))
                    common = {"source": raw, "layout": layout, "row_group_bytes": 16 * 1024, "compression": "SNAPPY"}
                    single = root / f"{label}-single.parquet"
                    sliced = root / f"{label}-sliced.parquet"

                    layout_module.optimize_table_with_duckdb(output_file=single, sort_slice_bytes=10**12, **common)
                    four_slices = int(raw.stat().st_size * layout_module.SORT_WORKING_SET_PER_SOURCE_BYTE / 4)
                    with patch.object(layout_module, "run", wraps=layout_module.run) as run:
                        layout_module.optimize_table_with_duckdb(output_file=sliced, sort_slice_bytes=four_slices, **common)

                    self.assertGreater(run.call_count, 2, "expected one COPY per slice plus the concatenation")
                    expected_ids = [
                        row_id
                        for _, _, row_id in sorted(
                            (value is None, value if value is not None else 0 if label == "int" else "", row_id)
                            for row_id, value in zip(ids, values)
                        )
                    ]
                    self.assertEqual(pq.read_table(sliced).column("id").to_pylist(), expected_ids)
                    self.assertEqual(pq.read_table(single).to_pylist(), pq.read_table(sliced).to_pylist())
                    self.assertEqual({path.name for path in root.iterdir() if path.name.startswith(".")}, set())

    @unittest.skipUnless(shutil.which("duckdb"), "duckdb CLI is required")
    def test_spark_writer_keeps_input_order_and_records_its_settings(self) -> None:
        layout_module = load_script_module("tpc_parquet_layout_spark", TPC_PARQUET_LAYOUT)
        spark_python = os.environ.get("ALGEON_SPARK_PYTHON", sys.executable)
        try:
            layout_module.check_spark_writer(spark_python)
        except RuntimeError as error:
            self.skipTest(str(error))

        with tempfile.TemporaryDirectory(prefix="algeon_spark_writer.") as tmp:
            root = Path(tmp)
            table_dir = root / "raw" / "t"
            table_dir.mkdir(parents=True)
            # Later files are larger: Spark's size-descending split order would read them first.
            start = 0
            for index, rows in enumerate((500, 3_000, 45_000)):
                ids = list(range(start, start + rows))
                pq.write_table(
                    pa.table({"id": pa.array(ids, pa.int64()), "k": [i % 7 for i in ids], "pad": [f"row-{i}" for i in ids]}),
                    table_dir / f"{index:05d}.parquet",
                    row_group_size=4_000,
                )
                start += rows
            layout = layout_module.TableLayout("t", ("k", "id"))
            common = {
                "raw_dir": table_dir.parent,
                "layouts": (layout,),
                "row_group_bytes": 16 * 1024,
                "compression": "SNAPPY",
                "force": True,
                "engine": "spark",
                "spark_python": spark_python,
            }

            unsorted_dir = root / "unsorted"
            layout_module.optimize_layout(output_dir=unsorted_dir, scale=0.5, sort_rows=False, **common)
            self.assertEqual(pq.read_table(unsorted_dir / "t.parquet").column("id").to_pylist(), list(range(start)))
            manifest = json.loads((unsorted_dir / "_generation.json").read_text())
            self.assertEqual(manifest["layout"], "single_file_per_table_unsorted")
            self.assertEqual(manifest["scale_factor"], 0.5)
            self.assertEqual(manifest["tables"][0]["sort_keys"], [])

            sorted_dir = root / "sorted"
            three_slices = int(sum(f.stat().st_size for f in table_dir.iterdir()) * layout_module.SORT_WORKING_SET_PER_SOURCE_BYTE / 3)
            layout_module.optimize_layout(output_dir=sorted_dir, scale=1.0, sort_slice_bytes=three_slices, **common)
            written = pq.read_table(sorted_dir / "t.parquet")
            self.assertEqual(written.column("id").to_pylist(), sorted(range(start), key=lambda i: (i % 7, i)))
            manifest = json.loads((sorted_dir / "_generation.json").read_text())
            self.assertEqual(manifest["layout"], "single_file_per_table_sorted_row_groups")
            self.assertEqual(manifest["scale_factor"], 1)
            self.assertEqual(manifest["tables"][0]["sort_keys"], ["k", "id"])
            self.assertEqual(
                {key: manifest[key] for key in ("writer", "spark_version", "parquet_block_size", "parquet_page_size", "parquet_page_row_count_limit")},
                {
                    "writer": "spark",
                    "spark_version": "4.0.1",
                    "parquet_block_size": 128 * 1024 * 1024,
                    "parquet_page_size": 1024 * 1024,
                    "parquet_page_row_count_limit": 20_000,
                },
            )
            self.assertEqual(manifest["parquet_java_version"], "1.15.2")
            self.assertNotIn("row_group_bytes", manifest)

            for out_dir, require_sorted in ((unsorted_dir, False), (sorted_dir, True)):
                layout_module.verify_layout(
                    output_dir=out_dir,
                    layouts=(layout,),
                    compression="SNAPPY",
                    require_sorted=require_sorted,
                    expected_rows={"t": start},
                    writer="spark",
                )
                self.assertEqual(sorted(path.name for path in out_dir.iterdir()), ["_generation.json", "t.parquet"])
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["raw", "sorted", "unsorted"])

    def test_verify_page_row_limit_reads_the_offset_index(self) -> None:
        layout_module = load_script_module("tpc_parquet_layout_page_rows", TPC_PARQUET_LAYOUT)
        with tempfile.TemporaryDirectory(prefix="algeon_page_rows.") as tmp:
            file = Path(tmp) / "t.parquet"
            pq.write_table(
                pa.table({"id": pa.array(range(70_000), pa.int64()), "s": [f"v{i % 300}" for i in range(70_000)]}),
                file,
                row_group_size=50_000,
                max_rows_per_page=30_000,
                write_page_index=True,
            )
            layout_module.verify_page_row_limit(file, 30_000)
            with self.assertRaisesRegex(RuntimeError, r"row_group=0 column=id has 2 data pages of 20000 to 30000 rows"):
                layout_module.verify_page_row_limit(file, 20_000)

            pq.write_table(pa.table({"id": [1, 2]}), file, write_page_index=False)
            with self.assertRaisesRegex(RuntimeError, "has no offset index"):
                layout_module.verify_page_row_limit(file, 20_000)

    def test_describe_layout_measures_footers_and_rejects_a_manifest_mismatch(self) -> None:
        layout_module = load_script_module("tpc_parquet_layout_describe", TPC_PARQUET_LAYOUT)
        manifest = {
            "layout": "single_file_per_table_sorted_row_groups",
            "writer": "pyarrow",
            "compression": "SNAPPY",
            "tables": [{"name": "t", "sort_keys": ["id"]}],
        }
        with tempfile.TemporaryDirectory(prefix="algeon_describe_layout.") as tmp:
            out_dir = Path(tmp)

            def write(*, page_index: bool) -> None:
                pq.write_table(
                    pa.table({"id": pa.array(range(100), pa.int64()), "s": [f"v{i % 5}" for i in range(100)]}),
                    out_dir / "t.parquet",
                    row_group_size=50,
                    max_rows_per_page=20,
                    use_dictionary=["s"],
                    compression="snappy",
                    write_page_index=page_index,
                )

            (out_dir / "_generation.json").write_text(json.dumps(manifest))
            write(page_index=True)
            table = layout_module.describe_layout(out_dir)["tables"]["t"]
            self.assertEqual(table["rowGroups"], 2)
            self.assertEqual(table["rowGroupRows"], {"min": 50, "median": 50, "max": 50})
            self.assertEqual((table["dataPages"], table["pageSource"]), (12, "offset_index"))
            self.assertEqual(table["rowsPerPage"], {"median": 20, "max": 20})
            self.assertEqual((table["dictionaryChunks"], table["columnChunks"]), (2, 4))
            self.assertEqual(table["nonOverlappingColumns"], ["id"])

            write(page_index=False)
            described = layout_module.describe_layout(out_dir)
            self.assertEqual(described["partitioning"], {"kind": "single_file_per_table", "fileCount": 1, "hiveKeys": []})
            self.assertEqual((described["tables"]["t"]["dataPages"], described["tables"]["t"]["pageSource"]), (12, "page_headers"))

            for changed in (
                {"compression": "ZSTD"},
                {"writer": "spark", "parquet_java_version": "1.15.2"},
                {"writer": "tpchgen-rs", "parquet_rs_version": "59.3.0"},
            ):
                (out_dir / "_generation.json").write_text(json.dumps({**manifest, **changed}))
                with self.assertRaises(RuntimeError):
                    layout_module.describe_layout(out_dir)
            (out_dir / "_generation.json").write_text(json.dumps(manifest))
            pq.write_table(pa.table({"id": [1]}), out_dir / "extra.parquet")
            with self.assertRaisesRegex(RuntimeError, "the manifest lists one file for each of"):
                layout_module.describe_layout(out_dir)

    def test_tpchgen_manifest_matches_describe_layout_and_requires_non_null_columns(self) -> None:
        layout_module = load_script_module("tpc_parquet_layout_tpchgen", TPC_PARQUET_LAYOUT)
        layouts = (layout_module.TableLayout("t", ("id",)),)
        with tempfile.TemporaryDirectory(prefix="algeon_tpchgen_manifest.") as tmp:
            out_dir = Path(tmp)
            file = out_dir / "t.parquet"

            def write(*, nullable: bool) -> None:
                schema = pa.schema([pa.field("id", pa.int64(), nullable=nullable), pa.field("s", pa.string(), nullable=False)])
                pq.write_table(pa.table({"id": range(100), "s": [f"v{i}" for i in range(100)]}, schema=schema), file,
                               row_group_size=50, compression="snappy")
                # pyarrow cannot set created_by. The footer gets the parquet-rs string tpcgen-cli
                # writes, padded to the original length so the footer stays a valid Thrift struct.
                written = f"parquet-cpp-arrow version {pa.__version__}".encode()
                base = b"parquet-rs version 59.3.0 ("
                self.assertGreater(len(written), len(base))
                data = file.read_bytes()
                self.assertEqual(data.count(written), 1)
                file.write_bytes(data.replace(written, base + b"x" * (len(written) - len(base) - 1) + b")"))

            write(nullable=False)
            layout_module.verify_layout(output_dir=out_dir, layouts=layouts, compression="SNAPPY", require_sorted=False,
                                        expected_rows={"t": 100}, writer="tpchgen-rs")
            layout_module.record_tpchgen_layout(output_dir=out_dir, layouts=layouts, row_group_bytes=128 * 1024 * 1024,
                                                compression="SNAPPY", scale=100.0)
            manifest = json.loads((out_dir / "_generation.json").read_text())
            self.assertEqual(
                {key: manifest[key] for key in ("layout", "scale_factor", "writer", "parquet_rs_version", "row_group_bytes", "compression")},
                {
                    "layout": "single_file_per_table_unsorted",
                    "scale_factor": 100,
                    "writer": "tpchgen-rs",
                    "parquet_rs_version": "59.3.0",
                    "row_group_bytes": 128 * 1024 * 1024,
                    "compression": "SNAPPY",
                },
            )
            self.assertEqual(manifest["tables"][0]["sort_keys"], [])
            self.assertEqual(layout_module.describe_layout(out_dir)["generation"], manifest)

            (out_dir / "_generation.json").write_text(json.dumps({**manifest, "parquet_rs_version": "58.0.0"}))
            with self.assertRaisesRegex(RuntimeError, "manifest says 58.0.0"):
                layout_module.describe_layout(out_dir)

            (out_dir / "_generation.json").write_text(json.dumps(manifest))
            write(nullable=True)
            with self.assertRaisesRegex(RuntimeError, r"OPTIONAL columns \['id'\]"):
                layout_module.verify_layout(output_dir=out_dir, layouts=layouts, compression="SNAPPY", require_sorted=False,
                                            writer="tpchgen-rs")
            with self.assertRaisesRegex(RuntimeError, r"OPTIONAL columns \['id'\]"):
                layout_module.describe_layout(out_dir)

            # TPC-DS declares nullable columns, so its tpcgen-cli output has OPTIONAL ones.
            file.rename(out_dir / "store_sales.parquet")
            layouts = (layout_module.TableLayout("store_sales", ("id",)),)
            layout_module.verify_layout(output_dir=out_dir, layouts=layouts, compression="SNAPPY", require_sorted=False,
                                        writer="tpchgen-rs")
            layout_module.record_tpchgen_layout(output_dir=out_dir, layouts=layouts, row_group_bytes=128 * 1024 * 1024,
                                                compression="SNAPPY", scale=100.0)
            self.assertEqual(list(layout_module.describe_layout(out_dir)["tables"]), ["store_sales"])

    def test_verify_layout_rejects_files_past_the_row_group_limit(self) -> None:
        layout_module = load_script_module("tpc_parquet_layout_row_groups", TPC_PARQUET_LAYOUT)
        with tempfile.TemporaryDirectory(prefix="algeon_row_groups.") as tmp:
            out_dir = Path(tmp)
            pq.write_table(pa.table({"id": [1, 2, 3]}), out_dir / "t.parquet", row_group_size=1, compression="snappy")
            verify = {
                "output_dir": out_dir,
                "layouts": (layout_module.TableLayout("t", ("id",)),),
                "compression": "SNAPPY",
                "require_sorted": True,
            }
            layout_module.verify_layout(**verify)
            with patch.object(layout_module, "MAX_ROW_GROUPS_PER_FILE", 2):
                with self.assertRaisesRegex(RuntimeError, "has 3 row groups; the i16 row-group ordinal"):
                    layout_module.verify_layout(**verify)

    def test_spark_engine_without_pyspark_fails_before_generation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_fixture_spark_missing.") as tmp:
            root = Path(tmp)
            true_root = fake_tpcgen_root(root, "/bin/true")
            result = run_cmd(
                [
                    sys.executable,
                    str(GEN_TPCH),
                    "--scale",
                    "1",
                    "--out",
                    str(root / "tpch"),
                    "--tpchgen-root",
                    str(true_root),
                    "--spark-python",
                    "/bin/false",
                ]
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("pip install pyspark==4.0.1", result.stderr)
            self.assertNotIn("tpch parquet", result.stderr)

    def test_iceberg_output_rejects_generation_options_and_incomplete_catalogs(self) -> None:
        source = ["--source-parquet", "/nonexistent"]
        cases = [
            (["--iceberg-catalog", "rest", "--iceberg-uri", "http://127.0.0.1:1", *source, "--scale", "1"], {}, "remove --scale"),
            (["--evolve-lineitem"], {}, "these options need --iceberg-catalog: --evolve-lineitem"),
            (["--iceberg-catalog", "rest", *source], {}, "needs --iceberg-uri"),
            (["--iceberg-catalog", "glue", "--iceberg-warehouse", "s3://bucket/prefix", *source], {}, "needs AWS_REGION"),
            (["--iceberg-catalog", "glue", *source], {"AWS_REGION": "us-east-1"}, "needs --iceberg-warehouse"),
        ]
        environ = {key: value for key, value in os.environ.items() if key not in ("AWS_REGION", "AWS_DEFAULT_REGION")}
        for args, extra_env, message in cases:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(GEN_TPCH), *args], cwd=REPO_ROOT, env={**environ, **extra_env},
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertNotIn("tpch parquet", result.stderr)

    def test_iceberg_jobs_carry_no_credentials(self) -> None:
        # iceberg_fixture imports parquet_layout by module name, as generate.py puts fixture/tpc on sys.path.
        layout_module = load_script_module("parquet_layout", TPC_PARQUET_LAYOUT)
        iceberg = load_script_module("tpc_iceberg_fixture_jobs", TPC_ICEBERG_FIXTURE)
        secrets = {"AWS_ACCESS_KEY_ID": "AKIDSECRETVALUE", "AWS_SECRET_ACCESS_KEY": "secret-value", "AWS_SESSION_TOKEN": "token-value"}
        catalog = iceberg.resolve_catalog(
            kind="glue", uri=None, warehouse="s3://bucket/prefix", s3_endpoint=None, glue_endpoint="http://127.0.0.1:5001",
            environ={**secrets, "AWS_REGION": "eu-west-1"},
        )
        layout = layout_module.TableLayout("region", ())
        jobs = [
            iceberg.spark_job(catalog=catalog, namespace="ns", source_dir=Path("/src"), layouts=(layout,), evolution=None,
                              replace=False, cores=2, driver_memory="4g", work_dir=Path("/work")),
            iceberg.inspect_job(catalog=catalog, namespace="ns", layouts=(layout,), evolution=None, work_dir=Path("/work")),
            catalog.record(),
        ]
        for job in jobs:
            text = json.dumps(job)
            for value in secrets.values():
                self.assertNotIn(value, text)
        spark = jobs[0]["catalog_properties"]
        self.assertEqual(spark["catalog-impl"], "org.apache.iceberg.aws.glue.GlueCatalog")
        self.assertEqual((spark["client.region"], spark["glue.endpoint"]), ("eu-west-1", "http://127.0.0.1:5001"))
        self.assertEqual(jobs[1]["catalog_properties"]["glue.region"], "eu-west-1")

    def test_iceberg_manifest_checks_rows_and_the_evolved_split(self) -> None:
        layout_module = load_script_module("parquet_layout", TPC_PARQUET_LAYOUT)
        iceberg = load_script_module("tpc_iceberg_fixture_manifest", TPC_ICEBERG_FIXTURE)
        layouts = (layout_module.TableLayout("lineitem", ()), layout_module.TableLayout("region", ()))
        with tempfile.TemporaryDirectory(prefix="algeon_iceberg_manifest.") as tmp:
            source_dir = Path(tmp)
            pq.write_table(pa.table({"l_orderkey": pa.array(range(1, 101), pa.int64())}), source_dir / "lineitem.parquet", row_group_size=40)
            pq.write_table(pa.table({"r_regionkey": pa.array(range(5), pa.int64())}), source_dir / "region.parquet")
            (source_dir / "_generation.json").write_text(json.dumps({
                "layout": "single_file_per_table_unsorted", "scale_factor": 1, "writer": "tpchgen-rs",
                "tables": [{"name": "lineitem"}, {"name": "region"}],
            }))
            source = iceberg.read_source(source_dir, layouts)
            evolution = iceberg.evolution_plan(source_dir)
        self.assertEqual((evolution["source_min"], evolution["source_max"], evolution["threshold"]), (1, 100, 50))

        def data_file(rows: int, columns: list[str], split: tuple[int, int] | None = None) -> dict:
            footer = {"rows": rows, "row_groups": 1, "created_by": "parquet-mr version 1.16.0 (build abc)", "columns": columns}
            if split is not None:
                footer["split_min"], footer["split_max"] = split
            return {"path": f"s3://b/{len(columns)}-{rows}", "size": 1000 + rows, "record_count": rows, "footer": footer}

        def table(snapshots: list[int], files: list[dict], scan: dict, last_field: str) -> dict:
            return {
                "metadata_location": "s3://b/m.json", "format_version": 2, "properties": {}, "schema_id": len(snapshots) - 1,
                "current_snapshot_id": snapshots[-1], "delete_files": 0, "data_files": files, "scan": scan,
                "snapshots": [{"snapshot_id": s, "operation": "append"} for s in snapshots],
                "schema": [{"id": 17, "name": last_field, "type": "int", "required": False}],
            }

        added = evolution["added_column"]["name"]
        inspected = {
            "reader": "pyiceberg", "pyiceberg_version": "0", "pyarrow_version": "0",
            "tables": {
                "lineitem": table(
                    [11, 12],
                    [data_file(50, ["l_orderkey"], (1, 50)), data_file(50, ["l_orderkey", added], (51, 100))],
                    {"rows": 100, "added_column_nulls": 50, "rows_at_or_below_threshold": 50},
                    added,
                ),
                "region": table([21], [data_file(5, ["r_regionkey"])], {"rows": 5}, "r_regionkey"),
            },
        }
        spark_result = {"spark_version": "4.0.1", "tables": {
            name: {"snapshots": [{"snapshot_id": s["snapshot_id"]} for s in entry["snapshots"]]}
            for name, entry in inspected["tables"].items()
        }}
        catalog = iceberg.IcebergCatalog(kind="rest", uri="http://127.0.0.1:8181")
        assemble = {"source": source, "catalog": catalog, "namespace": "ns", "spark_master": "local[2]", "spark_result": spark_result,
                    "evolution": evolution, "expected_rows": {"lineitem": 100, "region": 5}}
        manifest = iceberg.assemble_manifest(inspected=inspected, **assemble)
        lineitem = manifest["tables"][0]
        self.assertEqual((lineitem["data_files"], lineitem["rows"], lineitem["row_groups"], lineitem["data_bytes"]), (2, 100, 2, 2100))
        self.assertEqual((manifest["evolution"]["first_append"], manifest["evolution"]["second_append"]),
                         ({"data_files": 1, "rows": 50}, {"data_files": 1, "rows": 50}))
        self.assertEqual((manifest["parquet_java_version"], manifest["source"]["tables"]["lineitem"]["row_groups"]), ("1.16.0", 3))

        with self.assertRaisesRegex(RuntimeError, "region has 5 rows, expected 6"):
            iceberg.assemble_manifest(inspected=inspected, **{**assemble, "expected_rows": {"lineitem": 100, "region": 6}})
        cases = [
            ("files do not split at l_orderkey = 50", lambda t: t["data_files"][1]["footer"].update(split_min=50)),
            ("read 49 NULL", lambda t: t["scan"].update(added_column_nulls=49)),
            ("scanned 99 rows of lineitem", lambda t: t["scan"].update(rows=99)),
            ("Spark committed", lambda t: t["snapshots"].pop(0)),
        ]
        for message, corrupt in cases:
            with self.subTest(message=message):
                broken = json.loads(json.dumps(inspected))
                corrupt(broken["tables"]["lineitem"])
                with self.assertRaisesRegex(RuntimeError, message):
                    iceberg.assemble_manifest(inspected=broken, **assemble)

    def test_fixture_router_calls_generate_raw_without_verification_dependency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_fixture_router.") as tmp:
            root = Path(tmp)
            true_root = fake_tpcgen_root(root, "/bin/true")
            tpch = run_cmd(
                [
                    str(FIXTURE_SH),
                    "tpch",
                    "generate",
                    "--scale",
                    "sf1",
                    "--out",
                    str(root / "router_tpch"),
                    "--variant",
                    "raw",
                    "--tpchgen-root",
                    str(true_root),
                    "--no-verify",
                ]
            )
            self.assertEqual(tpch.returncode, 0, tpch.stderr)
            self.assertIn("tpch parquet", tpch.stderr)

            tpcds = run_cmd(
                [
                    str(FIXTURE_SH),
                    "tpcds",
                    "generate",
                    "--scale",
                    "sf1",
                    "--out",
                    str(root / "router_tpcds"),
                    "--variant",
                    "raw",
                    "--tpchgen-root",
                    str(true_root),
                    "--no-verify",
                ]
            )
            self.assertEqual(tpcds.returncode, 0, tpcds.stderr)
            self.assertIn("tpcds parquet", tpcds.stderr)

    def test_fixture_router_exposes_read_only_dblp_ingest_help(self) -> None:
        result = run_cmd([str(FIXTURE_SH), "graph", "dblp-ingest", "--help"])

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--source-json", result.stdout)
        self.assertIn("--out-root", result.stdout)

    def test_force_flag_preserves_overwrite_behavior(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_fixture_force.") as tmp:
            root = Path(tmp)
            true_root = fake_tpcgen_root(root, "/bin/true")
            out_dir = Path(tmp) / "tpch_force"
            out_dir.mkdir()
            stale = out_dir / "stale.parquet"
            stale.write_bytes(b"stale")

            result = run_cmd(
                [
                    str(FIXTURE_SH),
                    "tpch",
                    "generate",
                    "--out",
                    str(out_dir),
                    "--variant",
                    "raw",
                    "--tpchgen-root",
                    str(true_root),
                    "--no-verify",
                    "--force",
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(stale.exists())

    def test_new_generator_entrypoints_remain_strict_by_default(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_fixture_strict.") as tmp:
            root = Path(tmp)
            true_root = fake_tpcgen_root(root, "/bin/true")

            tpch = run_cmd(
                [
                    sys.executable,
                    str(GEN_TPCH),
                    "--scale",
                    "1",
                    "--variant",
                    "raw",
                    "--out-root",
                    str(root / "tpch"),
                    "--tpchgen-root",
                    str(true_root),
                ]
            )
            self.assertNotEqual(tpch.returncode, 0)

            tpcds = run_cmd(
                [
                    sys.executable,
                    str(GEN_TPCDS),
                    "--scale",
                    "1",
                    "--variant",
                    "raw",
                    "--out-root",
                    str(root / "tpcds"),
                    "--tpchgen-root",
                    str(true_root),
                ]
            )
            self.assertNotEqual(tpcds.returncode, 0)

    def test_new_optimized_variant_reaches_backend_with_out_root(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_fixture_optimized.") as tmp:
            root = Path(tmp)
            false_root = fake_tpcgen_root(root, "/bin/false")

            tpch = run_cmd(
                [
                    sys.executable,
                    str(GEN_TPCH),
                    "--scale",
                    "1",
                    "--variant",
                    "optimized",
                    "--out-root",
                    str(root / "tpch"),
                    "--tpchgen-root",
                    str(false_root),
                    "--no-verify",
                    "--optimize-engine",
                    "duckdb",
                ]
            )
            self.assertNotEqual(tpch.returncode, 0)
            self.assertIn("tpch parquet", tpch.stderr)

            tpcds = run_cmd(
                [
                    sys.executable,
                    str(GEN_TPCDS),
                    "--scale",
                    "1",
                    "--variant",
                    "optimized",
                    "--out-root",
                    str(root / "tpcds"),
                    "--tpchgen-root",
                    str(false_root),
                    "--no-verify",
                ]
            )
            self.assertNotEqual(tpcds.returncode, 0)
            self.assertIn("tpcds parquet", tpcds.stderr)

    def test_fixture_router_new_optimized_variant_reaches_backend_with_out_root(self) -> None:
        with tempfile.TemporaryDirectory(prefix="algeon_fixture_router_optimized.") as tmp:
            root = Path(tmp)
            false_root = fake_tpcgen_root(root, "/bin/false")

            tpch = run_cmd(
                [
                    str(FIXTURE_SH),
                    "tpch",
                    "generate",
                    "--scale",
                    "1",
                    "--variant",
                    "optimized",
                    "--out-root",
                    str(root / "tpch"),
                    "--tpchgen-root",
                    str(false_root),
                    "--no-verify",
                    "--optimize-engine",
                    "duckdb",
                ]
            )
            self.assertNotEqual(tpch.returncode, 0)
            self.assertIn("tpch parquet", tpch.stderr)

            tpcds = run_cmd(
                [
                    str(FIXTURE_SH),
                    "tpcds",
                    "generate",
                    "--scale",
                    "1",
                    "--variant",
                    "optimized",
                    "--out-root",
                    str(root / "tpcds"),
                    "--tpchgen-root",
                    str(false_root),
                    "--no-verify",
                ]
            )
            self.assertNotEqual(tpcds.returncode, 0)
            self.assertIn("tpcds parquet", tpcds.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
