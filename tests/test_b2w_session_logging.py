"""The binner logs its banner and each user action, and benchmarks them."""
import csv
import sqlite3

import pandas as pd
import pytest

from kmer_ord.dash import b2w
from kmer_ord.utils.logging_utils import enable_run_log


def test_banner_reaches_the_run_log(tmp_path):
    path = tmp_path / "kmer-ord.log"
    enable_run_log(path)
    b2w.print_banner(host="10.0.0.5", port=8123)
    text = path.read_text(encoding="utf-8")
    assert "BIN2WIN" in text
    assert "http://10.0.0.5:8123/" in text


def test_action_is_logged_in_plain_words_and_benchmarked(tmp_path, monkeypatch):
    monkeypatch.setattr(b2w, "output_dir_default", str(tmp_path), raising=False)
    monkeypatch.setattr(b2w, "GLOBAL_DB_PATH", str(tmp_path / "db.sqlite"), raising=False)
    path = tmp_path / "kmer-ord.log"
    enable_run_log(path)

    @b2w._logged_action("bin_operation", "Bin operation")
    def inspect():
        b2w._note_action(label="bin_inspect", title="Bin inspected", embedding="pacmap", rows=42)
        return "ok"

    assert inspect() == "ok"
    text = path.read_text(encoding="utf-8")
    assert "Bin inspected: embedding=pacmap, rows=42, done in" in text

    with open(tmp_path / "benchmarking" / "benchmark_log.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows[-1]["stage_label"] == "bin_inspect"
    assert rows[-1]["input_rows"] == "42"
    assert rows[-1]["script_name"] == "bin"
    assert "embedding=pacmap" in rows[-1]["input_args"]


def test_failed_action_is_logged_and_reraised(tmp_path, monkeypatch):
    monkeypatch.setattr(b2w, "output_dir_default", str(tmp_path), raising=False)
    monkeypatch.setattr(b2w, "GLOBAL_DB_PATH", str(tmp_path / "db.sqlite"), raising=False)
    path = tmp_path / "kmer-ord.log"
    enable_run_log(path)

    @b2w._logged_action("bin_plot_update", "Plot update")
    def broken():
        raise ValueError("no such column")

    with pytest.raises(ValueError):
        broken()
    assert "Plot update: failed: no such column" in path.read_text(encoding="utf-8")
    with open(tmp_path / "benchmarking" / "benchmark_log.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows[-1]["status"] == "failed"


def _spatialite_db(path, n=60):
    conn = b2w.get_connection(str(path))
    try:
        conn.execute("SELECT InitSpatialMetaData(1);")
    except sqlite3.OperationalError:
        conn.close()
        pytest.skip("mod_spatialite is not available")
    conn.execute(
        "CREATE TABLE features (sequence_id TEXT PRIMARY KEY, GC_Content REAL, "
        "Length INTEGER, class_combined TEXT);"
    )
    conn.execute("CREATE TABLE coordinates (sequence_id TEXT PRIMARY KEY);")
    for method in ("umap", "pacmap"):
        conn.execute(f"SELECT AddGeometryColumn('coordinates', '{method}', 0, 'POINT', 'XY');")
    for i in range(n):
        gc = None if i % 11 == 0 else 0.2 + (i % 13) * 0.05
        label = None if i % 9 == 0 else ("bacteria", "eukarya", "plastid")[i % 3]
        conn.execute("INSERT INTO features VALUES (?, ?, ?, ?);", (f"r{i:03d}", gc, 1000 + i * 37, label))
    # Inserted in a different order from features, so row order must come
    # from one place for the cached columns to line up.
    for i in reversed(range(n)):
        conn.execute(
            "INSERT INTO coordinates (sequence_id, umap, pacmap) VALUES (?, MakePoint(?, ?), MakePoint(?, ?));",
            (f"r{i:03d}", i * 0.5, i * -0.25, 100 - i, i % 7),
        )
    conn.commit()
    conn.close()


_FILTERS = [
    None,
    {"GC_Content": {"min": 0.3, "max": None, "cat": []}},
    {"GC_Content": {"min": 0.25, "max": 0.6, "cat": []}, "Length": {"min": None, "max": 2500, "cat": []}},
    {"class_combined": {"min": None, "max": None, "cat": ["bacteria", "plastid"]}},
    {"class_combined": {"min": None, "max": None, "cat": ["eukarya"]},
     "GC_Content": {"min": None, "max": 0.5, "cat": []}},
    {"GC_Content": {"min": 5.0, "max": None, "cat": []}},  # matches nothing
]


@pytest.mark.parametrize("filters", _FILTERS)
@pytest.mark.parametrize("features", [None, ["GC_Content"], ["class_combined", "Length"], [b2w.DENSITY_FEATURE]])
def test_cached_coordinates_match_the_sql_query(tmp_path, monkeypatch, filters, features):
    db = tmp_path / "db.sqlite"
    _spatialite_db(db)
    monkeypatch.setattr(b2w, "CLUSTER_COLS", [])
    b2w._coordinate_cache.clear()

    systems = ["umap", "pacmap"]
    expected = b2w._load_coordinates_sql(str(db), systems, features, filters)
    # Twice: the first call fills the cache, the second is served from it.
    for _ in range(2):
        monkeypatch.setattr(b2w, "COORDINATE_CACHE_ENABLED", True)
        cached = b2w.load_coordinates_from_db(str(db), systems, features, filters)
        assert sorted(cached.columns) == sorted(expected.columns)
        left = expected.sort_values("header").reset_index(drop=True)[sorted(expected.columns)]
        right = cached.sort_values("header").reset_index(drop=True)[sorted(expected.columns)]
        pd.testing.assert_frame_equal(left, right, check_dtype=False)
    assert list(cached.index) == list(range(len(cached)))
    b2w._coordinate_cache.clear()


def test_cache_is_not_queried_twice_for_the_same_columns(tmp_path, monkeypatch):
    db = tmp_path / "db.sqlite"
    _spatialite_db(db)
    monkeypatch.setattr(b2w, "CLUSTER_COLS", [])
    monkeypatch.setattr(b2w, "COORDINATE_CACHE_ENABLED", True)
    b2w._coordinate_cache.clear()

    b2w.load_coordinates_from_db(str(db), ["umap"], ["GC_Content"], None)
    calls = {"n": 0}
    real = b2w.pd.read_sql_query

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(b2w.pd, "read_sql_query", counting)
    b2w.load_coordinates_from_db(str(db), ["umap"], ["GC_Content"], {"GC_Content": {"min": 0.3, "max": None, "cat": []}})
    assert calls["n"] == 0
    b2w.load_coordinates_from_db(str(db), ["umap", "pacmap"], ["GC_Content"], None)
    assert calls["n"] == 1  # only the new embedding is read
    b2w._coordinate_cache.clear()


def test_cache_failure_falls_back_to_sql(tmp_path, monkeypatch):
    db = tmp_path / "db.sqlite"
    _spatialite_db(db)
    monkeypatch.setattr(b2w, "CLUSTER_COLS", [])
    monkeypatch.setattr(b2w, "COORDINATE_CACHE_ENABLED", True)
    monkeypatch.setattr(b2w, "_cache_fallback_warned", False)
    b2w._coordinate_cache.clear()

    def broken(*args, **kwargs):
        raise RuntimeError("cache broke")

    monkeypatch.setattr(b2w._coordinate_cache, "frame", broken)
    df = b2w.load_coordinates_from_db(str(db), ["umap"], None, None)
    assert len(df) == 60
    b2w._coordinate_cache.clear()
