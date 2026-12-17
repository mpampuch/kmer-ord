"""Bin export streams records to disk and writes the same bytes as before.

The old export built one DataFrame per bin and wrote it at the end. These
tests rebuild that reference with pandas and compare it with the streamed
file, for FASTA, FASTQ and the mixed-quality fallback, at several thread
counts.
"""
import csv
import sqlite3

import pandas as pd
import pytest

from kmer_ord.dash import b2w
from kmer_ord.dash.b2w import reset_export_progress, run_bin_export, write_bin_sequences


def _make_db(path, n=47, qualities="all", full_header=True):
    """Small fasta table. ``qualities`` is 'all', 'mixed' or 'none' (no column)."""
    conn = sqlite3.connect(path)
    columns = ["header TEXT PRIMARY KEY"]
    if full_header:
        columns.append("full_header TEXT")
    columns.append("sequence TEXT")
    if qualities != "none":
        columns.append("qualities TEXT")
    conn.execute(f"CREATE TABLE fasta ({', '.join(columns)});")
    for i in range(n):
        row = [f"read{i:03d}"]
        if full_header:
            # Every seventh read has no full header and must fall back to header.
            row.append(None if i % 7 == 0 else f"read{i:03d} extra=info{i}")
        seq = "ACGT" * (i % 5 + 1)
        row.append(seq)
        if qualities == "all":
            row.append("I" * len(seq))
        elif qualities == "mixed":
            row.append(None if i == n - 2 else "I" * len(seq))
        conn.execute(f"INSERT INTO fasta VALUES ({', '.join('?' * len(row))});", row)
    conn.commit()
    conn.close()


def _bin(name="binA"):
    return {
        "bin_name": name,
        "coordinate_system": "umap",
        "polygon": [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        "filters": {},
    }


def _select_headers(monkeypatch, headers):
    def fake_spatial(db_path, coordinate_systems, polygons, feature_col=None, filter_values=None):
        return pd.DataFrame({"header": headers})

    monkeypatch.setattr(b2w, "efficient_spatialite_export", fake_spatial)


def _reference_file(db_path, headers, out_dir, chunk_size):
    """The file the pre-streaming implementation wrote for these headers."""
    conn = sqlite3.connect(db_path)
    cols = [row[1] for row in conn.execute("PRAGMA table_info(fasta);")]
    select = ["header", "sequence"]
    if "full_header" in cols:
        select.insert(1, "full_header")
    if "qualities" in cols:
        select.append("qualities")
    frames = []
    for start in range(0, len(headers), chunk_size):
        batch = headers[start:start + chunk_size]
        marks = ", ".join("?" * len(batch))
        frames.append(pd.read_sql_query(
            f"SELECT {', '.join(select)} FROM fasta WHERE header IN ({marks});", conn, params=batch
        ))
    conn.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    return write_bin_sequences(pd.concat(frames, ignore_index=True), str(out_dir), "binA")


@pytest.fixture(autouse=True)
def _clean_export_state():
    reset_export_progress()
    yield
    reset_export_progress()


@pytest.mark.parametrize("threads", [1, 2, 4])
@pytest.mark.parametrize("qualities,suffix", [("all", ".fastq"), ("none", ".fasta"), ("mixed", ".fasta")])
def test_streamed_file_matches_the_old_implementation(tmp_path, monkeypatch, threads, qualities, suffix):
    db = tmp_path / "db.sqlite"
    _make_db(db, qualities=qualities)
    # Not in primary-key order, so the test would notice a reordered writer.
    headers = [f"read{i:03d}" for i in (list(range(40, 47)) + list(range(0, 40, 3)))]
    _select_headers(monkeypatch, headers)

    reference = _reference_file(db, headers, tmp_path / "reference", chunk_size=4)
    assert reference.endswith(suffix)

    out = tmp_path / "bins"
    message = run_bin_export([_bin()], str(db), str(out), chunk_size=4, threads=threads)

    produced = out / f"binA{suffix}"
    assert produced.read_bytes() == open(reference, "rb").read()
    other = ".fasta" if suffix == ".fastq" else ".fastq"
    assert not (out / f"binA{other}").exists()
    assert not list(out.glob("*.partial"))
    assert ("FASTQ" if suffix == ".fastq" else "FASTA") in message


def test_missing_full_header_falls_back_to_header(tmp_path, monkeypatch):
    db = tmp_path / "db.sqlite"
    _make_db(db, n=8, qualities="none")
    _select_headers(monkeypatch, ["read000", "read001"])
    out = tmp_path / "bins"
    run_bin_export([_bin()], str(db), str(out), chunk_size=900, threads=1)
    assert (out / "binA.fasta").read_text() == ">read000\nACGT\n>read001 extra=info1\nACGTACGT\n"


def test_headers_absent_from_fasta_table_write_no_file(tmp_path, monkeypatch):
    db = tmp_path / "db.sqlite"
    _make_db(db, n=3)
    _select_headers(monkeypatch, ["not-there"])
    out = tmp_path / "bins"
    run_bin_export([_bin()], str(db), str(out), chunk_size=2, threads=2)
    assert (out / "binA.csv").exists()
    assert not (out / "binA.fastq").exists()
    assert not (out / "binA.fasta").exists()
    assert not list(out.glob("*.partial"))


def test_failed_export_leaves_no_partial_or_final_file(tmp_path, monkeypatch):
    db = tmp_path / "db.sqlite"
    _make_db(db, n=20)
    _select_headers(monkeypatch, [f"read{i:03d}" for i in range(20)])
    calls = {"n": 0}
    real_write = b2w._BinSequenceWriter.write_rows

    def failing_write(self, rows):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full")
        return real_write(self, rows)

    monkeypatch.setattr(b2w._BinSequenceWriter, "write_rows", failing_write)
    out = tmp_path / "bins"
    with pytest.raises(OSError, match="disk full"):
        run_bin_export([_bin()], str(db), str(out), chunk_size=4, threads=2)
    assert not list(out.glob("*.partial"))
    assert not (out / "binA.fastq").exists()


def test_reader_memory_window_is_bounded(tmp_path, monkeypatch):
    """No more than 2 x threads chunks may be read ahead of the writer."""
    db = tmp_path / "db.sqlite"
    _make_db(db, n=40)
    headers = [f"read{i:03d}" for i in range(40)]
    threads = 2
    in_flight = {"now": 0, "max": 0}
    real_execute = sqlite3.Connection.execute

    class Counting:
        def __init__(self, conn):
            self._conn = conn

        def cursor(self):
            return self._conn.cursor()

        def close(self):
            self._conn.close()

        def execute(self, query, params=()):
            in_flight["now"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["now"])
            return real_execute(self._conn, query, params)

    real_connection = b2w.get_connection
    monkeypatch.setattr(b2w, "get_connection", lambda path: Counting(real_connection(path)))
    seen = 0
    for _index, rows in b2w._iter_fasta_chunks(str(db), headers, 2, threads, "header, sequence"):
        seen += len(rows)
        # One chunk has just been handed over; the rest may still be queued.
        assert in_flight["now"] - (_index) <= 2 * threads
    assert seen == 40


def test_each_bin_gets_a_benchmark_row(tmp_path, monkeypatch):
    db = tmp_path / "db.sqlite"
    _make_db(db, n=10)
    _select_headers(monkeypatch, [f"read{i:03d}" for i in range(6)])
    out = tmp_path / "bins"
    run_bin_export([_bin("one"), _bin("two")], str(db), str(out), chunk_size=4, threads=1)

    with open(out / "benchmarking" / "benchmark_log.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    per_bin = [row for row in rows if row["stage_label"] == "bin_export_bin"]
    total = [row for row in rows if row["stage_label"] == "bin_export"]
    assert [row["input_rows"] for row in per_bin] == ["6", "6"]
    assert all(row["parent_label"] == "bin_export" for row in per_bin)
    assert "bin=one" in per_bin[0]["input_args"] and "bin=two" in per_bin[1]["input_args"]
    assert len(total) == 1 and total[0]["input_rows"] == "12"
    assert total[0]["script_name"] == "bin"
    assert (out / "benchmarking" / "benchmark_hr_log.tsv").exists()


def test_large_bin_logs_about_ten_progress_lines(tmp_path, monkeypatch):
    db = tmp_path / "db.sqlite"
    _make_db(db, n=400, qualities="none", full_header=False)
    _select_headers(monkeypatch, [f"read{i:03d}" for i in range(400)])
    out = tmp_path / "bins"
    run_bin_export([_bin()], str(db), str(out), chunk_size=1, threads=1)
    chunk_lines = [line for line in b2w.export_progress_history() if "fasta chunk" in line]
    assert 10 <= len(chunk_lines) <= 12
    assert "fasta chunk 1/400" in chunk_lines[0]
    assert "fasta chunk 400/400" in chunk_lines[-1]
    assert (out / "binA.fasta").read_text().count(">") == 400
