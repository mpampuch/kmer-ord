"""Every command writes a run log with a header and footer, and benchmark rows."""
import csv
import logging
import re

import pytest
from typer.testing import CliRunner

from kmer_ord.cli.main import app
from kmer_ord.utils.logging_utils import (
    enable_run_log,
    format_duration,
    info,
    mirror_logger_to_run_log,
)

_runner = CliRunner()
_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}  ")


def _benchmark_rows(output_dir):
    with open(output_dir / "benchmarking" / "benchmark_log.tsv") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_format_duration_is_readable():
    assert format_duration(0.04) == "0.0s"
    assert format_duration(4.25) == "4.2s"
    assert format_duration(59.94) == "59.9s"
    assert format_duration(61) == "1m 01s"
    assert format_duration(3723) == "1h 02m 03s"
    assert format_duration(None) == "N/A"
    assert format_duration("N/A") == "N/A"


def test_log_lines_carry_a_timestamp(tmp_path):
    path = tmp_path / "kmer-ord.log"
    enable_run_log(path)
    info("first")
    info("second")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert all(_STAMP.match(line) for line in lines)


def test_command_log_has_header_summary_and_total_benchmark_row(tmp_path):
    fasta = tmp_path / "reads.fa"
    fasta.write_text(">r1\nATGC\n")
    out = tmp_path / "out"

    result = _runner.invoke(app, ["fasta-stats", "-i", str(fasta), "-o", str(out)])
    assert result.exit_code == 0, result.output

    log = (out / "kmer-ord.log").read_text(encoding="utf-8")
    assert "kmer-ord fasta-stats: run information" in log
    assert "fasta-stats" in log and "CPUs available" in log
    assert log.index("run information") < log.index("Stats calculated") < log.index("kmer-ord fasta-stats: summary")
    assert "runtime" in log and "peak memory" in log
    assert re.search(r"status\s+ok", log)

    rows = _benchmark_rows(out)
    total = [row for row in rows if row["stage_label"] == "fasta-stats_total"]
    assert len(total) == 1
    assert total[0]["script_name"] == "fasta-stats"
    assert total[0]["status"] == "ok"
    # Stages inside the command keep N/A as their parent, as before.
    stage = [row for row in rows if row["stage_label"] == "fasta_convert"]
    assert stage and stage[0]["parent_label"] == "N/A"
    assert (out / "benchmarking" / "benchmark_hr_log.tsv").exists()


def test_failed_command_is_recorded_in_log_and_benchmark(tmp_path):
    db = tmp_path / "results" / "kmerord.sqlite"
    db.parent.mkdir()
    db.write_bytes(b"")
    result = _runner.invoke(app, ["inject", "--db", str(db), "-i", str(tmp_path / "missing.tsv")])
    assert result.exit_code != 0

    log = (db.parent / "kmer-ord.log").read_text(encoding="utf-8")
    assert "kmer-ord inject: run information" in log
    assert "kmer-ord inject: summary" in log
    assert "failed" in log
    total = [row for row in _benchmark_rows(db.parent) if row["stage_label"] == "inject_total"]
    assert len(total) == 1 and total[0]["status"] == "failed"


@pytest.mark.parametrize("command", ["visualise", "inject"])
def test_missing_database_does_not_create_its_folder(tmp_path, command):
    missing = tmp_path / "typo" / "kmerord.sqlite"
    args = [command, "--db", str(missing)]
    if command == "inject":
        args += ["-i", str(tmp_path / "x.tsv")]
    _runner.invoke(app, args)
    assert not missing.parent.exists()


def test_bin_rejects_a_missing_database_and_logs_it(tmp_path):
    out = tmp_path / "bins"
    result = _runner.invoke(app, ["bin", "--db", str(tmp_path / "nope.sqlite"), "-o", str(out)])
    assert result.exit_code != 0
    log = (out / "kmer-ord.log").read_text(encoding="utf-8")
    assert "Database not found" in log
    assert "failed" in log


def test_stdlib_logger_is_copied_into_the_run_log(tmp_path):
    path = tmp_path / "kmer-ord.log"
    enable_run_log(path)
    mirror_logger_to_run_log("kmerord-test-logger")
    mirror_logger_to_run_log("kmerord-test-logger")  # second call must not duplicate
    logging.getLogger("kmerord-test-logger").info('\x1b[36m127.0.0.1 "GET / HTTP/1.1" 200\x1b[0m')
    text = path.read_text(encoding="utf-8")
    assert text.count('"GET / HTTP/1.1" 200') == 1
    assert "\x1b[" not in text


def test_rejected_options_leave_no_output_folder(tmp_path):
    out = tmp_path / "out"
    result = _runner.invoke(app, ["project", "-i", "x.fa", "-o", str(out), "--pca-pre"])
    assert result.exit_code != 0
    assert not out.exists()


def test_rejected_options_keep_an_existing_folder(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "earlier-result.txt").write_text("keep me")
    result = _runner.invoke(app, ["project", "-i", "x.fa", "-o", str(out), "--pca-pre"])
    assert result.exit_code != 0
    assert (out / "earlier-result.txt").read_text() == "keep me"
