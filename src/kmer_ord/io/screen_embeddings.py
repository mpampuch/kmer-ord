"""Parameter-screen embeddings: find them, read them, and import them into the database.

``--screen_params`` writes one 2D embedding per hyperparameter combination to
``dr/<normalisation>/<method>/parameter_screen/`` with a ``manifest.tsv``. The
database only holds each method's default embedding.

A screened embedding ("version") can be used from two places:

* its TSV, read on demand and matched to the database reads by sequence id;
* the database, after ``import_screen_versions`` has written it as an indexed
  POINT column of ``coordinates`` and listed it in ``screen_embeddings``.

Either way a version is addressed by ``ScreenVersion.key``, which is also the
column name used in the database.
"""
from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from kmer_ord.dr.params_record import record_for_embedding, record_path_for
from kmer_ord.io.embedding_params import store_params_record
from kmer_ord.utils.logging_utils import info, warn

SCREEN_TABLE = "screen_embeddings"
_KEY_UNSAFE = re.compile(r"[^A-Za-z0-9_]")
# Columns written per UPDATE statement, and rows per executemany call. A pass
# rewrites every row of ``coordinates``, and rows grow with each pass, so a
# screen is written in as few passes as possible: 25 columns per pass took
# 26 minutes for 70 versions of 437k reads, most of it in the later passes.
# 100 columns is 201 bound values, under SQLite's oldest limit of 999.
_IMPORT_COLUMNS_PER_PASS = 100
_IMPORT_ROWS_PER_CHUNK = 20000


def _token(value) -> str:
    """Axis value as written in labels: 10, 0.1, 2 (never 10.0)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _key_part(text: str) -> str:
    return _KEY_UNSAFE.sub("_", str(text).replace(".", "p").replace("-", "m"))


@dataclass(frozen=True)
class ScreenVersion:
    """One screened embedding of one method."""
    key: str
    method: str
    normalisation: str
    axis1_name: str
    axis1_value: str
    axis2_name: str
    axis2_value: str
    path: Path | None = None
    in_db: bool = False

    @property
    def label(self) -> str:
        """Hyperparameters only, e.g. ``n_neighbors=10 · FP_ratio=0.1``."""
        return f"{self.axis1_name}={self.axis1_value} · {self.axis2_name}={self.axis2_value}"

    @property
    def sort_key(self):
        def number(value):
            try:
                return (0, float(value))
            except (TypeError, ValueError):
                return (1, str(value))
        return (self.method, self.normalisation, number(self.axis1_value), number(self.axis2_value))


def screen_version_key(method, normalisation, axis1_name, axis1_value, axis2_name, axis2_value) -> str:
    """Identifier of a version; safe as an SQL column name and a Dash id."""
    return "__".join([
        _key_part(method),
        _key_part(normalisation),
        f"{_key_part(axis1_name)}_{_key_part(_token(axis1_value))}",
        f"{_key_part(axis2_name)}_{_key_part(_token(axis2_value))}",
    ])


def screen_root_for(db_path, screen_root=None) -> Path:
    """Folder holding ``dr/``: the given root, else the database's folder."""
    return Path(screen_root) if screen_root else Path(db_path).resolve().parent


def discover_screen_versions(screen_root) -> list[ScreenVersion]:
    """Versions found as TSV files under ``<screen_root>/dr/*/*/parameter_screen``."""
    from kmer_ord.vis.embedding_plots import load_screen_panels

    dr_root = Path(screen_root) / "dr"
    if not dr_root.is_dir():
        return []
    versions = {}
    for screen_dir in sorted(path for path in dr_root.glob("*/*/parameter_screen") if path.is_dir()):
        method = screen_dir.parent.name
        normalisation = screen_dir.parent.parent.name
        for panel in load_screen_panels(screen_dir, method):
            version = ScreenVersion(
                key=screen_version_key(
                    method, normalisation,
                    panel["axis1_name"], panel["axis1_value"],
                    panel["axis2_name"], panel["axis2_value"],
                ),
                method=method,
                normalisation=normalisation,
                axis1_name=str(panel["axis1_name"]),
                axis1_value=_token(panel["axis1_value"]),
                axis2_name=str(panel["axis2_name"]),
                axis2_value=_token(panel["axis2_value"]),
                path=Path(panel["path"]),
            )
            if version.key in versions:
                warn(f"Parameter screen: {version.path.name} repeats {version.key}; keeping the first file.")
                continue
            versions[version.key] = version
    return sorted(versions.values(), key=lambda version: version.sort_key)


def _table_exists(conn, name) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _coordinate_columns(conn) -> list[str]:
    return [row[1] for row in conn.execute("PRAGMA table_info(coordinates)").fetchall()]


def screen_versions_in_db(conn) -> list[ScreenVersion]:
    """Versions already imported into this database."""
    if not _table_exists(conn, SCREEN_TABLE):
        return []
    columns = set(_coordinate_columns(conn))
    versions = []
    rows = conn.execute(
        f"SELECT column_name, method, normalisation, axis1_name, axis1_value, "
        f"axis2_name, axis2_value, source_file FROM {SCREEN_TABLE}"
    ).fetchall()
    for row in rows:
        key = row[0]
        if key not in columns:
            continue  # listed but never written; treat as not imported
        versions.append(ScreenVersion(
            key=key, method=row[1], normalisation=row[2],
            axis1_name=row[3], axis1_value=row[4],
            axis2_name=row[5], axis2_value=row[6],
            path=Path(row[7]) if row[7] else None,
            in_db=True,
        ))
    return sorted(versions, key=lambda version: version.sort_key)


def screen_column_names(conn) -> set[str]:
    """Names of the ``coordinates`` columns that are screened versions."""
    return {version.key for version in screen_versions_in_db(conn)}


def resolve_screen_versions(db_path, screen_root=None) -> dict[str, ScreenVersion]:
    """Every version usable with this database, keyed by ``ScreenVersion.key``.

    A version in the database is used from there. One that is only a TSV is
    read on demand.
    """
    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    try:
        in_db = {version.key: version for version in screen_versions_in_db(conn)}
    finally:
        conn.close()
    resolved = {}
    for version in discover_screen_versions(screen_root_for(db_path, screen_root)):
        resolved[version.key] = replace(version, in_db=version.key in in_db)
    for key, version in in_db.items():
        if key not in resolved:
            # Imported earlier; the TSV has since been moved or removed.
            resolved[key] = replace(version, path=None)
    return dict(sorted(resolved.items(), key=lambda item: item[1].sort_key))


def read_screen_tsv(path) -> pd.DataFrame:
    """Columns ``sequence_id`` (str), ``x``, ``y`` (float32) of one screened embedding."""
    header = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
    if "sequence_id" not in header:
        raise ValueError(f"{Path(path).name} has no sequence_id column")
    coordinate_columns = [column for column in header if column != "sequence_id"]
    if len(coordinate_columns) != 2:
        raise ValueError(
            f"{Path(path).name} has {len(coordinate_columns)} coordinate columns; "
            "only 2D screened embeddings are supported"
        )
    df = pd.read_csv(
        path, sep="\t",
        dtype={"sequence_id": str, coordinate_columns[0]: "float32", coordinate_columns[1]: "float32"},
    )
    return df.rename(columns={coordinate_columns[0]: "x", coordinate_columns[1]: "y"})


def align_screen_coordinates(df: pd.DataFrame, headers, name: str = "screened embedding",
                             require_all: bool = False):
    """x and y of ``df`` in the order of ``headers`` (float32 arrays).

    A read that the TSV does not list gets NaN, so it is drawn nowhere and can
    never fall inside a bin. ``require_all`` turns that into an error.
    """
    headers = pd.Series(headers, dtype=str).reset_index(drop=True)
    ids = df["sequence_id"]
    if len(ids) == len(headers) and (ids.to_numpy() == headers.to_numpy()).all():
        return df["x"].to_numpy(dtype="float32"), df["y"].to_numpy(dtype="float32")
    if ids.duplicated().any():
        raise ValueError(f"{name} lists a sequence id more than once")
    indexed = df.set_index("sequence_id")[["x", "y"]].reindex(headers.to_numpy())
    missing = int(indexed["x"].isna().sum())
    if missing == len(headers):
        raise ValueError(f"{name} shares no sequence ids with the database")
    if missing:
        if require_all:
            raise ValueError(f"{name} is missing {missing:,} of the database's {len(headers):,} reads")
        warn(f"{name}: {missing:,} of {len(headers):,} database reads are not in the file and are not drawn.")
    return indexed["x"].to_numpy(dtype="float32"), indexed["y"].to_numpy(dtype="float32")


def load_screen_coordinates(version: ScreenVersion, headers, require_all: bool = False):
    """x and y (float32) of a TSV-backed version, in the order of ``headers``."""
    if version.path is None or not Path(version.path).is_file():
        raise FileNotFoundError(f"Screened embedding file not found for {version.key}")
    return align_screen_coordinates(
        read_screen_tsv(version.path), headers, name=Path(version.path).name, require_all=require_all
    )


def _spatialite_connection(db_path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    try:
        conn.execute("SELECT load_extension('mod_spatialite');")
    except sqlite3.OperationalError as exc:
        conn.close()
        raise RuntimeError(f"Could not load SpatiaLite: {exc}")
    return conn


def _create_screen_table(conn) -> None:
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {SCREEN_TABLE} (
            column_name TEXT PRIMARY KEY,
            method TEXT NOT NULL,
            normalisation TEXT NOT NULL,
            axis1_name TEXT NOT NULL,
            axis1_value TEXT NOT NULL,
            axis2_name TEXT NOT NULL,
            axis2_value TEXT NOT NULL,
            source_file TEXT,
            imported_at TEXT
        )"""
    )


def _import_pass(conn, versions, headers, rowids) -> None:
    """Write one group of versions in a single pass over ``coordinates``.

    The columns are added as plain columns, filled, and only then registered
    as geometry. Registering first would fire SpatiaLite's per-column update
    triggers for every row of every version.
    """
    arrays = []
    for version in versions:
        x, y = load_screen_coordinates(version, headers, require_all=True)
        arrays.extend([x, y])   # float32 here; tolist() below yields Python floats

    for version in versions:
        conn.execute(f'ALTER TABLE coordinates ADD COLUMN "{version.key}" POINT')
    assignments = ", ".join(f'"{version.key}" = MakePoint(?, ?, 0)' for version in versions)
    statement = f"UPDATE coordinates SET {assignments} WHERE rowid = ?"
    for start in range(0, len(rowids), _IMPORT_ROWS_PER_CHUNK):
        stop = start + _IMPORT_ROWS_PER_CHUNK
        columns = [array[start:stop].tolist() for array in arrays]
        columns.append(rowids[start:stop].tolist())
        conn.executemany(statement, zip(*columns))

    for version in versions:
        recovered = conn.execute(
            "SELECT RecoverGeometryColumn('coordinates', ?, 0, 'POINT', 'XY')", (version.key,)
        ).fetchone()[0]
        if recovered != 1:
            raise RuntimeError(f"SpatiaLite did not accept column {version.key} as POINT geometry")
        indexed = conn.execute(
            "SELECT CreateSpatialIndex('coordinates', ?)", (version.key,)
        ).fetchone()[0]
        if indexed != 1:
            raise RuntimeError(f"SpatiaLite could not index column {version.key}")
        conn.execute(
            f"INSERT OR REPLACE INTO {SCREEN_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
            (version.key, version.method, version.normalisation,
             version.axis1_name, version.axis1_value,
             version.axis2_name, version.axis2_value,
             str(version.path) if version.path else None),
        )
        # The version's full hyperparameter record, when kmer-ord wrote one.
        record = record_for_embedding(version.path) if version.path else None
        if record is not None:
            store_params_record(conn, version.key, record, source_file=record_path_for(version.path))


def import_screen_versions(db_path, screen_root=None, versions=None, report=info) -> dict:
    """Write screened embeddings into the database as indexed POINT columns.

    Versions already in the database are skipped, so the call can be repeated.
    Each pass (a group of versions) is one transaction: it is written in full
    or not at all. A TSV whose reads do not match the database is refused.

    Returns counts, the elapsed seconds and the database size before and after.
    """
    db_path = Path(db_path)
    if versions is None:
        versions = discover_screen_versions(screen_root_for(db_path, screen_root))
    started = time.perf_counter()
    size_before = os.path.getsize(db_path)
    summary = {"found": len(versions), "imported": 0, "already_in_db": 0, "failed": 0}

    conn = _spatialite_connection(db_path)
    try:
        conn.execute("PRAGMA cache_size = -500000")
        existing = set(_coordinate_columns(conn))
        registered = screen_column_names(conn)
        todo = []
        for version in versions:
            if version.key in registered:
                summary["already_in_db"] += 1
            elif version.key in existing:
                warn(f"Parameter screen: column {version.key} exists but is not registered; skipping it.")
                summary["failed"] += 1
            else:
                todo.append(version)
        if not todo:
            return _finish_import(summary, started, size_before, db_path)

        ids = pd.read_sql_query("SELECT rowid AS rowid, sequence_id FROM coordinates ORDER BY rowid", conn)
        headers = ids["sequence_id"].astype(str)
        rowids = ids["rowid"].to_numpy()
        report(
            f"Parameter screen: importing {len(todo)} embedding version(s) "
            f"for {len(headers):,} reads into {db_path.name}"
        )
        for start in range(0, len(todo), _IMPORT_COLUMNS_PER_PASS):
            group = todo[start:start + _IMPORT_COLUMNS_PER_PASS]
            pass_started = time.perf_counter()
            try:
                conn.execute("BEGIN")
                _create_screen_table(conn)
                _import_pass(conn, group, headers, rowids)
                conn.commit()
            except Exception as exc:
                conn.rollback()
                summary["failed"] += len(group)
                warn(
                    f"Parameter screen: {len(group)} version(s) starting at {group[0].key} "
                    f"were not imported ({type(exc).__name__}: {exc})"
                )
                continue
            summary["imported"] += len(group)
            report(
                f"Parameter screen: imported {summary['imported']}/{len(todo)} "
                f"(last {len(group)} in {time.perf_counter() - pass_started:.0f}s)"
            )
    finally:
        conn.close()
    return _finish_import(summary, started, size_before, db_path)


def _finish_import(summary, started, size_before, db_path) -> dict:
    summary["seconds"] = time.perf_counter() - started
    summary["bytes_before"] = size_before
    summary["bytes_after"] = os.path.getsize(db_path)
    return summary
