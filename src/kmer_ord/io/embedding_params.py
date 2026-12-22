"""Embedding hyperparameter records in the database and beside it.

kmer-ord writes a ``.params.json`` record beside every embedding it makes
(see kmer_ord.dr.params_record). Building the database copies the records of
the embeddings it stores into the ``embedding_params`` table, so a database
moved away from its project folder still says how each embedding was made.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from kmer_ord.dr.params_record import (
    RECORD_SUFFIX,
    read_params_record,
    record_for_embedding,
)

PARAMS_TABLE = "embedding_params"


def create_params_table(conn) -> None:
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {PARAMS_TABLE} (
            column_name TEXT PRIMARY KEY,
            method TEXT NOT NULL,
            normalisation TEXT,
            kind TEXT NOT NULL,
            params_json TEXT NOT NULL,
            source_file TEXT
        )"""
    )


def store_params_record(conn, column_name: str, record: dict, source_file=None) -> None:
    """Store one record under the coordinates column it describes."""
    create_params_table(conn)
    stored = {key: value for key, value in record.items() if key != "record_file"}
    conn.execute(
        f"INSERT OR REPLACE INTO {PARAMS_TABLE} VALUES (?, ?, ?, ?, ?, ?)",
        (
            column_name,
            str(record.get("method", "")),
            record.get("normalisation"),
            str(record.get("kind", "default")),
            json.dumps(stored, sort_keys=True),
            str(source_file) if source_file else record.get("record_file"),
        ),
    )


def default_records_beside(embedding_file) -> dict:
    """Default-embedding records of one normalisation, keyed by method.

    ``embedding_file`` is the merged embeddings TSV in ``dr/<normalisation>/``;
    each method's record is in ``dr/<normalisation>/<method>/``.
    """
    folder = Path(embedding_file).parent
    records = {}
    for path in sorted(folder.glob(f"*/*{RECORD_SUFFIX}")):
        record = read_params_record(path)
        if record is None or record.get("kind") != "default":
            continue
        record["record_file"] = str(path)
        records.setdefault(str(record["method"]).lower(), record)
    return records


def store_default_records(conn, embedding_files, columns) -> int:
    """Copy default-embedding records into the database.

    ``columns`` are the coordinates columns the database holds. The first
    embedding file that has a record for a column wins, matching how the
    coordinates themselves are merged. Returns the number stored.
    """
    create_params_table(conn)
    wanted = {str(column).lower(): column for column in columns}
    stored = set()
    for embedding_file in embedding_files:
        for method, record in default_records_beside(embedding_file).items():
            if method in wanted and method not in stored:
                store_params_record(conn, wanted[method], record)
                stored.add(method)
    conn.commit()
    return len(stored)


def params_in_db(conn) -> dict:
    """Records in the database, keyed by coordinates column."""
    try:
        rows = conn.execute(f"SELECT column_name, params_json FROM {PARAMS_TABLE}").fetchall()
    except sqlite3.OperationalError:
        return {}
    records = {}
    for column_name, params_json in rows:
        try:
            record = json.loads(params_json)
        except ValueError:
            continue
        if isinstance(record, dict):
            records[column_name] = record
    return records


def resolve_embedding_params(db_path, screen_root=None, screen_versions=None) -> dict:
    """Hyperparameter records the binner can show, keyed like its embeddings.

    A default embedding is keyed by its method (the coordinates column), a
    screened one by its version key. The database is asked first. Embeddings
    it has no record for are looked up in the record files under
    ``<screen_root>/dr`` (the database's own folder when not given). An
    embedding made before records existed has no entry.
    """
    db_path = Path(db_path)
    records = {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            records.update(params_in_db(conn))
        finally:
            conn.close()
    except sqlite3.Error:
        pass

    root = Path(screen_root) if screen_root else db_path.parent
    dr_root = root / "dr"
    if dr_root.is_dir():
        for path in sorted(dr_root.glob(f"*/*/*{RECORD_SUFFIX}")):
            record = read_params_record(path)
            if record is None or record.get("kind") != "default":
                continue
            records.setdefault(str(record["method"]).lower(), record)
    for key, version in (screen_versions or {}).items():
        if key in records or getattr(version, "path", None) is None:
            continue
        record = record_for_embedding(version.path)
        if record is not None:
            records[key] = record
    return records


def write_params_table(records: dict, embeddings, out_path) -> Path:
    """Write one row per embedding with its hyperparameters.

    ``embeddings`` lists the embedding keys to report, in order; one with no
    record gets a row saying so, so a missing record is visible.
    """
    from kmer_ord.dr.params_record import all_params, full_params_text, screened_axes_label

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["embedding", "kind", "method", "normalisation", "scale_requested",
               "scale_used", "screened_parameters", "all_settings", "library", "record"]
    lines = ["\t".join(columns)]
    for key in embeddings:
        record = records.get(key)
        if record is None:
            row = [key, "", "", "", "", "", "", "not recorded", "", ""]
        else:
            library = record.get("library") or {}
            params = dict(all_params(record))
            row = [
                key,
                record.get("kind") or "",
                record.get("method") or "",
                record.get("normalisation") or "",
                record.get("scale_requested") or "",
                record.get("scale_used") or "",
                screened_axes_label(record.get("method", ""), params).replace(" · ", ", "),
                ", ".join(f"{name}={params[name]}" for name in sorted(params)),
                " ".join(str(part) for part in (library.get("name"), library.get("version")) if part),
                record.get("embedding_file") or "",
            ]
        lines.append("\t".join(str(value) for value in row))
    out_path.write_text("\n".join(lines) + "\n")
    return out_path
