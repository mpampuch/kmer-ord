import sys
import dash
from dash import dcc, html, Input, Output, State, ctx, ALL, MATCH
import dash_bootstrap_components as dbc
import pandas as pd
import contextlib
import copy
import functools
import os
import sqlite3
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import plotly.graph_objects as go
import datashader as ds
import datashader.transfer_functions as tf
from colorcet import fire
import numpy as np
from dash import dash_table
import matplotlib.colors
import matplotlib.pyplot as plt
import io
from PIL import Image
import argparse
from math import ceil
from matplotlib.path import Path

from kmer_ord.vis.categorical_palettes import (
    DEFAULT_CATEGORICAL_PALETTE,
    HIGHLIGHT_DARK,
    categorical_hex_colors,
)
from kmer_ord.vis.embedding_plots import NA_COLOR, NA_LABEL
from kmer_ord.vis.highlight_plots import (
    POINT_ALPHA,
    RDNA_PREFIX,
    highlight_groups,
    rdna_columns,
)
from kmer_ord.dr.params_record import all_params, full_params_text, screened_axes_label
from kmer_ord.io.embedding_params import resolve_embedding_params
from kmer_ord.io.screen_embeddings import (
    import_screen_versions,
    load_screen_coordinates,
    resolve_screen_versions,
    screen_column_names,
)
from kmer_ord.utils.benchmark import BenchmarkTimer, format_bytes
from kmer_ord.utils.logging_utils import (
    console,
    format_duration,
    info,
    mirror_logger_to_run_log,
    section,
    warn,
)

def run_dash_app(db_path: str, output_dir: str, host="127.0.0.1", port=8050,
                 threads: int = 1, export_chunk_size: int | None = None,
                 cache: bool = True, screen_root=None, import_screen: bool = False):
    global GLOBAL_DB_PATH, output_dir_default
    global EXPORT_THREADS, EXPORT_CHUNK_SIZE, COORDINATE_CACHE_ENABLED
    GLOBAL_DB_PATH = db_path
    output_dir_default = output_dir
    EXPORT_THREADS = max(1, int(threads or 1))
    EXPORT_CHUNK_SIZE = _clamp_chunk_size(export_chunk_size)
    COORDINATE_CACHE_ENABLED = bool(cache)
    _coordinate_cache.clear()

    if import_screen:
        # Before anything reads the database: the import adds columns to it.
        with _session_timer("bin_import_screen", output_dir, db_path):
            _log_screen_import(import_screen_versions(db_path, screen_root))
    set_screen_versions(resolve_screen_versions(db_path, screen_root))
    set_embedding_params(resolve_embedding_params(db_path, screen_root, SCREEN_VERSIONS))

    # Request lines go to stderr through the werkzeug logger. Copy them into
    # kmer-ord.log too, so the log records what the session actually did.
    mirror_logger_to_run_log("werkzeug")

    with _session_timer("bin_startup", output_dir, db_path):
        initialise_app_state()
    app.layout = build_layout()

    print_banner(host=host, port=port)
    _log_session_settings(db_path, output_dir, host, port)

    # Interval requests must be served while export runs on a background thread.
    # Without threaded=True a one-thread server holds the export POST and the
    # status strip stays on "Export started…" until the file write finishes.
    app.run(host=host, port=port, debug=False, threaded=True)


# Screened embedding versions usable in this session, keyed by ScreenVersion.key.
# A key is used wherever a coordinate-system name is: panel ids, bins, columns.
SCREEN_VERSIONS = {}


def set_screen_versions(versions) -> None:
    global SCREEN_VERSIONS
    SCREEN_VERSIONS = dict(versions or {})


# Hyperparameter records of the embeddings, keyed like SCREEN_VERSIONS plus
# one entry per default embedding under its method name. An embedding made
# before kmer-ord wrote records has no entry.
EMBEDDING_PARAMS = {}

PARAMS_NOT_RECORDED = "hyperparameters not recorded"


def set_embedding_params(records) -> None:
    global EMBEDDING_PARAMS
    EMBEDDING_PARAMS = dict(records or {})


def default_option_label(method) -> str:
    """Picker entry of a method's default embedding, naming its screened parameters.

    ``default (n_neighbors=200 · FP_ratio=5)`` when a record exists. A method
    with no screened parameters is plain ``default``. Without a record the
    values are unknown and the entry says so.
    """
    record = EMBEDDING_PARAMS.get(method)
    if record is None:
        return "default (not recorded)"
    axes = screened_axes_label(method, all_params(record))
    return f"default ({axes})" if axes else "default"


def embedding_params_text(coordinate_system) -> str:
    """Every recorded setting of an embedding on one line, for hover text and logs."""
    text = full_params_text(EMBEDDING_PARAMS.get(coordinate_system))
    return text or PARAMS_NOT_RECORDED


def _is_tsv_version(coordinate_system) -> bool:
    """True for a screened version that is read from its TSV, not the database."""
    version = SCREEN_VERSIONS.get(coordinate_system)
    return version is not None and not version.in_db


def coordinate_system_label(coordinate_system) -> str:
    """Name shown for an embedding: the method, plus hyperparameters for a screened version."""
    version = SCREEN_VERSIONS.get(coordinate_system)
    if version is None:
        if coordinate_system in EMBEDDING_PARAMS:
            return f"{coordinate_system} · {default_option_label(coordinate_system)}"
        return str(coordinate_system)
    return f"{version.method} · {_screen_version_option_label(version)}"


def _screen_version_option_label(version) -> str:
    """Hyperparameters; the normalisation is named only when a method has several."""
    normalisations = {
        other.normalisation for other in SCREEN_VERSIONS.values() if other.method == version.method
    }
    if len(normalisations) > 1:
        return f"{version.normalisation} · {version.label}"
    return version.label


def screen_versions_by_method() -> dict:
    grouped = {}
    for version in SCREEN_VERSIONS.values():
        grouped.setdefault(version.method, []).append(version)
    return grouped


def effective_coordinate_systems(selected_methods, version_values=None, version_ids=None) -> list:
    """Embeddings to draw: for each selected method, its chosen versions.

    ``version_values``/``version_ids`` are the per-method Hyperparameters
    dropdowns. A method without a screen, or with nothing chosen, gives its
    default embedding, so a database without a screen behaves as before.
    """
    if not selected_methods:
        return []
    if isinstance(selected_methods, str):
        selected_methods = [selected_methods]
    chosen = {}
    for value, component_id in zip(version_values or [], version_ids or []):
        if isinstance(value, str):
            value = [value]
        chosen[component_id["method"]] = [item for item in (value or []) if item]
    systems = []
    for method in selected_methods:
        picks = [
            pick for pick in chosen.get(method, [])
            if pick == method or (pick in SCREEN_VERSIONS and SCREEN_VERSIONS[pick].method == method)
        ]
        for pick in picks or [method]:
            if pick not in systems:
                systems.append(pick)
    return systems


def _log_screen_import(summary) -> None:
    grown = summary["bytes_after"] - summary["bytes_before"]
    info(
        f"Parameter screen import: {summary['imported']} imported, "
        f"{summary['already_in_db']} already in the database, {summary['failed']} failed, "
        f"in {format_duration(summary['seconds'])}; database grew by {format_bytes(max(grown, 0))}"
    )


def _clamp_chunk_size(chunk_size) -> int:
    """Reads fetched per SQL query, kept under SQLite's bound-variable limit."""
    if chunk_size is None:
        return FASTA_EXPORT_CHUNK_SIZE
    chunk_size = int(chunk_size)
    # 999 variables before SQLite 3.32, 32766 from then on.
    limit = 30000 if sqlite3.sqlite_version_info >= (3, 32, 0) else 900
    if chunk_size < 1 or chunk_size > limit:
        clamped = min(max(chunk_size, 1), limit)
        warn(f"--export-chunk-size {chunk_size} is outside 1-{limit}; using {clamped}.")
        return clamped
    return chunk_size


def _log_session_settings(db_path, output_dir, host, port):
    section("Binner session")
    try:
        db_size = format_bytes(os.path.getsize(db_path))
    except OSError:
        db_size = "unknown size"
    info(f"database      {db_path} ({db_size})")
    info(f"reads         {nr_reads:,}")
    default_systems = get_available_coordinate_systems(db_path)
    info(f"embeddings    {', '.join(default_systems) or 'none'}")
    for method in default_systems:
        info(f"  {method:<11} {embedding_params_text(method)}")
    if SCREEN_VERSIONS:
        in_db = sum(1 for version in SCREEN_VERSIONS.values() if version.in_db)
        per_method = ", ".join(
            f"{method} {len(versions)}" for method, versions in sorted(screen_versions_by_method().items())
        )
        info(
            f"screen        {len(SCREEN_VERSIONS)} versions ({per_method}); "
            f"{in_db} in the database, {len(SCREEN_VERSIONS) - in_db} read from TSV"
        )
    info(f"output        {output_dir}")
    info(f"export        {EXPORT_THREADS} reader thread(s), {EXPORT_CHUNK_SIZE} reads per chunk")
    info(f"plot cache    {'on' if COORDINATE_CACHE_ENABLED else 'off'}")
    info(f"address       http://{host}:{port}/")
    info("Stop the session with Ctrl+C.")


def print_banner(host="127.0.0.1", port=8050):
    title = "BIN2WIN"
    subtitle = "INTERACTIVE BINNER v1.0"

    padding = 4
    inner_width = len(title) + padding * 2
    border = "#" * (inner_width + 2)  # +2 for the side '#'

    line_title = "#{}#".format(
        (" " * padding + title + " " * padding).center(inner_width)
    )

    lines = []
    lines.append("")
    lines.append(border)
    lines.append(line_title)
    lines.append(border)
    lines.append(subtitle.center(len(border)))
    lines.append("")
    lines.append(f"Please view the GUI at http://{host}:{port}/")
    lines.append("")

    # Through the shared console, not sys.stdout, so the banner also lands in
    # kmer-ord.log. Written straight to stdout it never reached the log.
    for line in lines:
        console.print(line, markup=False, highlight=False)


# ---- runtime globals (set at runtime) ----
#GLOBAL_DB_PATH = None
#output_dir_default = None

#feature_info = None
#sidebar = None
#nr_reads = None
#nr_ordinations = None
#count_badges = None

CLUSTER_COLS = []   # column names from the clustering table (populated at init)

# Set by run_dash_app from the command line.
EXPORT_THREADS = 1
EXPORT_CHUNK_SIZE = 900
COORDINATE_CACHE_ENABLED = True


class _NullTimer:
    """Stands in for BenchmarkTimer when there is no session output folder."""

    input_args = None
    label = None

    def record_input_shape(self, n_rows, n_cols):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _session_timer(label, output_dir=None, db_path=None, input_args=None):
    """BenchmarkTimer writing to ``<output_dir>/benchmarking`` for this session.

    The binner had no benchmark rows at all. Start-up, every plot update, every
    inspect and every exported bin now get one, in the same files and format as
    the other commands.
    """
    if output_dir is None:
        output_dir = globals().get("output_dir_default")
    if db_path is None:
        db_path = globals().get("GLOBAL_DB_PATH")
    if not output_dir:
        return _NullTimer()
    try:
        return BenchmarkTimer(
            label=label,
            log_dir=os.path.join(str(output_dir), "benchmarking"),
            script_name="bin",
            input_file=db_path,
            input_args=input_args,
        )
    except OSError:
        return _NullTimer()


_action_state = threading.local()


def _note_action(**details):
    """Attach details to the user action being handled on this thread."""
    notes = getattr(_action_state, "notes", None)
    if notes is not None:
        notes.update(details)


def _format_action_notes(notes) -> str:
    return ", ".join(
        f"{key}={value}" for key, value in notes.items()
        if key not in ("label", "title") and value not in (None, "", [])
    )


def _logged_action(label, title):
    """Log one line per user action and give it a benchmark row.

    The callback describes what it did with _note_action(). ``label`` and
    ``title`` may be overridden there, because one callback serves the create,
    inspect and export buttons.
    """
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _action_state.notes = {}
            started = time.perf_counter()
            status = "done"
            timer = _session_timer(label)
            try:
                with timer:
                    try:
                        return func(*args, **kwargs)
                    finally:
                        notes = _action_state.notes or {}
                        timer.label = notes.get("label", label)
                        timer.input_args = _format_action_notes(notes) or None
                        if notes.get("rows") is not None:
                            timer.record_input_shape(notes["rows"], None)
            except Exception as exc:
                # PreventUpdate is how Dash says "nothing to change".
                status = "no update" if type(exc).__name__ == "PreventUpdate" else f"failed: {exc}"
                raise
            finally:
                notes = _action_state.notes or {}
                _action_state.notes = None
                if status != "no update":
                    details = _format_action_notes(notes)
                    info(
                        f"{notes.get('title', title)}: {details + ', ' if details else ''}"
                        f"{status} in {format_duration(time.perf_counter() - started)}"
                    )
        return wrapper
    return decorate

# Not a features-table column. The dropdown value is a sentinel so density
# can sit beside real features without being interpolated into SQL.
DENSITY_FEATURE = "__density__"
DENSITY_LABEL = "density"

##############################
# UTILS
##############################
def get_connection(db_path):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    try:
        conn.execute("SELECT load_extension('mod_spatialite');")
    except sqlite3.OperationalError:
        pass
    return conn

def get_features_columns(db_path):
    conn = get_connection(db_path)
    try:
        rows = conn.execute("PRAGMA table_info(features);").fetchall()
        columns = [row["name"] for row in rows]
    finally:
        conn.close()

    return columns


def parse_feature_types(db_path):
    conn = get_connection(db_path)
    rows = conn.execute("PRAGMA table_info(features)").fetchall()
    feature_info = []

    for r in rows:
        col = r["name"]
        if col == "sequence_id":
            continue
        t = r["type"].upper()

        if any(x in t for x in ("INT", "REAL", "NUM", "FLOAT", "DOUBLE")):
            col_type = "continuous"
        else:
            col_type = "categorical"

        feature_info.append({"column_name": col,
                             "type": col_type})
    conn.close()
    return feature_info


def get_cluster_columns(db_path):
    """Return column names from the clustering table, or [] if it doesn't exist."""
    conn = get_connection(db_path)
    try:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='clustering';"
        ).fetchone()
        if not exists:
            return []
        rows = conn.execute("PRAGMA table_info(clustering);").fetchall()
        return [r["name"] for r in rows if r["name"] != "sequence_id"]
    finally:
        conn.close()


def get_available_coordinate_systems(db_path):
    conn = get_connection(db_path)
    try:
        screened = screen_column_names(conn)
        cursor = conn.execute("PRAGMA table_info(coordinates);")
        coord_systems = [
            row["name"]
            for row in cursor.fetchall()
            if row["name"] not in ("sequence_id", "header", "id")
            and not row["name"].lower().startswith("st_")
            and row["name"] not in screened]
    finally:
        conn.close()
    return coord_systems



def _feature_dropdown_options(feature_info, cluster_cols):
    """Color-by choices. Density is first because it is not a table column."""
    options = [{"label": DENSITY_LABEL, "value": DENSITY_FEATURE}]
    options.extend(
        {"label": feature["column_name"], "value": feature["column_name"]}
        for feature in feature_info
    )
    if cluster_cols:
        options.append({
            "label": "── Clustering ──",
            "value": "__cluster_sep__",
            "disabled": True,
        })
        options.extend({"label": column, "value": column} for column in cluster_cols)
    return options


def _feature_panel_title(feature_name):
    if feature_name == DENSITY_FEATURE:
        return DENSITY_LABEL
    return feature_name


def _requested_columns(feature_cols, filter_values=None):
    """Names requested from the features table.

    Density is a shading mode. Dropping the sentinel here keeps it out of
    the SELECT when Color By or feature comparison includes it.
    """
    cols = set()
    if feature_cols:
        if isinstance(feature_cols, str):
            feature_cols = [feature_cols]
        cols.update(column for column in feature_cols if column)
    if filter_values:
        cols.update(filter_values.keys())
    cols.discard(DENSITY_FEATURE)
    return cols


class _CoordinateCache:
    """Embedding coordinates and feature columns kept in memory for a session.

    Every plot update, inspect and overlay used to re-run the full
    coordinates-features join and re-extract ST_X/ST_Y for every read, which
    took 6 s on 437k reads and 18 s on 2M reads per click. The database does
    not change while the binner runs, so each column is read once, in one
    fixed row order (coordinates.rowid), and later requests are assembled from
    memory. Filters are applied in pandas with the same meaning as the SQL.

    Cost: a few tens of MB per million reads (float32 x/y per embedding, plus
    each feature column the session actually uses).
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.clear()

    def clear(self):
        with self._lock:
            self.db_path = None
            self.headers = None
            self.columns = {}

    def _load(self, db_path, coordinate_systems, feature_cols):
        """Read the missing columns in one pass and store them."""
        missing_all = [cs for cs in coordinate_systems if f"x_{cs}" not in self.columns]
        missing_tsv = [cs for cs in missing_all if _is_tsv_version(cs)]
        missing_cs = [cs for cs in missing_all if cs not in missing_tsv]
        missing_features = [col for col in feature_cols if col not in self.columns]
        if self.headers is not None and not missing_all and not missing_features:
            return
        if self.headers is None or missing_cs or missing_features:
            self._load_from_db(db_path, missing_cs, missing_features)
        for cs in missing_tsv:
            started = time.perf_counter()
            x, y = load_screen_coordinates(SCREEN_VERSIONS[cs], self.headers)
            self.columns[f"x_{cs}"] = pd.Series(x)
            self.columns[f"y_{cs}"] = pd.Series(y)
            info(
                f"Plot cache: loaded {coordinate_system_label(cs)} from "
                f"{SCREEN_VERSIONS[cs].path.name} for {len(x):,} reads in "
                f"{format_duration(time.perf_counter() - started)}"
            )

    def _load_from_db(self, db_path, missing_cs, missing_features):
        select = ["c.sequence_id AS header"]
        for cs in missing_cs:
            select.append(f'ST_X(c."{cs}") AS "x_{cs}"')
            select.append(f'ST_Y(c."{cs}") AS "y_{cs}"')
        for col in missing_features:
            select.append(f'f."{col}" AS "{col}"')
        query = f"""SELECT {', '.join(select)}
        FROM coordinates AS c
        JOIN features AS f ON c.sequence_id = f.sequence_id
        ORDER BY c.rowid
        """
        started = time.perf_counter()
        conn = get_connection(db_path)
        try:
            df = pd.read_sql_query(query, conn)
        finally:
            conn.close()
        if self.headers is None:
            self.headers = df["header"]
        elif len(df) != len(self.headers) or not df["header"].equals(self.headers):
            raise RuntimeError("database rows changed while the binner was running")
        for cs in missing_cs:
            self.columns[f"x_{cs}"] = df[f"x_{cs}"].astype("float32")
            self.columns[f"y_{cs}"] = df[f"y_{cs}"].astype("float32")
        for col in missing_features:
            self.columns[col] = df[col]
        info(
            f"Plot cache: loaded {', '.join(missing_cs + missing_features) or 'read names'} "
            f"for {len(df):,} reads in {format_duration(time.perf_counter() - started)}"
        )

    def _load_clusters(self, db_path, cluster_cols):
        missing = [col for col in cluster_cols if col not in self.columns]
        if not missing:
            return
        col_select = ", ".join(['"sequence_id"'] + [f'"{c}"' for c in sorted(missing)])
        conn = get_connection(db_path)
        try:
            cluster_df = pd.read_sql_query(f"SELECT {col_select} FROM clustering", conn)
        finally:
            conn.close()
        # Same str cast as the SQL path, for the same INTEGER-vs-TEXT reason.
        cluster_df["sequence_id"] = cluster_df["sequence_id"].astype(str)
        merged = pd.DataFrame({"header": self.headers}).merge(
            cluster_df, left_on="header", right_on="sequence_id", how="left"
        )
        if len(merged) != len(self.headers):
            raise RuntimeError("clustering table has duplicate sequence ids")
        for col in missing:
            self.columns[col] = merged[col].reset_index(drop=True)

    def frame(self, db_path, coordinate_systems, feature_cols=None, filter_values=None):
        cols = _requested_columns(feature_cols, filter_values)
        cluster_col_set = set(CLUSTER_COLS) & cols
        feature_col_set = cols - cluster_col_set

        with self._lock:
            if self.db_path != db_path:
                self.clear()
                self.db_path = db_path
            self._load(db_path, list(coordinate_systems), sorted(feature_col_set))
            if cluster_col_set:
                self._load_clusters(db_path, sorted(cluster_col_set))

            mask = None
            if filter_values:
                for col, bounds in filter_values.items():
                    if col in cluster_col_set:
                        continue  # cluster columns not filterable, as in SQL
                    series = self.columns[col]
                    conditions = []
                    if bounds.get("min") is not None:
                        conditions.append(series >= bounds["min"])
                    if bounds.get("max") is not None:
                        conditions.append(series <= bounds["max"])
                    if bounds.get("cat"):
                        conditions.append(series.isin(list(bounds["cat"])))
                    for condition in conditions:
                        # SQL comparisons with NULL are never true.
                        condition = condition.fillna(False).astype(bool)
                        mask = condition if mask is None else (mask & condition)

            data = {"header": self.headers}
            for cs in coordinate_systems:
                data[f"x_{cs}"] = self.columns[f"x_{cs}"]
                data[f"y_{cs}"] = self.columns[f"y_{cs}"]
            for col in feature_col_set:
                data[col] = self.columns[col]
            for col in sorted(cluster_col_set):
                data[col] = self.columns[col]
            df = pd.DataFrame(data)

        if mask is not None:
            df = df[mask.to_numpy()].reset_index(drop=True)
        return df


_coordinate_cache = _CoordinateCache()
_cache_fallback_warned = False


def load_coordinates_from_db(db_path,
                             coordinate_systems,
                             feature_cols=None,
                             filter_values=None):
    """Coordinates and requested feature columns for the reads passing the filters.

    Served from the in-memory cache when it is enabled. Anything the cache
    cannot reproduce (an unexpected filter type, a changed database) falls
    back to the original SQL query, so the result is never silently different.
    """
    global _cache_fallback_warned
    if COORDINATE_CACHE_ENABLED:
        try:
            return _coordinate_cache.frame(
                db_path, coordinate_systems, feature_cols, filter_values
            )
        except Exception as exc:
            if not _cache_fallback_warned:
                warn(f"Plot cache unavailable ({type(exc).__name__}: {exc}); querying the database directly.")
                _cache_fallback_warned = True
    return _load_coordinates_sql(db_path, coordinate_systems, feature_cols, filter_values)


def _load_coordinates_sql(db_path,
                          coordinate_systems,
                          feature_cols=None,
                          filter_values=None):

    conn = get_connection(db_path)

    try:
        select = ["c.sequence_id AS header"]
        cols = _requested_columns(feature_cols, filter_values)

        tsv_systems = [cs for cs in coordinate_systems if _is_tsv_version(cs)]
        coordinate_systems = [cs for cs in coordinate_systems if cs not in tsv_systems]
        for cs in coordinate_systems:
            select.append(f'ST_X(c."{cs}") AS "x_{cs}"')
            select.append(f'ST_Y(c."{cs}") AS "y_{cs}"')

        cluster_col_set = set(CLUSTER_COLS) & cols
        feature_col_set = cols - cluster_col_set

        for c in feature_col_set:
            select.append(f'f."{c}" AS "{c}"')
        # Cluster columns are NOT fetched via SQL JOIN — they are merged in Python
        # after the main query to avoid SQLite type-affinity mismatches on sequence_id.

        query = f"""SELECT {', '.join(select)}
        FROM coordinates AS c
        JOIN features AS f ON c.sequence_id = f.sequence_id
        """

        conds = []
        params = []
        if filter_values:
            for col, b in filter_values.items():
                if col in cluster_col_set:
                    continue  # cluster columns not filterable via SQL

                if b.get("min") is not None:
                    conds.append(f"f.{col} >= ?")
                    params.append(b["min"])

                if b.get("max") is not None:
                    conds.append(f"f.{col} <= ?")
                    params.append(b["max"])

                if b.get("cat"):
                    placeholders = ",".join(["?"] * len(b["cat"]))
                    conds.append(f"f.{col} IN ({placeholders})")
                    params.extend(b["cat"])

        if conds:
            query += " WHERE " + " AND ".join(conds)

        df = pd.read_sql_query(query, conn, params=params)

        for cs in coordinate_systems:
            df[f"x_{cs}"] = df[f"x_{cs}"].astype("float32")
            df[f"y_{cs}"] = df[f"y_{cs}"].astype("float32")
        for cs in tsv_systems:
            df[f"x_{cs}"], df[f"y_{cs}"] = load_screen_coordinates(SCREEN_VERSIONS[cs], df["header"])

        # Merge cluster columns via Python — both sides cast to str to avoid
        # INTEGER vs TEXT mismatches that silently break SQL JOINs.
        if cluster_col_set:
            col_select = ", ".join(
                ['"sequence_id"'] + [f'"{c}"' for c in sorted(cluster_col_set)]
            )
            cluster_df = pd.read_sql_query(
                f"SELECT {col_select} FROM clustering", conn
            )
            cluster_df["sequence_id"] = cluster_df["sequence_id"].astype(str)
            df = df.merge(
                cluster_df,
                left_on="header",
                right_on="sequence_id",
                how="left",
            )
            df = df.drop(columns=["sequence_id"])

    finally:
        conn.close()
    return df


# Export-optimized version of load_coordinates_from_db. ST_X/ST_Y extraction and Python Path.contains_points() replaced with spatialite ST_Within() to test polygon containment directly in SQL that returns only rows that pass filter AND already inside the bin
def efficient_spatialite_export(db_path,
                                coordinate_systems,
                                polygons,
                                feature_col=None,
                                filter_values=None):
    
    conn = get_connection(db_path)

    try:
        cols = set()
        if feature_col:
            cols.add(feature_col)
        if filter_values:
            cols.update(filter_values.keys())

        select = ["c.sequence_id AS header"]
        for c in sorted(cols):
            select.append(f"f.{c} AS {c}")

        query = f"""
        SELECT {', '.join(select)}
        FROM coordinates AS c
        JOIN features AS f
          ON c.sequence_id = f.sequence_id
        """

        conds = []
        params = []

        if filter_values:
            for col, b in filter_values.items():
                if b.get("min") is not None:
                    conds.append(f"f.{col} >= ?")
                    params.append(b["min"])

                if b.get("max") is not None:
                    conds.append(f"f.{col} <= ?")
                    params.append(b["max"])

                if b.get("cat"):
                    placeholders = ",".join(["?"] * len(b["cat"]))
                    conds.append(f"f.{col} IN ({placeholders})")
                    params.extend(b["cat"])

        # spatial filter using geometry column directly
        cs = coordinate_systems[0]
        pts = polygons[cs]
        
        # ensure polygon ring is closed
        if pts[0] != pts[-1]:
            pts = pts + [pts[0]]
        
        coord_text = ", ".join(f"{float(x)} {float(y)}" for x, y in pts)
        poly_wkt = f"POLYGON(({coord_text}))"
        
        conds.append(
            f'ST_Within(c."{cs}", ST_GeomFromText(?, ST_SRID(c."{cs}")))'
        )
        params.append(poly_wkt)
        
        if conds:
            query += " WHERE " + " AND ".join(conds)

        df = pd.read_sql_query(query, conn, params=params)

    finally:
        conn.close()

    return df


def in_memory_bin_rows(db_path, coordinate_system, polygon, filter_values=None):
    """Rows of a bin drawn on an embedding that is not in the database.

    Same result as efficient_spatialite_export: the reads that pass the
    filters and lie inside the polygon, with the header and filter columns.
    The polygon test runs on the coordinates held in memory.
    """
    df = load_coordinates_from_db(
        db_path=db_path,
        coordinate_systems=[coordinate_system],
        feature_cols=None,
        filter_values=filter_values,
    )
    pts = [(float(x), float(y)) for x, y in polygon]
    if pts and pts[0] != pts[-1]:
        pts = pts + [pts[0]]
    xy = df[[f"x_{coordinate_system}", f"y_{coordinate_system}"]].to_numpy(dtype="float64")
    mask = Path(pts).contains_points(xy) if len(pts) >= 4 else np.zeros(len(df), dtype=bool)
    columns = ["header"] + sorted(
        col for col in (filter_values or {}) if col in df.columns
    )
    return df.loc[mask, columns].reset_index(drop=True)


def bin_rows(db_path, coordinate_system, polygon, filter_values=None):
    """Reads in a bin, from the database when the embedding is stored there."""
    if _is_tsv_version(coordinate_system):
        return in_memory_bin_rows(db_path, coordinate_system, polygon, filter_values)
    return efficient_spatialite_export(
        db_path=db_path,
        coordinate_systems=[coordinate_system],
        polygons={coordinate_system: polygon},
        feature_col=None,
        filter_values=filter_values,
    )


def get_number_of_reads(db_path):
    conn = get_connection(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) AS cnt FROM features;").fetchone()["cnt"]
    finally:
        conn.close()
    return count


def get_number_of_ordinations(db_path):
    return len(get_available_coordinate_systems(db_path))

#---- plotting utils ----
_CLUSTER_NOISE_COLOR = "#555555"
_CLUSTER_CATEGORICAL_THRESHOLD = 20


def _cluster_color_key(categories):
    """
    Build a datashader color_key for integer cluster label columns.

    - label -1 (noise/unassigned) → fixed grey
    - ≤20 non-noise labels → glasbey qualitative palette (light green → orange)
    - >20 non-noise labels → Turbo sequential colormap for max perceptual separation

    Returns (color_key_dict, n_clusters, mode)
    where mode is "categorical" or "turbo".
    """
    regular = sorted(c for c in categories if c != -1)
    n = len(regular)

    if n <= _CLUSTER_CATEGORICAL_THRESHOLD:
        colors = categorical_hex_colors(n, DEFAULT_CATEGORICAL_PALETTE)
        mode = "categorical"
    else:
        # plt.get_cmap (here and below) instead of cm.get_cmap, which was
        # removed in Matplotlib 3.9
        turbo = plt.get_cmap("turbo")
        colors = [
            matplotlib.colors.rgb2hex(turbo(i / max(n - 1, 1)))
            for i in range(n)
        ]
        mode = "turbo"

    key = dict(zip(regular, colors))
    if -1 in categories:
        key[-1] = _CLUSTER_NOISE_COLOR
    return key, n, mode


# Tiara writes "n/a" when the second stage made no call. Pandas' default NA
# parsing usually turns that into null on read; a literal that survived is
# the same missing label. "na" is the lowercased form of both "n/a" and "NA".
_NO_CALL_TOKENS = {"n/a", "na"}


def _categorical_with_missing(series):
    """Real labels, with null, blank, and Tiara n/a tokens replaced by NA.

    Datashader's count_cat drops nulls. rDNA only labels reads that hit, and
    Tiara's second stage only labels organelles, so those columns are mostly
    missing. Leaving the nulls out makes the embedding look like it contains
    only the called reads. The NA label is the one the static embedding plots
    already paint grey.
    """
    text = series.astype("string").str.strip()
    missing = text.isna() | text.eq("") | text.str.lower().isin(_NO_CALL_TOKENS)
    return text.mask(missing, NA_LABEL).astype("category")


def _categorical_color_key(categories, color_palette):
    """Palette for the called labels. NA stays grey and does not take a slot.

    A sparse column is almost entirely NA. Counting that label toward the
    Category10 cutoff would push a 10-label feature onto glasbey and hand NA
    a qualitative color of its own.
    """
    real = [category for category in categories if category != NA_LABEL]
    # len(real), not len(categories): NA must not consume a Category10 slot.
    colors = categorical_hex_colors(len(real), color_palette)
    key = dict(zip(real, colors))
    if NA_LABEL in categories:
        key[NA_LABEL] = NA_COLOR
    return key


def _categorical_legend_entries(series, color_palette):
    """(label, hex) pairs in category order, with NA last when it is present."""
    labeled = _categorical_with_missing(series)
    real = [category for category in labeled.cat.categories if category != NA_LABEL]
    categories = [*real, NA_LABEL] if NA_LABEL in labeled.cat.categories else real
    key = _categorical_color_key(categories, color_palette)
    return [(category, key[category]) for category in categories]


def create_datashader_image(df, x_col, y_col,
                            color_col=None, color_palette="viridis",
                            px_spread=3,
                            plot_width=1500, plot_height=1500,
                            cluster_cols=None):
    df_ds = pd.DataFrame({
        'x': df[x_col].to_numpy(dtype='float32'),
        'y': df[y_col].to_numpy(dtype='float32')
    })

    cvs = ds.Canvas(plot_width=plot_width, plot_height=plot_height)

    # The density sentinel is a plot mode, not a column, even if a frame
    # happens to contain a series with that name.
    if color_col not in (None, DENSITY_FEATURE) and color_col in df:
        is_cluster = bool(cluster_cols and color_col in cluster_cols)

        if is_cluster:
            labels = df[color_col].fillna(-1).astype(int)
            cat = pd.Categorical(labels)
            df_ds['cat_value'] = cat
            key, _n, _mode = _cluster_color_key(list(cat.categories))
            agg = cvs.points(df_ds, x='x', y='y', agg=ds.count_cat('cat_value'))
            img = tf.shade(agg, color_key=key, how='eq_hist')

        elif pd.api.types.is_numeric_dtype(df[color_col]):
            df_ds['val'] = df[color_col].to_numpy(dtype='float32')
            agg = cvs.points(df_ds, x='x', y='y', agg=ds.mean('val'))
            
            if color_palette in plt.colormaps():
                cmap = plt.get_cmap(color_palette)
            else:
                cmap = plt.get_cmap("viridis")
            cmap_list = [matplotlib.colors.rgb2hex(cmap(i)) for i in range(cmap.N)]
            
            img = tf.shade(agg, cmap=cmap_list, how='linear')
        
        else:
            # count_cat drops nulls. Assign the labels by position: df_ds has
            # a fresh RangeIndex, and aligning the labeled Series on df's
            # index would turn every label into null again.
            labeled = _categorical_with_missing(df[color_col])
            df_ds['cat_value'] = pd.Categorical(
                labeled.to_numpy(),
                categories=list(labeled.cat.categories),
            )
            key = _categorical_color_key(list(labeled.cat.categories), color_palette)
            agg = cvs.points(df_ds, x='x', y='y', agg=ds.count_cat('cat_value'))
            # min_alpha=255 matches the static embedding plots. NA is usually
            # most of the points, and the default alpha scaling draws that
            # majority nearly transparent on a dark canvas.
            img = tf.shade(
                agg, color_key=key, how='eq_hist', alpha=255, min_alpha=255,
            )
    
    else:
        # No feature, or the density option: local point counts. fire + eq_hist
        # matches the static embedding density plots and the legend under the plot.
        agg = cvs.points(df_ds, x='x', y='y', agg=ds.count())
        img = tf.shade(agg, cmap=fire, how='eq_hist')
    
    img = tf.spread(img, px=max(int(px_spread), 1))
    return img.to_pil()


RDNA_STANDARD = "standard"
RDNA_HIGHLIGHT = "highlight"
DEFAULT_RDNA_POINT_PX = 8


def rdna_highlight(db_path, feature):
    """Groups for the highlight style, or None if the feature is not a labelled rDNA column.

    Uses every read in the database, so filters do not change a group's colour.
    """
    if not feature or not feature.startswith(RDNA_PREFIX):
        return None
    columns = rdna_columns(get_features_columns(db_path))
    if feature not in columns:
        return None
    df = load_coordinates_from_db(db_path, [], columns)
    return highlight_groups(df.rename(columns={"header": "sequence_id"}), feature, HIGHLIGHT_DARK)


def create_highlight_image(df, x_col, y_col, groups, point_px=DEFAULT_RDNA_POINT_PX,
                           plot_width=1500, plot_height=1500):
    """Faint small dots for every read and larger coloured ones for the rDNA reads.

    Covers the same area as create_datashader_image, so lasso selection fits both.
    """
    points = pd.DataFrame({
        "x": df[x_col].to_numpy(dtype="float32"),
        "y": df[y_col].to_numpy(dtype="float32"),
    })
    # Fixed to all displayed reads: a layer must not be scaled to its own group.
    canvas = ds.Canvas(
        plot_width=plot_width, plot_height=plot_height,
        x_range=(points["x"].min(), points["x"].max()),
        y_range=(points["y"].min(), points["y"].max()),
    )

    def layer(rows, color, px, alpha):
        agg = canvas.points(rows, "x", "y", agg=ds.any())
        return tf.spread(tf.shade(agg, cmap=[color], alpha=alpha), px=px)

    # One pixel of spread: a single pixel vanishes when the panel is scaled down.
    layers = [layer(points, HIGHLIGHT_DARK.background, 1, 255)]
    position = df["header"].map(groups.key)
    for index in groups.draw_order:
        rows = points[(position == index).to_numpy()]
        if len(rows):
            layers.append(layer(rows, groups.groups[index].color, max(int(point_px or 1), 1),
                                round(255 * POINT_ALPHA)))
    return tf.stack(*layers, how="over").to_pil()


def _highlight_legend(df, groups):
    """Groups among the displayed reads, with their read counts."""
    counts = df["header"].map(groups.key).value_counts()
    items = [
        html.Div(
            [
                html.Span(style={
                    "display": "inline-block", "width": "11px", "height": "11px",
                    "marginRight": "5px", "backgroundColor": group.color,
                    "borderRadius": "50%", "verticalAlign": "middle",
                }),
                html.Span(f"{group.label} ({counts[index]:,})", style={"verticalAlign": "middle"}),
            ],
            title=group.label,
            style={"display": "inline-block", "marginRight": "12px", "marginBottom": "3px"},
        )
        for index, group in enumerate(groups.groups) if index in counts.index
    ]
    return html.Div(
        items or "No rDNA reads among the displayed reads",
        style={"color": "white", "textAlign": "center", "fontSize": "0.75rem"},
    )


# eq_hist ranks bins inside one panel, so the bar is relative density, not a count.
DENSITY_LEGEND_CAPTION = (
    "Color map: point density (Datashader 'fire' colormap, eq_hist). "
    "Brighter = higher local density."
)


def _fire_css_gradient(stops=8):
    """Left-to-right CSS gradient sampled from colorcet.fire."""
    last = len(fire) - 1
    colors = [fire[round(i * last / (stops - 1))] for i in range(stops)]
    return "linear-gradient(to right, " + ", ".join(colors) + ")"


def _density_legend(compact=True):
    """Fire scale for density shading.

    compact is one row (labels plus bar) for the feature-comparison legend
    slot. The shared DR-comparison legend adds the eq_hist caption.
    """
    label_style = {
        "color": "#ccc",
        "fontSize": "0.65rem",
        "lineHeight": "10px",
        "flex": "0 0 auto",
    }
    # fire[0] is black, which disappears on the dark binner background.
    row = html.Div(
        [
            html.Span("low", style=label_style),
            html.Div(
                style={
                    "height": "10px",
                    "width": "160px",
                    "background": _fire_css_gradient(),
                    "border": "1px solid #aaa",
                    "borderRadius": "3px",
                    "flex": "0 0 auto",
                }
            ),
            html.Span("high", style=label_style),
        ],
        style={
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "center",
            "gap": "6px",
            "width": "100%",
            "maxHeight": "14px",
        },
    )
    if compact:
        return row
    return html.Div(
        [
            row,
            html.Div(
                DENSITY_LEGEND_CAPTION,
                style={
                    "color": "white",
                    "fontSize": "0.75rem",
                    "marginTop": "4px",
                },
            ),
        ],
        style={"color": "white", "textAlign": "center"},
    )


# Per-panel legends grow to show every entry. A row of panels is a grid whose
# legend track is as tall as its longest legend, so the plots in the row stay
# the same size. Past the cap a legend scrolls instead of being cut off.
PANEL_LEGEND_MIN_HEIGHT = "40px"     # per-panel legend area in feature comparison
PANEL_LEGEND_MAX_HEIGHT = "180px"
PANEL_LEGEND_TOP_PAD = "10px"        # same distance from plot to legend for all legend types
SHARED_LEGEND_MAX_HEIGHT = "130px"   # shared legend under the DR-comparison plots

# Standard scrollbar properties, set inline because the package does not ship
# its assets folder. Without a colour the bar is near-invisible on the dark page.
LEGEND_SCROLL_STYLE = {
    "overflowY": "auto",
    "overflowX": "hidden",
    "scrollbarWidth": "thin",
    "scrollbarColor": "#999 #2a2a2a",
}


def panel_legend_slot_style():
    """Style of the legend area under one panel: content height up to a cap, then scroll."""
    return {
        "flex": "0 0 auto",
        "minHeight": PANEL_LEGEND_MIN_HEIGHT,
        "maxHeight": PANEL_LEGEND_MAX_HEIGHT,
        "marginTop": "0px",
        "paddingTop": PANEL_LEGEND_TOP_PAD,
        "display": "flex",
        "justifyContent": "center",
        "alignItems": "flex-start",
        **LEGEND_SCROLL_STYLE,
    }


def feature_panel_row_style(plots_per_row):
    """Row of panels: title, plot and legend tracks shared by all columns.

    A long title that wraps, or a long legend, then takes the same space in
    every panel of the row and the plots stay the same size.
    """
    return {
        "flex": "1 1 0",
        "minHeight": 0,
        "display": "grid",
        "gridTemplateColumns": f"repeat({plots_per_row}, minmax(0, 1fr))",
        "gridTemplateRows": "auto minmax(0, 1fr) auto",
    }


def feature_panel_col_style():
    """One panel column that places its title, plot and legend on the row's shared tracks."""
    return {
        "display": "grid",
        "gridTemplateRows": "subgrid",
        "gridRow": "span 3",
        "width": "auto",
        "maxWidth": "none",
        "minHeight": 0,
        "minWidth": 0,
    }


def shared_legend_container_style():
    """Style of the shared legend under the plots; long legends scroll."""
    return {
        "textAlign": "center",
        "marginTop": "10px",
        "marginBottom": "20px",
        "flex": "0 0 auto",
        "maxHeight": SHARED_LEGEND_MAX_HEIGHT,
        **LEGEND_SCROLL_STYLE,
    }


# Small per-panel legend for feature comparison mode.
def create_panel_legend(df, feature_name, continuous_palette, categorical_palette):
    """
    Return:
        (legend_component, legend_type)
    where legend_type is "continuous" or "categorical".
    Must always return exactly 2 values.
    """

    if (
        not feature_name
        or feature_name == DENSITY_FEATURE
        or feature_name not in df.columns
    ):
        return _density_legend(compact=True), "continuous"

    # Cluster column → adaptive legend
    if feature_name in CLUSTER_COLS:
        labels = df[feature_name].fillna(-1).astype(int)
        categories = sorted(labels.unique().tolist())
        key, n_clusters, mode = _cluster_color_key(categories)
        noise_present = -1 in categories

        if mode == "categorical":
            items = []
            for cat_val in categories:
                color = key[cat_val]
                label = "noise" if cat_val == -1 else str(cat_val)
                items.append(
                    html.Div([
                        html.Span(style={
                            "display": "inline-block", "width": "10px", "height": "10px",
                            "marginRight": "5px", "backgroundColor": color,
                            "border": "1px solid #444", "verticalAlign": "middle",
                        }),
                        html.Span(label, style={"verticalAlign": "middle", "fontSize": "0.72rem"})
                    ], title=label, style={"display": "inline-block", "marginRight": "10px", "marginBottom": "3px"})
                )
            noise_note = " (grey = noise)" if noise_present else ""
            items.insert(0, html.Div(
                f"{feature_name} — {n_clusters} clusters{noise_note}",
                style={"color": "#aaa", "fontSize": "0.7rem", "marginBottom": "4px", "width": "100%"}
            ))
            return (
                html.Div(items, style={"color": "white", "textAlign": "center",
                                       "fontSize": "0.75rem"}),
                "categorical"
            )
        else:
            noise_note = "  ·  grey = noise/unassigned" if noise_present else ""
            return (
                html.Div([
                    html.Div(
                        f"{feature_name} — {n_clusters} clusters (Turbo scale){noise_note}",
                        style={"color": "#aaa", "fontSize": "0.7rem", "marginBottom": "4px"}
                    ),
                    html.Div(style={
                        "height": "10px", "width": "160px", "margin": "0 auto",
                        "background": "linear-gradient(to right, #30123b, #4777ef, #1ac7c2, "
                                      "#a8fc3d, #fb8022, #7a0403)",
                        "borderRadius": "3px",
                    }),
                    html.Div(
                        f"0 → {n_clusters - 1}",
                        style={"color": "#666", "fontSize": "0.65rem", "marginTop": "2px"}
                    ),
                ], style={"color": "white", "textAlign": "center", "fontSize": "0.75rem"}),
                "categorical"
            )

    # Continuous feature -> small horizontal colorbar
    if pd.api.types.is_numeric_dtype(df[feature_name]):
        if not df[feature_name].notna().any():
            return (
                html.Div(
                    f"{feature_name}: no values",
                    style={"color": "white", "fontSize": "0.75rem", "textAlign": "center"}
                ),
                "continuous"
            )

        vmin = float(df[feature_name].min())
        vmax = float(df[feature_name].max())

        if vmin == vmax:
            return (
                html.Div(
                    f"{feature_name}: constant ({vmin})",
                    style={"color": "white", "fontSize": "0.75rem", "textAlign": "center"}
                ),
                "continuous"
            )

        cmap_name = continuous_palette if continuous_palette in plt.colormaps() else "viridis"
        cmap = plt.get_cmap(cmap_name)

        colorscale = []
        for i in range(256):
            frac = i / 255.0
            r, g, b, _ = cmap(frac)
            colorscale.append([
                frac,
                f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})"
            ])

        legend_trace = go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='markers',
            marker=dict(
                size=0.0001,
                color=[vmin, vmax],
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(
                    title=dict(text=feature_name, font=dict(color='white', size=9)),
                    tickfont=dict(color='white', size=8),
                    orientation='h',
                    x=0.5,
                    xanchor='center',
                    y=0.5,
                    yanchor='middle',
                    thickness=10,
                    len=0.9,
                ),
            ),
            hoverinfo='none',
            showlegend=False
        )

        legend_fig = go.Figure(data=[legend_trace])
        legend_fig.update_xaxes(visible=False)
        legend_fig.update_yaxes(visible=False)
        legend_fig.update_layout(
            margin=dict(l=20, r=20, t=0, b=0),
            height=60,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white')
        )

        return (
            dcc.Graph(
                figure=legend_fig,
                config={"displayModeBar": False},
                style={"height": "60px", "width": "100%"}
            ),
            "continuous"
        )

    # Categorical feature -> compact HTML legend. Same NA mapping as the image,
    # so a missing rDNA or second-stage call is a grey swatch rather than absent.
    entries = _categorical_legend_entries(df[feature_name], categorical_palette)

    if not entries:
        return (
            html.Div(
                f"{feature_name}: no categories",
                style={"color": "white", "fontSize": "0.75rem", "textAlign": "center"}
            ),
            "categorical"
        )

    items = []
    for cat, color in entries:
        items.append(
            html.Div(
                [
                    html.Span(
                        style={
                            "display": "inline-block",
                            "width": "10px",
                            "height": "10px",
                            "marginRight": "5px",
                            "backgroundColor": color,
                            "border": "1px solid #ccc",
                            "verticalAlign": "middle"
                        }
                    ),
                    html.Span(
                        str(cat),
                        style={"verticalAlign": "middle", "fontSize": "0.72rem"}
                    )
                ],
                title=str(cat),
                style={
                    "display": "inline-block",
                    "marginRight": "10px",
                    "marginBottom": "3px"
                }
            )
        )

    return (
        html.Div(
            items,
            style={
                "color": "white",
                "textAlign": "center",
                "paddingTop": "0px",
                "fontSize": "0.75rem"
            }
        ),
        "categorical"
    )

# supporting clean plots button 
def figure_to_serializable(fig):
    return fig.to_dict()


def build_plot_grid_from_serialized(serialized_plots):
    row_comps = []

    max_cols = max(len(row) for row in serialized_plots) if serialized_plots else 1

    for row in serialized_plots:
        cols = []
        col_width = max(1, int(12 / max_cols))

        for item in row:
            cs = item["coordinate_system"]
            panel_id = item["panel_id"]          
            panel_title = item["panel_title"]    
            fig_dict = item["figure"]

            graph_container = html.Div(
                dcc.Graph(
                    id={                         # keep same full id shape so pattern-matching callbacks can see restored plots
                        "type": "scatter-plot",
                        "index": panel_id,
                        "coordinate_system": cs
                    },
                    figure=fig_dict,
                    config={"responsive": True},
                    style={"height": "100%", "width": "100%"}
                ),
                style={
                    "width": "100%",
                    "height": "100%",
                    "minHeight": 0,
                    "overflow": "hidden",
                    "border": "1px solid #444"
                }
            )

            cols.append(
                dbc.Col(
                    [
                        html.H5(
                            # cs,
                            panel_title,   #  panel title = feature name
                            style={
                                "color": "white",
                                "textAlign": "center",
                                "marginBottom": "6px",
                                "flex": "0 0 auto",
                            }
                        ),
                        html.Div(
                            graph_container,
                            style={
                                "flex": "1 1 auto",
                                "minHeight": 0,
                                "display": "flex",
                                "flexDirection": "column",
                            }
                        )
                    ],
                    width=col_width,
                    style={
                        "display": "flex",
                        "flexDirection": "column",
                        "minHeight": 0,
                        "height": "100%",
                    }
                )
            )

        row_comps.append(
            dbc.Row(
                cols,
                justify="center",
                #className="mb-2",
                style={
                    "flex": "1 1 0",
                    "minHeight": 0,
                }
            )
        )

    return html.Div(
        row_comps,
        style={
            "height": "100%",
            "display": "flex",
            "flexDirection": "column",
            "gap": "4px",
            "minHeight": 0,
        }
    )

##############################
# BIN LIST COMPONENT
##############################

def _status_bar(msg: str):
    """Return a slim single-line status strip, or None if msg is empty.

    Finished exports stay green. In-progress export lines are blue so a long
    job does not look like an error until it finishes or fails.
    """
    if not msg:
        return None
    msg_lower = msg.lower()
    in_progress = (
        msg_lower.startswith("export started")
        or "spatial query" in msg_lower
        or "wrote csv" in msg_lower
        or "fasta chunk" in msg_lower
        or msg_lower.startswith("bin ")
    )
    if "fail" in msg_lower or "already running" in msg_lower or "was not renamed" in msg_lower:
        accent, text_col = "#7b3f00", "#ffcc80"   # amber
    elif "successfully" in msg_lower or "exported" in msg_lower or "' renamed to '" in msg_lower:
        accent, text_col = "#2e7d32", "#a5d6a7"   # green
    elif ("found" in msg_lower and "0 points" not in msg_lower) or in_progress:
        accent, text_col = "#1565c0", "#90caf9"   # blue
    else:
        accent, text_col = "#7b3f00", "#ffcc80"   # amber

    return html.Div(
        msg,
        style={
            "borderLeft": f"3px solid {accent}",
            "backgroundColor": "#1e1e1e",
            "color": text_col,
            "fontSize": "0.78rem",
            "padding": "4px 10px",
            "borderRadius": "3px",
            "lineHeight": "1.4",
        }
    )


def _format_bin_filters(fv):
    """Return a compact inline string for all active filters, or empty string."""
    parts = []
    for col, bounds in (fv or {}).items():
        lo   = bounds.get("min")
        hi   = bounds.get("max")
        cats = [v for v in (bounds.get("cat") or []) if v is not None]
        if lo is not None or hi is not None:
            lo_s = f"{lo:g}" if lo is not None else "…"
            hi_s = f"{hi:g}" if hi is not None else "…"
            parts.append(f"{col}: {lo_s}–{hi_s}")
        if cats:
            cat_s = ", ".join(str(v) for v in cats[:2])
            if len(cats) > 2:
                cat_s += f" +{len(cats) - 2}"
            parts.append(f"{col}: {cat_s}")
    return "  ·  ".join(parts)


def _bin_name_error(name, other_names):
    """Why ``name`` cannot be used for a bin, or None when it can.

    The name becomes the exported file names, so it may not hold a path
    separator. ``other_names`` are the names of the other bins.
    """
    cleaned = (name or "").strip()
    if not cleaned:
        return "Please provide a bin name."
    if "/" in cleaned or "\\" in cleaned:
        return "A bin name cannot contain '/' or '\\'."
    if cleaned in {str(other).strip() for other in other_names}:
        return f"A bin named '{cleaned}' already exists. Choose a different name."
    return None


def rename_bin(bins_data, index, new_name):
    """Rename one bin. Returns (bins_data, message, renamed).

    ``bins_data`` is returned unchanged when the name is rejected or is the
    same as before. Only the name changes: polygon, embedding and filters stay.
    """
    bins_data = list(bins_data or [])
    if not 0 <= index < len(bins_data):
        return bins_data, "That bin no longer exists.", False
    old_name = bins_data[index]["bin_name"]
    cleaned = (new_name or "").strip()
    if cleaned == old_name:
        return bins_data, "", False
    others = [b["bin_name"] for i, b in enumerate(bins_data) if i != index]
    error = _bin_name_error(cleaned, others)
    if error:
        return bins_data, f"Bin '{old_name}' was not renamed. {error}", False
    bins_data[index] = {**bins_data[index], "bin_name": cleaned}
    return bins_data, f"Bin '{old_name}' renamed to '{cleaned}'.", True


def _build_bin_list(bins_data):
    """Render a compact single-line list of bins for the main panel.

    Each name is a text box: edit it and press Enter (or click away) to rename
    the bin before exporting.
    """
    if not bins_data:
        return None

    _strip = {
        "display": "flex",
        "alignItems": "center",
        "backgroundColor": "#252525",
        "border": "1px solid #333",
        "borderRadius": "5px",
        "marginBottom": "4px",
        "padding": "5px 10px",
        "gap": "10px",
        "minHeight": "0",
    }
    _sep = {"color": "#444", "fontSize": "0.75rem", "flexShrink": "0"}

    header = html.Div(
        [
            html.Span("Bins", style={"textTransform": "uppercase", "letterSpacing": "1px"}),
            html.Span(
                "  ·  click a name to rename it, then press Enter",
                style={"color": "#888"},
            ),
        ],
        style={
            "fontSize": "0.7rem",
            "color": "#555",
            "marginBottom": "6px",
        }
    )

    rows = [header]
    for idx, b in enumerate(bins_data):
        n_pts       = len(b.get("polygon", []))
        filter_str  = _format_bin_filters(b.get("filters", {}))

        label_parts = [
            dcc.Input(
                id={"type": "bin-name-edit", "index": idx},
                type="text",
                value=b["bin_name"],
                debounce=True,          # commit on Enter or when focus leaves
                spellCheck=False,
                style={
                    "fontWeight": "600",
                    "fontSize": "0.82rem",
                    "color": "#ddd",
                    "backgroundColor": "transparent",
                    "border": "none",
                    "borderBottom": "1px dashed #666",
                    "outline": "none",
                    "padding": "0 2px",
                    "width": f"{max(len(str(b['bin_name'])), 6) + 2}ch",
                    "maxWidth": "50%",
                    "flex": "0 0 auto",
                },
            ),
            html.Span("✎", title="Click the name to rename this bin",
                      style={"color": "#777", "fontSize": "0.75rem", "flexShrink": "0"}),
            html.Span("·", style=_sep),
            html.Span(
                coordinate_system_label(b["coordinate_system"]),
                style={"fontSize": "0.78rem", "color": "#888", "whiteSpace": "nowrap"}
            ),
            html.Span("·", style=_sep),
            html.Span(
                f"{n_pts} pts",
                style={"fontSize": "0.78rem", "color": "#666", "whiteSpace": "nowrap"}
            ),
        ]
        if filter_str:
            label_parts += [
                html.Span("·", style=_sep),
                html.Span(
                    filter_str,
                    style={"fontSize": "0.75rem", "color": "#555", "whiteSpace": "nowrap",
                           "overflow": "hidden", "textOverflow": "ellipsis"}
                ),
            ]

        rows.append(
            html.Div(
                [
                    html.Div(label_parts, style={"display": "flex", "alignItems": "center",
                                                 "gap": "8px", "flex": "1", "minWidth": "0",
                                                 "overflow": "hidden"}),
                    html.Button(
                        "×",
                        id={"type": "remove-bin-btn", "index": idx},
                        n_clicks=0,
                        style={
                            "background": "none",
                            "border": "none",
                            "color": "#555",
                            "fontSize": "1rem",
                            "lineHeight": "1",
                            "padding": "0 2px",
                            "cursor": "pointer",
                            "flexShrink": "0",
                        }
                    ),
                ],
                style=_strip,
            )
        )

    return html.Div(rows)


##############################
# BUILD SIDEBAR + LAYOUT
##############################
##############################
# BUILD SIDEBAR
##############################
def _screen_version_pickers(coord_opts):
    """One Hyperparameters multi-select per method that has screened versions.

    Hidden until the method is selected under Coordinate Systems. The value
    of an entry is the embedding's key; the default embedding's is the method.
    """
    pickers = []
    grouped = screen_versions_by_method()
    for method in coord_opts:
        versions = grouped.get(method)
        if not versions:
            continue
        options = [{
            "label": default_option_label(method),
            "value": method,
            "title": embedding_params_text(method),
        }] + [
            {
                "label": _screen_version_option_label(version),
                "value": version.key,
                "title": embedding_params_text(version.key),
            }
            for version in sorted(versions, key=lambda version: version.sort_key)
        ]
        pickers.append(
            html.Div(
                [
                    dbc.Label(f"{method} hyperparameters", className="small mt-2"),
                    dcc.Dropdown(
                        id={"type": "screen-version", "method": method},
                        options=options,
                        value=[method],
                        multi=True,
                        searchable=True,
                        placeholder="default",
                    ),
                ],
                id={"type": "screen-version-wrapper", "method": method},
                style={"display": "none"},
            )
        )
    return pickers


def build_dynamic_sidebar(feature_info):
    coord_opts = get_available_coordinate_systems(GLOBAL_DB_PATH)

    section_title_style = {
        "fontSize": "0.7rem",
        "textTransform": "uppercase",
        "letterSpacing": "1px",
        "opacity": 0.5,
        "marginBottom": "0.6rem",
    }

    input_style = {
        "backgroundColor": "#252525",
        "background": "#383B3E",
        "border": "1px solid #5f5f5f",
        "color": "#e5e5e5",
        "fontSize": "0.8rem",
    }

    button_style = {
        "backgroundColor": "#222",
        "border": "1px solid #333",
        "color": "#ddd",
        "fontSize": "0.75rem",
        "padding": "6px 10px",
    }

    children = []

    # PLOT CONTROLS
    children += [
        html.Div("Plot Controls", style=section_title_style),

        #  mode toggle
        dbc.Label("Plot Mode", className="small"),
        dcc.RadioItems(
            id="plot-mode-toggle",
            options=[
                {"label": "DR comparison", "value": "dr-comparison"},
                {"label": "Feature comparison", "value": "feature-comparison"},
            ],
            value="dr-comparison",
            labelStyle={"display": "block", "marginBottom": "4px"},
            inputStyle={"marginRight": "6px"},
            style={"fontSize": "0.8rem", "marginBottom": "0.75rem"},
        ),

        dbc.Label("Coordinate Systems", className="small"),
        dcc.Dropdown(
            id="coordinate-systems-checklist",
            options=[{"label": cs, "value": cs} for cs in coord_opts],
            multi=True,
            searchable=False,
            placeholder="Select DR methods",
        ),
        *_screen_version_pickers(coord_opts),

        html.Div([   # wrap so we can hide/show by mode
            dbc.Label("Color By", className="small mt-3"),
            dcc.Dropdown(
                id="color-feature-dropdown",
                options=_feature_dropdown_options(feature_info, CLUSTER_COLS),
                placeholder="Select feature",
                searchable=False,
            ),
        ], id="dr-color-feature-wrapper"),

        # feature comparison selector
        html.Div([
            dbc.Label("Features to Compare", className="small mt-3"),
            dcc.Dropdown(
                id="feature-comparison-dropdown",
                options=_feature_dropdown_options(feature_info, CLUSTER_COLS),
                multi=True,
                placeholder="Select features",
                searchable=False,
            ),
        ], id="feature-comparison-wrapper", style={"display": "none"}),


        # separate palette selectors for numeric vs categorical features
        dbc.Label("Continuous Palette", className="small mt-3"),
        dcc.Dropdown(
            id="continuous-palette-dropdown",
            options=[
                {"label": "viridis", "value": "viridis"},
                {"label": "plasma", "value": "plasma"},
                {"label": "inferno", "value": "inferno"},
            ],
            value="viridis",
            searchable=False,
        ),
        
        dbc.Label("Categorical Palette", className="small mt-3"),
        dcc.Dropdown(
            id="categorical-palette-dropdown",
            options=[
                {"label": "glasbey", "value": "glasbey"},
                {"label": "distinct", "value": "distinct"},
                {"label": "Category10", "value": "Category10"},
            ],
            value=DEFAULT_CATEGORICAL_PALETTE,
            searchable=False,
        ),

        dbc.Label("Pixel Spread", className="small mt-3"),
        dcc.Input(
            id="px-spread-input",
            type="number",
            min=1,
            step=1,
            value=3,
            style={**input_style, "width": "100%"},
        ),

        dbc.Label("rDNA Style", className="small mt-3"),
        dcc.RadioItems(
            id="rdna-style-toggle",
            options=[
                {"label": "Standard", "value": RDNA_STANDARD},
                {"label": "Highlight rDNA reads", "value": RDNA_HIGHLIGHT},
            ],
            value=RDNA_STANDARD,
            labelStyle={"display": "block", "marginBottom": "4px"},
            inputStyle={"marginRight": "6px"},
            style={"fontSize": "0.8rem"},
        ),
        html.Div([
            dbc.Label("rDNA Point Size", className="small mt-2"),
            dcc.Input(
                id="rdna-point-size-input",
                type="number",
                min=1,
                step=1,
                value=DEFAULT_RDNA_POINT_PX,
                style={**input_style, "width": "100%"},
            ),
        ], id="rdna-point-size-wrapper", style={"display": "none"}),

        dbc.Button(
            "Update Plots",
            id="update-plots-button",
            className="w-100 mt-3",
            style=button_style,
        ),
    ]

    # ACTIONS
    children += [
        html.Div("Actions", style=section_title_style),

        dbc.Button(
            "Export Bins",
            id="export-bins-button",
            className="w-100 mb-2",
            style=button_style,
        ),
    ]

    filter_children = []

    for feat in feature_info:
        nm, tp = feat['column_name'], feat['type']

        if tp == "continuous":
            filter_children.append(
                html.Div([
                    dbc.Label(nm, className="small"),
                    dbc.Row([
                        dbc.Col(
                            dcc.Input(
                                id={"type": "continuous-filter-min", "column_name": nm},
                                type="number",
                                placeholder="Min",
                                style={**input_style, "width": "100%"},
                            ),
                            width=6
                        ),
                        dbc.Col(
                            dcc.Input(
                                id={"type": "continuous-filter-max", "column_name": nm},
                                type="number",
                                placeholder="Max",
                                style={**input_style, "width": "100%"},
                            ),
                            width=6
                        ),
                    ], className="g-2"),
                ], className="mb-3")
            )

        else:
            filter_children.append(
                html.Div([
                    dbc.Label(nm, className="small"),
                    dcc.Dropdown(
                        id={"type": "cat-checklist", "column_name": nm},
                        multi=True,
                        placeholder="Select values",
                        style=input_style,
                    ),
                ], className="mb-3")
            )

    children += [
        html.Div("Filters (Advanced)", style=section_title_style),
        dbc.Accordion(
            [
                dbc.AccordionItem(
                    filter_children,
                    title="Show Filters"
                )
            ],
            start_collapsed=True,
            flush=True,
        ),
    ]

    sidebar_style = {
        "width": "18rem",
        "padding": "1.5rem 1rem",
        "overflowY": "auto",
        "backgroundColor": "#32383E",
        "borderRight": "1px solid #181818"}

    return html.Div(children, style=sidebar_style, className="sidebar")

##############################
# APP INITIALIZATION
##############################

external_stylesheets = [
    dbc.themes.SLATE,
    "https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.1/font/bootstrap-icons.css"
]

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)

def initialise_app_state():
    global feature_info, sidebar, nr_reads, nr_ordinations, count_badges, CLUSTER_COLS

    feature_info = parse_feature_types(GLOBAL_DB_PATH)
    CLUSTER_COLS = get_cluster_columns(GLOBAL_DB_PATH)
    sidebar = build_dynamic_sidebar(feature_info)
    nr_reads = get_number_of_reads(GLOBAL_DB_PATH)
    nr_ordinations = get_number_of_ordinations(GLOBAL_DB_PATH)
    count_badges = make_count_badges(GLOBAL_DB_PATH)


store_bins = dcc.Store(id='bins-store', data=[])
store_overlay = dcc.Store(id='overlay-store', data=[])
store_base_plots = dcc.Store(id='base-plots-store', data=None)   

##############################
# LAYOUT
##############################


def make_count_badges(db_path):
    conn = sqlite3.connect(db_path)
    try:
        nr_reads = conn.execute("SELECT COUNT(*) FROM features;").fetchone()[0]
        all_coords = conn.execute("PRAGMA table_info(coordinates);").fetchall()
        nr_ordinations = sum(
            1 for c in all_coords
            if c[1] not in ("sequence_id", "header")
            and not c[1].lower().startswith("st_"))

        # Feature types
        df_sample = pd.read_sql_query("SELECT * FROM features LIMIT 5;", conn)

        cat_count = 0
        num_count = 0

        for col in df_sample.columns:
            if col == "sequence_id":
                continue
            try:
                pd.to_numeric(df_sample[col].dropna().astype(str))
                num_count += 1
            except ValueError:
                cat_count += 1

    finally:
        conn.close()

    badge_style = {"background": "#32383E", "border": "1px solid #2f2f2f",
                   "color": "#D2D2D2", "fontSize": "0.75rem", "padding": "6px 10px", "borderRadius": "14px"}

    return html.Div(
        [
            dbc.Badge(f"Reads: {nr_reads:,}",color=None, style=badge_style, className="me-2"),
            dbc.Badge(f"Ordinations: {nr_ordinations}",color=None, style=badge_style, className="me-2"),
            dbc.Badge(f"Numerical: {num_count}",color=None, style=badge_style, className="me-2"),
            dbc.Badge(f"Categorical: {cat_count}",color=None, style=badge_style,),
        ],
        style={
            #"marginBottom": "1rem",
            "paddingTop": "1rem",
            "paddingLeft": "1rem",
            #"marginLeft": "18rem",  # align with main content
        }
    )



##############################
# APP LAYOUT
##############################
def build_layout():
    BANNER_HEIGHT = "90px"
    SIDEBAR_WIDTH = "18rem"

    # -----------------------
    # Banner (fixed top)
    # -----------------------
    banner = html.Div(
        [
            dbc.Container(
                [
                    dbc.Row(
                        [
                            dbc.Col(
                                html.Div([
                                    html.H2(
                                        "b2w",
                                        style={"margin": 0, "fontWeight": "600", "letterSpacing": "1px"},
                                    ),
                                    html.Div(
                                        "Interactive binning",
                                        style={"fontSize": "0.85rem", "opacity": 0.7},
                                    ),
                                ])
                            ),
                            dbc.Col(
                                html.Div(
                                    [
                                        html.Div(
                                            "kmer-ord",
                                            style={
                                                "textAlign": "right",
                                                "fontSize": "0.8rem",
                                                "opacity": 0.6,
                                            },
                                        ),
                                        html.Div(
                                            [
                                                dbc.Badge(
                                                    [html.I(className="bi bi-github me-1"),
                                                    "FDBoever/kmer-ord"],
                                                    href="https://github.com/FDBoever/kmer-ord",
                                                    target="_blank",
                                                    #color="secondary",
                                                    #className="me-2",
                                                    style={"fontSize": "0.7rem",
                                                        "background": "rgb(69, 95, 177)",
                                                        "color": "#fff",
                                                        "padding": "6px 7px",
                                                        "borderRadius": "4px"},
                                                ),
                                            ],
                                            style={"textAlign": "right", "marginTop": "6px"},
                                        ),
                                    ]
                                ),
                                width="auto",
                            ),
                        ],
                        align="center",
                        style={"height": BANNER_HEIGHT},
                    )
                ],
                fluid=True
            )
        ],
        style={
            "position": "fixed",
            "top": 0,
            "left": 0,
            "right": 0,
            "height": BANNER_HEIGHT,
            "background": "linear-gradient(90deg, #111111, #1c1c1c)",
            "zIndex": 1000,
            "borderBottom": "1px solid #2a2a2a",
        },
    )

    sidebar_style = {
        "flex": f"0 0 {SIDEBAR_WIDTH}",
        "maxWidth": SIDEBAR_WIDTH,
        "overflowY": "auto",
        "backgroundColor": "#1c1c1c"
    }

    main_content_style = {
        "flex": "1 1 auto",
        "overflow": "hidden",
        "display": "flex",
        "paddingRight": "2rem",
        "flexDirection": "column",
    }

    main_content = html.Div(
        [
            count_badges,
            dbc.Card(
                [
                    dbc.CardHeader("Visualise and create Bins"),
                    dbc.CardBody(
                        [   
                            # --- Resizable plots container: plots shrink/grow to fit box height ---
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Div(
                                                id='coordinates-plots-container',
                                                style={
                                                    "flex": "1 1 auto",
                                                    "minHeight": 0,
                                                    "display": "flex",
                                                    "flexDirection": "column",
                                                }
                                            ),
                                            html.Div(
                                                id='color-legend-container',
                                                style=shared_legend_container_style()
                                            ),
                                        ],
                                        style={
                                            "height": "100%",
                                            "display": "flex",
                                            "flexDirection": "column",
                                            "minHeight": 0,
                                        }
                                    )
                                ],
                                style={
                                    "height": "70vh",
                                    "minHeight": "450px",
                                    "resize": "vertical",
                                    "overflow": "hidden",
                                    "border": "1px solid #333",
                                    "padding": "8px",
                                    "flex": "0 0 auto",
                                }
                            ),
                            html.Div(
                                [
                                    dbc.InputGroup(
                                        [
                                            dbc.InputGroupText(
                                                "Bin name",
                                                style={
                                                    "backgroundColor": "#1e1e1e",
                                                    "border": "1px solid #3a3a3a",
                                                    "color": "#777",
                                                    "fontSize": "0.75rem",
                                                    "padding": "4px 10px",
                                                }
                                            ),
                                            dbc.Input(
                                                id='bin-name-input',
                                                type='text',
                                                placeholder='Enter bin name',
                                                style={
                                                    "backgroundColor": "#252525",
                                                    "border": "1px solid #3a3a3a",
                                                    "borderLeft": "none",
                                                    "color": "#ddd",
                                                    "fontSize": "0.78rem",
                                                }
                                            ),
                                        ],
                                        size="sm",
                                        style={"width": "260px", "flexShrink": "0"},
                                    ),
                                    html.Div(style={"width": "1px", "backgroundColor": "#2e2e2e", "alignSelf": "stretch"}),
                                    html.Div(
                                        [
                                            *[
                                                dbc.Button(
                                                    label,
                                                    id=btn_id,
                                                    size="sm",
                                                    style={
                                                        "backgroundColor": "#1e1e1e",
                                                        "border": "1px solid #3a3a3a",
                                                        "color": "#888",
                                                        "fontSize": "0.75rem",
                                                        "padding": "4px 14px",
                                                        "whiteSpace": "nowrap",
                                                    }
                                                )
                                                for label, btn_id in [
                                                    ("Create Bin",     "create-bin-button"),
                                                    ("Inspect Bin",    "inspect-bin-button"),
                                                    ("Overlay Points", "overlay-points-button"),
                                                    ("Clear Plots",    "clear-plots-button"),
                                                ]
                                            ],
                                        ],
                                        style={
                                            "display": "flex",
                                            "gap": "6px",
                                            "alignItems": "center",
                                            "flexWrap": "wrap",
                                        }
                                    ),
                                ],
                                style={
                                    "display": "flex",
                                    "alignItems": "center",
                                    "gap": "14px",
                                    "marginBottom": "10px",
                                    "flexWrap": "wrap",
                                }
                            ),
                            html.Div(id='error-message', className="mb-2"),
                            html.Div(id='bin-list-container', className="mb-3"),
                            html.Div(id='bin-table-container', className="mt-3")
                        ]
                    )
                ],
                className="m-3 w-100"
            )
        ],
        style=main_content_style
    )


    footer = html.Div(
        dbc.Container(
            dbc.Row(
                [
                    dbc.Col("2026 Green team / SAMS", width=6,
                            style={"fontSize": "0.8rem", "opacity": 0.6}),
                    dbc.Col("Version 1.0", width=6,
                            style={"textAlign": "right", "fontSize": "0.8rem", "opacity": 0.6}),
                ]
            ),
            fluid=True
        ),
        style={
            "padding": "10px 10px",
            "borderTop": "1px solid #2a2a2a",
            "backgroundColor": "#111111",
            "width": "100%",
        }
    )

    # -----------------------
    layout = html.Div(
        [
            banner,

            html.Div(
                [
                    # Sidebar + main content row
                    html.Div([html.Div(sidebar, style=sidebar_style),
                            html.Div(main_content, style=main_content_style)],
                        style={"display": "flex",
                            "marginTop": BANNER_HEIGHT,
                            "minHeight": "calc(100vh - " + BANNER_HEIGHT + ")"}
                    ),
                    footer,
                ],
                className="dbc",
                style={"display": "flex", "flexDirection": "column"}
            ),
            store_bins,
            store_overlay,
            store_base_plots, #NEW
            # Disabled until Export is clicked. Polls the in-process progress
            # dict so the status strip can move while the export thread runs.
            dcc.Interval(
                id="export-progress-interval",
                interval=1000,
                disabled=True,
            ),
        ]
    )
    return layout



##############################
# CATEGORICAL OPTIONS CALLBACK
##############################
@app.callback(
    Output({'type':'cat-checklist','column_name':MATCH}, 'options'),
    Input({'type':'cat-checklist','column_name':MATCH}, 'id')
)
def populate_categorical_options(matching_id):
    col = matching_id["column_name"]
    conn = sqlite3.connect(GLOBAL_DB_PATH)
    try:
        res = conn.execute(f"SELECT DISTINCT {col} FROM features "
                           f"ORDER BY {col} LIMIT 200;").fetchall()
        unique_vals = [r[0] for r in res if r[0] is not None]
    finally:
        conn.close()
    return [{"label":str(v),"value":v} for v in unique_vals]


##############################
# MAIN PLOT CALLBACK (RESPONSIVE SIZING)
##############################
@app.callback(
    Output('coordinates-plots-container', 'children'),
    Output('color-legend-container', 'children'),
    Output('base-plots-store', 'data'),
    Input('update-plots-button', 'n_clicks'),
    Input('overlay-store', 'data'),
    State('plot-mode-toggle', 'value'),
    State('coordinate-systems-checklist', 'value'),
    State('color-feature-dropdown', 'value'),
    State('feature-comparison-dropdown', 'value'),
    State('continuous-palette-dropdown', 'value'),
    State('categorical-palette-dropdown', 'value'),
    State({'type': 'continuous-filter-min', 'column_name': ALL}, 'value'),
    State({'type': 'continuous-filter-min', 'column_name': ALL}, 'id'),
    State({'type': 'continuous-filter-max', 'column_name': ALL}, 'value'),
    State({'type': 'continuous-filter-max', 'column_name': ALL}, 'id'),
    State({'type': 'cat-checklist', 'column_name': ALL}, 'value'),
    State({'type': 'cat-checklist', 'column_name': ALL}, 'id'),
    State('px-spread-input', 'value'),
    State({'type': 'screen-version', 'method': ALL}, 'value'),
    State({'type': 'screen-version', 'method': ALL}, 'id'),
    State('rdna-style-toggle', 'value'),
    State('rdna-point-size-input', 'value'),
    prevent_initial_call=True
)
@_logged_action("bin_plot_update", "Plot update")
def update_multiple_coord_plots(
    _btn, overlay_headers,
    plot_mode,
    selected_coords, selected_feature, selected_features,
    continuous_palette, categorical_palette,
    all_min_vals, all_min_ids,
    all_max_vals, all_max_ids,
    all_cat_vals, all_cat_ids,
    px_spread,
    version_values=None, version_ids=None,
    rdna_style=RDNA_STANDARD, rdna_point_px=None,
):
    if not selected_coords:
        return [], "", None
    selected_methods = [selected_coords] if isinstance(selected_coords, str) else list(selected_coords)
    # Each chosen hyperparameter version is drawn as its own embedding.
    selected_coords = effective_coordinate_systems(selected_methods, version_values, version_ids)

    triggered = ctx.triggered_id
    cache_base = (triggered == 'update-plots-button')

    # single-select DR in feature mode arrives as string
    if isinstance(selected_coords, str):
        selected_coords = [selected_coords]

    # guard against accidental string splitting
    if isinstance(selected_features, str):
        selected_features = [selected_features]

    fv = {}
    for v, i in zip(all_min_vals, all_min_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["min"] = v
    for v, i in zip(all_max_vals, all_max_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["max"] = v
    for vals, i in zip(all_cat_vals, all_cat_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["cat"] = vals

    # unified panel specs
    panel_specs = []

    if plot_mode == "feature-comparison":
        if not selected_coords or len(selected_methods) != 1 or not selected_features:
            return [], "Select exactly one coordinate system and one or more features.", None

        # One row of feature panels per chosen version of the embedding.
        for cs in selected_coords:
            for feat in selected_features:
                title = _feature_panel_title(feat)
                if len(selected_coords) > 1:
                    title = f"{title} · {coordinate_system_label(cs)}"
                panel_specs.append({
                    "panel_id": f"{cs}__{feat}",
                    "coordinate_system": cs,
                    "feature": feat,
                    "title": title,
                })

        feature_cols_to_load = list(selected_features)
        coord_systems_to_load = list(selected_coords)

    else:
        if not selected_coords:
            return [], "", None

        for cs in selected_coords:
            panel_specs.append({
                "panel_id": cs,
                "coordinate_system": cs,
                "feature": selected_feature,
                "title": coordinate_system_label(cs),
            })

        feature_cols_to_load = [selected_feature] if selected_feature else None
        coord_systems_to_load = list(selected_coords)

    df = load_coordinates_from_db(
        db_path=GLOBAL_DB_PATH,
        coordinate_systems=coord_systems_to_load,
        feature_cols=feature_cols_to_load,
        filter_values=fv
    )
    # Only labelled rDNA columns have an entry; everything else is drawn as usual.
    highlights = {}
    if rdna_style == RDNA_HIGHLIGHT and len(df):
        for feature in feature_cols_to_load or []:
            groups = rdna_highlight(GLOBAL_DB_PATH, feature)
            if groups is not None:
                highlights[feature] = groups
    _note_action(
        mode=plot_mode,
        embeddings="+".join(coordinate_system_label(cs) for cs in coord_systems_to_load),
        colour="+".join(
            DENSITY_LABEL if feature == DENSITY_FEATURE else str(feature)
            for feature in (feature_cols_to_load or [])
        ) or "none",
        filters=_format_bin_filters(fv) or "none",
        rdna_style=RDNA_HIGHLIGHT if highlights else None,
        overlay=len(overlay_headers) if overlay_headers else None,
        panels=len(panel_specs),
        rows=len(df),
    )

    n_plots = len(panel_specs)

    if n_plots == 1:
        plots_per_row = 1
    elif n_plots == 2:
        plots_per_row = 2
    else:
        plots_per_row = 3
    if plot_mode == "feature-comparison" and len(selected_coords) > 1:
        # Keep each version's features on one row so rows compare versions.
        plots_per_row = min(len(selected_features), 3)

    rows = ceil(n_plots / plots_per_row)
    row_comps = []
    serialized_rows = []

    for r in range(rows):
        slice_panels = panel_specs[r * plots_per_row:(r + 1) * plots_per_row]
        cols = []
        serialized_row = []
        col_width = max(1, int(12 / plots_per_row))

        for panel in slice_panels:
            cs = panel["coordinate_system"]
            panel_feature = panel["feature"]
            panel_title = panel["title"]
            panel_id = panel["panel_id"]

            xcol, ycol = f"x_{cs}", f"y_{cs}"

            fig = go.Figure()
            fig.update_layout(template="plotly_dark")

            # choose numeric vs categorical palette automatically
            if panel_feature is not None and panel_feature in df.columns:
                if pd.api.types.is_numeric_dtype(df[panel_feature]):
                    panel_palette = continuous_palette
                else:
                    panel_palette = categorical_palette
            else:
                panel_palette = continuous_palette

            if panel_feature in highlights:
                base_img = create_highlight_image(
                    df, xcol, ycol, highlights[panel_feature],
                    point_px=rdna_point_px or DEFAULT_RDNA_POINT_PX,
                )
            else:
                base_img = create_datashader_image(
                    df, xcol, ycol, panel_feature, panel_palette,
                    px_spread=px_spread,
                    cluster_cols=CLUSTER_COLS,
                )
            fig.add_layout_image({
                "source": base_img,
                "xref": "x", "yref": "y",
                "x": df[xcol].min(), "y": df[ycol].max(),
                "sizex": df[xcol].max() - df[xcol].min(),
                "sizey": df[ycol].max() - df[ycol].min(),
                "sizing": "stretch",
                "opacity": 1.0,
                "layer": "below"
            })

            if overlay_headers:
                df['overlay_flag'] = df['header'].isin(overlay_headers).astype('category')
                cvs = ds.Canvas(plot_width=500, plot_height=500)
                agg = cvs.points(df, xcol, ycol, ds.count_cat('overlay_flag'))
                color_key = {False: 'red', True: 'green'}
                overlay_img = tf.shade(agg, color_key=color_key, how='eq_hist')

                px_spread_use = 1 if px_spread is None or px_spread <= 0 else int(px_spread)

                overlay_img = tf.spread(overlay_img, px=px_spread_use)
                overlay_img = overlay_img.to_pil().convert("RGBA")
                fig.add_layout_image({
                    "source": overlay_img,
                    "xref": "x", "yref": "y",
                    "x": df[xcol].min(), "y": df[ycol].max(),
                    "sizex": df[xcol].max() - df[xcol].min(),
                    "sizey": df[ycol].max() - df[ycol].min(),
                    "sizing": "stretch",
                    "opacity": 1.0,
                    "layer": "above"
                })

            fig.update_layout(
                dragmode='lasso',
                yaxis_scaleanchor="x",
                xaxis=dict(
                    visible=False,
                    range=[df[xcol].min(), df[xcol].max()],
                    autorange=False,
                    constrain='domain'
                ),
                yaxis=dict(
                    visible=False,
                    range=[df[ycol].min(), df[ycol].max()],
                    autorange=False,
                    constrain='domain'
                ),
                margin=dict(l=10, r=10, t=10, b=10)
            )

            graph_container = html.Div(
                dcc.Graph(
                    id={
                        "type": "scatter-plot",
                        "index": panel_id,
                        "coordinate_system": cs
                    },
                    figure=fig,
                    config={"responsive": True},
                    style={"height": "100%", "width": "100%"}
                ),
                style={
                    "width": "100%",
                    "height": "100%",
                    "minHeight": 0,
                    "overflow": "hidden",
                    "border": "1px solid #444"
                }
            )

            # With several versions of the embedding every row shows the same
            # features, so the legends are drawn once, under the last row.
            # That only holds while one version fills exactly one row.
            legends_once = len(selected_coords) > 1 and len(selected_features or []) <= 3
            if plot_mode == "feature-comparison" and (not legends_once or r == rows - 1):
                # assumes create_panel_legend always returns (component, type)
                if panel_feature in highlights:
                    panel_legend = _highlight_legend(df, highlights[panel_feature])
                    panel_legend_type = "categorical"
                else:
                    panel_legend, panel_legend_type = create_panel_legend(
                        df=df,
                        feature_name=panel_feature,
                        continuous_palette=continuous_palette,
                        categorical_palette=categorical_palette
                    )
            else:
                panel_legend, panel_legend_type = None, None

            if cache_base:
                serialized_row.append({
                    "coordinate_system": cs,
                    "panel_id": panel_id,
                    "panel_title": panel_title,
                    "figure": figure_to_serializable(fig)
                })

            cols.append(
                dbc.Col(
                    [
                        html.H5(
                            panel_title,
                            style={
                                "color": "white",
                                "textAlign": "center",
                                "marginBottom": "6px",
                                "flex": "0 0 auto",
                            }
                        ),
                        html.Div(
                            graph_container,
                            style={
                                "flex": "1 1 auto",
                                "minHeight": 0,
                                "display": "flex",
                                "flexDirection": "column",
                            }
                        ),

                        # fixed legend slot + same padding/margins for continuous and categorical
                        html.Div(
                            panel_legend,
                            className="panel-legend-slot",
                            style=panel_legend_slot_style(),
                        ) if panel_legend is not None else html.Div()
                    ],
                    width=col_width,
                    style=feature_panel_col_style(),
                )
            )

        if cache_base:
            serialized_rows.append(serialized_row)

        row_comps.append(
            dbc.Row(
                cols,
                justify="center",
                #className="mb-2",
                style=feature_panel_row_style(plots_per_row),
            )
        )

    # Shared legend only for DR comparison mode
    legend_component = ""
    if plot_mode == "dr-comparison":
        if selected_feature in highlights:
            legend_component = html.Div([
                html.Div(f"Legend: {selected_feature}",
                         style={"color": "white", "marginBottom": "4px", "textAlign": "center"}),
                _highlight_legend(df, highlights[selected_feature]),
            ])
        elif (
            selected_feature
            and selected_feature != DENSITY_FEATURE
            and selected_feature in df.columns
        ):
            if pd.api.types.is_numeric_dtype(df[selected_feature]):
                if df[selected_feature].notna().any():
                    vmin = float(df[selected_feature].min())
                    vmax = float(df[selected_feature].max())

                    if vmin != vmax:
                        cmap_name = continuous_palette if continuous_palette in plt.colormaps() else "viridis"
                        cmap = plt.get_cmap(cmap_name)

                        colorscale = []
                        for i in range(256):
                            frac = i / 255.0
                            r, g, b, _ = cmap(frac)
                            colorscale.append([
                                frac,
                                f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})"
                            ])

                        legend_trace = go.Scatter(
                            x=[0, 1],
                            y=[0, 1],
                            mode='markers',
                            marker=dict(
                                size=0.0001,
                                color=[vmin, vmax],
                                colorscale=colorscale,
                                showscale=True,
                                colorbar=dict(
                                    title=dict(text=selected_feature, font=dict(color='white')),
                                    tickfont=dict(color='white'),
                                    orientation='h',
                                    x=0.5,
                                    xanchor='center',
                                    thickness=15,
                                    len=0.8,
                                ),
                            ),
                            hoverinfo='none',
                            showlegend=False
                        )

                        legend_fig = go.Figure(data=[legend_trace])
                        legend_fig.update_xaxes(visible=False)
                        legend_fig.update_yaxes(visible=False)
                        legend_fig.update_layout(
                            margin=dict(l=40, r=40, t=10, b=20),
                            height=120,
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='white')
                        )

                        legend_component = dcc.Graph(
                            figure=legend_fig,
                            style={"height": "120px"}
                        )
                    else:
                        legend_component = html.Div(
                            f"Legend: {selected_feature} has a constant value ({vmin}).",
                            style={"color": "white"}
                        )
            else:
                entries = _categorical_legend_entries(df[selected_feature], categorical_palette)
                if entries:
                    items = []
                    for cat, color in entries:
                        items.append(
                            html.Div(
                                [
                                    html.Span(
                                        style={
                                            "display": "inline-block",
                                            "width": "12px",
                                            "height": "12px",
                                            "marginRight": "6px",
                                            "backgroundColor": color,
                                            "border": "1px solid #ccc",
                                            "verticalAlign": "middle"
                                        }
                                    ),
                                    html.Span(str(cat), style={"verticalAlign": "middle"})
                                ],
                                title=str(cat),
                                style={
                                    "display": "inline-block",
                                    "marginRight": "12px",
                                    "marginBottom": "4px"
                                }
                            )
                        )

                    legend_component = html.Div(
                        [
                            html.Div(
                                f"Legend: {selected_feature}",
                                style={"marginBottom": "4px"}
                            ),
                            html.Div(items)
                        ],
                        style={"color": "white"}
                    )
        else:
            legend_component = _density_legend(compact=False)
    else:
        legend_component = html.Div()

    plots_grid = html.Div(
        row_comps,
        style={
            "height": "110%",
            "display": "flex",
            "flexDirection": "column",
            "gap": "8px",
            "minHeight": 0,
        }
    )

    if cache_base:
        return plots_grid, legend_component, serialized_rows
    else:
        return plots_grid, legend_component, dash.no_update
        
##############################
# PLOT MODE UI CALLBACK
##############################
@app.callback(
    Output("dr-color-feature-wrapper", "style"),
    Output("feature-comparison-wrapper", "style"),
    Output("coordinate-systems-checklist", "multi"),
    Input("plot-mode-toggle", "value"),
)
def toggle_plot_mode_ui(plot_mode):
    if plot_mode == "feature-comparison":
        return {"display": "none"}, {"display": "block"}, False   # single DR in feature mode
    return {"display": "block"}, {"display": "none"}, True        # multi DR in DR mode

@app.callback(
    Output("rdna-point-size-wrapper", "style"),
    Input("rdna-style-toggle", "value"),
)
def toggle_rdna_point_size(style):
    return {"display": "block" if style == RDNA_HIGHLIGHT else "none"}

@app.callback(
    Output({"type": "screen-version-wrapper", "method": ALL}, "style"),
    Input("coordinate-systems-checklist", "value"),
    State({"type": "screen-version-wrapper", "method": ALL}, "id"),
)
def toggle_screen_version_pickers(selected_methods, wrapper_ids):
    """Show the Hyperparameters picker of each selected method."""
    if isinstance(selected_methods, str):
        selected_methods = [selected_methods]
    selected = set(selected_methods or [])
    return [
        {"display": "block"} if wrapper_id["method"] in selected else {"display": "none"}
        for wrapper_id in wrapper_ids
    ]


##############################
# CLEAN PLOTS CALLBACK  - triggering button returns all plots to the state they were last time Update Plots was used.
##############################
@app.callback(
    Output('coordinates-plots-container', 'children', allow_duplicate=True),
    Output('color-legend-container', 'children', allow_duplicate=True),
    Output('overlay-store', 'data', allow_duplicate=True),
    Input('clear-plots-button', 'n_clicks'),
    State('base-plots-store', 'data'),
    State('color-legend-container', 'children'),
    prevent_initial_call=True
)
def clear_plots_to_base(_n, base_plots_data, current_legend):
    if not base_plots_data:
        return dash.no_update, dash.no_update, []

    # Restore last cached base figures without re-running Datashader
    row_comps = build_plot_grid_from_serialized(base_plots_data)

    # Clear overlay-store so future plot actions start clean
    return row_comps, current_legend, []

##############################
# OVERLAY POINTS CALLBACK
##############################
@app.callback(
    Output('overlay-store','data'),
    Input('overlay-points-button','n_clicks'),
    State({'type':'scatter-plot','index':ALL,'coordinate_system':ALL}, 'selectedData'),  # match the full graph id shape
    State({'type':'scatter-plot','index':ALL,'coordinate_system':ALL}, 'id'),   
    State('coordinate-systems-checklist','value'),
    State({'type':'continuous-filter-min','column_name':ALL}, 'value'),
    State({'type':'continuous-filter-min','column_name':ALL}, 'id'),
    State({'type':'continuous-filter-max','column_name':ALL}, 'value'),
    State({'type':'continuous-filter-max','column_name':ALL}, 'id'),
    State({'type':'cat-checklist','column_name':ALL}, 'value'),
    State({'type':'cat-checklist','column_name':ALL}, 'id'),
    prevent_initial_call=True
)
@_logged_action("bin_overlay", "Overlay points")
def overlay_points(
    n, all_sel, all_plot_ids, selected_coords,  
    all_min_vals, all_min_ids,
    all_max_vals, all_max_ids,
    all_cat_vals, all_cat_ids
):
    fv = {}
    for v, i in zip(all_min_vals, all_min_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["min"] = v
    for v, i in zip(all_max_vals, all_max_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["max"] = v
    for vals, i in zip(all_cat_vals, all_cat_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["cat"] = vals

    # The drawn panels say which embeddings (and screened versions) are in
    # use; the dropdown only names the methods.
    selected_coords = list(dict.fromkeys(
        graph_id["coordinate_system"] for graph_id in all_plot_ids
    ))
    if not selected_coords:
        return []

    df = load_coordinates_from_db(
        db_path=GLOBAL_DB_PATH,
        coordinate_systems=selected_coords,
        feature_cols=None,   
        filter_values=fv
    )

    headers = set()
    # for sel, cs in zip(all_sel, selected_coords):
    for sel, graph_id in zip(all_sel, all_plot_ids):  
        if sel and 'lassoPoints' in sel:
            cs = graph_id["coordinate_system"]        
            xcol, ycol = f"x_{cs}", f"y_{cs}"
            pts = list(zip(sel['lassoPoints']['x'], sel['lassoPoints']['y']))
            path = Path(pts)
            mask = path.contains_points(df[[xcol, ycol]].values)
            headers.update(df.loc[mask, 'header'])

    _note_action(
        embeddings="+".join(coordinate_system_label(cs) for cs in selected_coords), rows=len(headers)
    )
    return list(headers)


def _has_quality_string(value) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _bin_record_header(header, full_header, has_full_header: bool) -> str:
    if has_full_header and not pd.isna(full_header):
        return str(full_header)
    return str(header)


def write_bin_sequences(records: pd.DataFrame, out_dir: str, bin_name: str) -> str:
    """Write one bin as FASTQ only when every row has a quality string.

    A file named .fastq that also contains '>' records is not valid FASTQ,
    so a partial quality column falls back to FASTA for the whole bin.

    iterrows() builds a Series per read and dominated export time after the
    CSV had already been written. Zip the columns instead. The format rule
    is unchanged.
    """
    has_full_header = "full_header" in records.columns
    write_fastq = (
        not records.empty
        and "qualities" in records.columns
        and bool(records["qualities"].map(_has_quality_string).all())
    )

    # An empty frame has nothing to zip. Skip the column reads so a header-less
    # empty frame still produces an empty FASTA, matching the old iterrows path.
    if records.empty:
        headers = []
        sequences = []
        full_headers = None
        qualities = None
    else:
        headers = records["header"].tolist()
        sequences = records["sequence"].tolist()
        full_headers = records["full_header"].tolist() if has_full_header else None
        qualities = records["qualities"].tolist() if write_fastq else None

    if write_fastq:
        out_path = os.path.join(out_dir, f"{bin_name}.fastq")
        with open(out_path, "w") as handle:
            for index, header in enumerate(headers):
                full_header = full_headers[index] if full_headers is not None else None
                resolved = _bin_record_header(header, full_header, has_full_header)
                handle.write(
                    f"@{resolved}\n{sequences[index]}\n+\n{qualities[index]}\n"
                )
        return out_path

    out_path = os.path.join(out_dir, f"{bin_name}.fasta")
    with open(out_path, "w") as handle:
        for index, header in enumerate(headers):
            full_header = full_headers[index] if full_headers is not None else None
            resolved = _bin_record_header(header, full_header, has_full_header)
            handle.write(f">{resolved}\n{sequences[index]}\n")
    return out_path


def bin_export_format_note(paths) -> str:
    """Name the sequence format actually written for the status line."""
    suffixes = {os.path.splitext(path)[1] for path in paths}
    if suffixes == {".fastq"}:
        return "FASTQ"
    if suffixes == {".fasta"}:
        return "FASTA"
    if not suffixes:
        return "no sequence files"
    return "FASTQ and FASTA"


# SQLite binds at most 999 variables. 900 leaves room for the rest of the query.
FASTA_EXPORT_CHUNK_SIZE = 900
# A multi-million-read bin would otherwise write one log line per chunk.
FASTA_CHUNK_LOG_EVERY = 10
EXPORT_STARTED = "Export started…"
EXPORT_ALREADY_RUNNING = "Export already running."

_export_lock = threading.Lock()
_export_thread = None


def _fresh_export_state():
    return {
        "running": False,
        "message": "",
        "stage": "idle",
        "bin_index": None,
        "bin_total": None,
        "error": None,
        "history": [],
    }


_export_state = _fresh_export_state()


def reset_export_progress() -> None:
    """Clear the in-process export status. Tests call this between cases."""
    global _export_state, _export_thread
    with _export_lock:
        _export_state = _fresh_export_state()
        _export_thread = None


def export_progress_snapshot() -> dict:
    with _export_lock:
        snapshot = {key: value for key, value in _export_state.items() if key != "history"}
        snapshot["history"] = list(_export_state["history"])
        return snapshot


def export_progress_history() -> list:
    with _export_lock:
        return list(_export_state["history"])


def wait_for_export(timeout: float = 5.0) -> None:
    """Block until the current export thread finishes. Used by tests."""
    with _export_lock:
        thread = _export_thread
    if thread is None:
        return
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError("bin export did not finish")


def _should_log_fasta_chunk(index: int, n_chunks: int, every: int = FASTA_CHUNK_LOG_EVERY) -> bool:
    """Log every chunk when there are few; otherwise the first, last, and every Nth.

    ``index`` is 1-based.
    """
    if n_chunks <= every:
        return True
    return index == 1 or index == n_chunks or index % every == 0


def _note_export_progress(message, *, stage, bin_index=None, bin_total=None, log=True):
    """Record the latest stage. ``log=False`` updates the GUI line without a log row."""
    if log:
        info(message)
    with _export_lock:
        _export_state["message"] = message
        _export_state["stage"] = stage
        if bin_index is not None:
            _export_state["bin_index"] = bin_index
        if bin_total is not None:
            _export_state["bin_total"] = bin_total
        if log:
            _export_state["history"].append(message)


def _finish_export(message, error=None):
    with _export_lock:
        _export_state["running"] = False
        _export_state["message"] = message
        _export_state["stage"] = "error" if error else "complete"
        _export_state["error"] = error
        _export_state["history"].append(message)


def _export_finished_message(output_dir, sequence_paths) -> str:
    format_note = bin_export_format_note(sequence_paths)
    return (
        f"Bins exported to {output_dir} "
        f"({format_note}; using full headers when available)."
    )


class _MixedQualities(Exception):
    """A bin being streamed as FASTQ met a record without a quality string."""


class _BinSequenceWriter:
    """Write one bin's records to disk as they arrive.

    The export used to build one DataFrame holding every sequence and quality
    string of a bin before writing anything, which cost about 3 GB of memory
    per gigabase in the bin. Records are now written chunk by chunk, so memory
    no longer depends on the size of the bin.

    The file is written under a ``.partial`` name and renamed when the bin is
    complete, so an interrupted export never leaves a truncated file that
    looks finished.
    """

    def __init__(self, out_dir: str, bin_name: str, write_fastq: bool, columns):
        self.write_fastq = write_fastq
        self._header = columns.index("header")
        self._sequence = columns.index("sequence")
        self._full_header = columns.index("full_header") if "full_header" in columns else None
        self._qualities = columns.index("qualities") if "qualities" in columns else None
        suffix = ".fastq" if write_fastq else ".fasta"
        self.final_path = os.path.join(out_dir, f"{bin_name}{suffix}")
        self.partial_path = self.final_path + ".partial"
        self.records = 0
        self._handle = open(self.partial_path, "w")

    def write_rows(self, rows) -> None:
        """Append one chunk. ``rows`` are tuples in the order of ``columns``."""
        if not rows:
            return
        i_header, i_sequence = self._header, self._sequence
        i_full, i_qual = self._full_header, self._qualities
        has_full_header = i_full is not None
        if has_full_header:
            names = [
                _bin_record_header(row[i_header], row[i_full], True) for row in rows
            ]
        else:
            names = [str(row[i_header]) for row in rows]

        if self.write_fastq:
            # Checked before anything from this chunk is written, so the
            # caller can restart the bin as FASTA from a clean file.
            if not all(_has_quality_string(row[i_qual]) for row in rows):
                raise _MixedQualities()
            parts = [
                f"@{name}\n{row[i_sequence]}\n+\n{row[i_qual]}\n"
                for name, row in zip(names, rows)
            ]
        else:
            parts = [
                f">{name}\n{row[i_sequence]}\n" for name, row in zip(names, rows)
            ]
        self._handle.write("".join(parts))
        self.records += len(rows)

    def commit(self) -> str:
        self._handle.close()
        os.replace(self.partial_path, self.final_path)
        return self.final_path

    def abort(self) -> None:
        try:
            self._handle.close()
        finally:
            if os.path.exists(self.partial_path):
                os.remove(self.partial_path)


def _fasta_select_columns(db_path) -> list:
    """Columns of the fasta table to export, in SELECT order."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(fasta);")
        cols = [row[1] for row in cursor.fetchall()]
    finally:
        conn.close()
    select_cols = ["header", "sequence"]
    if "full_header" in cols:
        select_cols.insert(1, "full_header")
    if "qualities" in cols:
        select_cols.append("qualities")
    return select_cols


def _iter_fasta_chunks(db_path, headers, chunk_size, threads, select_sql):
    """Yield ``(chunk_index, rows)`` for each batch of headers, in header order.

    Rows come straight from the SQLite cursor. Going through a DataFrame
    copied every sequence and quality string twice more (into the frame and
    back out to Python strings) for no benefit to a writer that only needs
    the strings once.

    With more than one thread, batches are read ahead by a pool of readers that
    each hold their own SQLite connection (sqlite3 releases the GIL while it
    reads pages). At most ``2 * threads`` chunks are in flight, so read-ahead
    memory is bounded by that many chunks whatever the bin size, and the
    caller still receives the chunks in order.
    """
    batches = [headers[start:start + chunk_size] for start in range(0, len(headers), chunk_size)]
    connections = []
    connections_lock = threading.Lock()
    local = threading.local()

    def fetch(batch):
        conn = getattr(local, "conn", None)
        if conn is None:
            conn = get_connection(db_path)
            local.conn = conn
            with connections_lock:
                connections.append(conn)
        placeholders = ", ".join("?" * len(batch))
        query = (
            f"SELECT {select_sql} FROM fasta "
            f"WHERE header IN ({placeholders});"
        )
        return conn.execute(query, batch).fetchall()

    try:
        if threads <= 1 or len(batches) <= 1:
            for chunk_index, batch in enumerate(batches, start=1):
                yield chunk_index, fetch(batch)
            return

        window = threads * 2
        pending = deque()
        pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="bin-export-read")
        try:
            for chunk_index, batch in enumerate(batches, start=1):
                pending.append((chunk_index, pool.submit(fetch, batch)))
                if len(pending) >= window:
                    index, future = pending.popleft()
                    yield index, future.result()
            while pending:
                index, future = pending.popleft()
                yield index, future.result()
        finally:
            for _index, future in pending:
                future.cancel()
            pool.shutdown(wait=True)
    finally:
        with connections_lock:
            for conn in connections:
                conn.close()


def _stream_bin_sequences(db_path, headers, output_dir, name, chunk_size, threads,
                          select_columns, write_fastq, bin_index, bin_total):
    """Write one bin's sequence file. Returns ``(path or None, records, bytes)``.

    Raises _MixedQualities, after removing the partial file, when the bin was
    being written as FASTQ and a record without qualities turns up.
    """
    n_chunks = ceil(len(headers) / chunk_size)
    writer = _BinSequenceWriter(output_dir, name, write_fastq, select_columns)
    select_sql = ", ".join(select_columns)
    try:
        for chunk_index, rows in _iter_fasta_chunks(db_path, headers, chunk_size, threads, select_sql):
            writer.write_rows(rows)
            _note_export_progress(
                f"Bin '{name}': fasta chunk {chunk_index}/{n_chunks} "
                f"({writer.records:,} of {len(headers):,} reads written)",
                stage="fasta",
                bin_index=bin_index,
                bin_total=bin_total,
                # About ten progress lines per bin however large it is. Every
                # tenth chunk was 230 lines for a two-million-read bin.
                log=_should_log_fasta_chunk(
                    chunk_index, n_chunks,
                    every=max(FASTA_CHUNK_LOG_EVERY, ceil(n_chunks / 10)),
                ),
            )
    except BaseException:
        writer.abort()
        raise
    if writer.records == 0:
        writer.abort()
        return None, 0, 0
    path = writer.commit()
    return path, writer.records, os.path.getsize(path)


def _resolve_export_threads(threads) -> int:
    if threads is None:
        threads = EXPORT_THREADS
    try:
        return max(1, int(threads))
    except (TypeError, ValueError):
        return 1


def _export_bin(bin_entry, bin_index, n_bins, db_path, output_dir, chunk_size, threads):
    """Export one bin. Returns the sequence file path, or None if none was written."""
    name = bin_entry["bin_name"]
    coordinate_system = bin_entry.get("coordinate_system")
    polygon = bin_entry.get("polygon") or []
    filters = _format_bin_filters(bin_entry.get("filters")) or "none"
    _note_export_progress(
        (
            f"Bin {bin_index}/{n_bins} '{name}': {coordinate_system_label(coordinate_system)}, "
            f"{len(polygon)} polygon points, filters: {filters}"
        ),
        stage="bin",
        bin_index=bin_index,
        bin_total=n_bins,
    )

    started = time.perf_counter()
    df_filt = bin_rows(db_path, coordinate_system, polygon, bin_entry.get("filters"))
    _note_export_progress(
        (
            f"Bin '{name}': spatial query finished in "
            f"{format_duration(time.perf_counter() - started)}, {len(df_filt):,} rows"
        ),
        stage="spatial",
        bin_index=bin_index,
        bin_total=n_bins,
    )

    csv_path = os.path.join(output_dir, f"{name}.csv")
    df_filt.to_csv(csv_path, index=False)
    _note_export_progress(
        f"Bin '{name}': wrote CSV {csv_path} ({format_bytes(os.path.getsize(csv_path))})",
        stage="csv",
        bin_index=bin_index,
        bin_total=n_bins,
    )

    if "header" not in df_filt.columns:
        _note_export_progress(
            f"Bin '{name}': spatial result has no header column; skipped sequences",
            stage="sequences",
            bin_index=bin_index,
            bin_total=n_bins,
        )
        return None, 0

    headers = df_filt["header"].unique().tolist()
    del df_filt
    if not headers:
        _note_export_progress(
            f"Bin '{name}': spatial query returned no sequences",
            stage="sequences",
            bin_index=bin_index,
            bin_total=n_bins,
        )
        return None, 0

    select_columns = _fasta_select_columns(db_path)
    has_qualities = "qualities" in select_columns
    write_started = time.perf_counter()
    stream_args = (db_path, headers, output_dir, name, chunk_size, threads, select_columns)
    try:
        out_path, n_records, n_bytes = _stream_bin_sequences(
            *stream_args, has_qualities, bin_index, n_bins
        )
    except _MixedQualities:
        # FASTQ needs a quality string on every record. Same rule as before:
        # one record without qualities makes the whole bin FASTA.
        _note_export_progress(
            f"Bin '{name}': some records have no quality string; writing FASTA instead of FASTQ",
            stage="fasta",
            bin_index=bin_index,
            bin_total=n_bins,
        )
        out_path, n_records, n_bytes = _stream_bin_sequences(
            *stream_args, False, bin_index, n_bins
        )

    if out_path is None:
        _note_export_progress(
            f"Bin '{name}': no sequences found for {len(headers)} headers",
            stage="sequences",
            bin_index=bin_index,
            bin_total=n_bins,
        )
        return None, 0

    elapsed = time.perf_counter() - write_started
    suffix = os.path.splitext(out_path)[1].lstrip(".").upper()
    rate = n_bytes / elapsed / (1024 * 1024) if elapsed > 0 else 0.0
    _note_export_progress(
        (
            f"Bin '{name}': wrote {out_path} "
            f"({suffix}, {n_records} rows, {format_bytes(n_bytes)}, "
            f"{format_duration(elapsed)}, {rate:.0f} MB/s)"
        ),
        stage="sequences",
        bin_index=bin_index,
        bin_total=n_bins,
    )
    return out_path, n_records


def run_bin_export(bins_data, db_path, output_dir, chunk_size=None, threads=None) -> str:
    """Export every bin. Each stage is logged before the next one starts.

    Bins are exported one after another; ``threads`` readers work inside the
    current bin. Each bin gets its own row in the benchmark log.
    """
    if chunk_size is None:
        chunk_size = EXPORT_CHUNK_SIZE
    threads = _resolve_export_threads(threads)
    os.makedirs(output_dir, exist_ok=True)
    n_bins = len(bins_data)
    sequence_paths = []
    _note_export_progress(
        f"Export started: {n_bins} bin(s) -> {output_dir} "
        f"({threads} reader thread(s), {chunk_size} reads per chunk)",
        stage="start",
        bin_total=n_bins,
    )

    started = time.perf_counter()
    total_reads = 0
    with _session_timer("bin_export", output_dir, db_path,
                        input_args=f"bins={n_bins} threads={threads} chunk_size={chunk_size}") as total_timer:
        for bin_index, bin_entry in enumerate(bins_data, start=1):
            with _session_timer("bin_export_bin", output_dir, db_path,
                                input_args=f"bin={bin_entry.get('bin_name')} threads={threads}") as bin_timer:
                out_path, n_records = _export_bin(
                    bin_entry, bin_index, n_bins, db_path, output_dir, chunk_size, threads
                )
                bin_timer.record_input_shape(n_records, None)
            total_reads += n_records
            if out_path is not None:
                sequence_paths.append(out_path)
        total_timer.record_input_shape(total_reads, None)

    message = _export_finished_message(output_dir, sequence_paths)
    _note_export_progress(
        f"Export complete: {message} "
        f"{total_reads:,} reads in {format_duration(time.perf_counter() - started)}.",
        stage="complete",
    )
    return message


def _export_worker(bins_data, db_path, output_dir, chunk_size):
    try:
        message = run_bin_export(
            bins_data, db_path, output_dir, chunk_size=chunk_size
        )
        _finish_export(message)
    except Exception as exc:
        details = traceback.format_exc()
        warn(f"Export failed: {exc}")
        info(details)
        _finish_export(f"Export failed: {exc}", error=details)


def start_bin_export(bins_data, db_path, output_dir, chunk_size=None) -> str:
    """Start one export thread. A second call while it runs does not start another.

    The click handler returns immediately. Dash cannot change the status strip
    until that handler returns, and a single-thread server would not serve the
    progress interval until the POST finished.
    """
    global _export_thread
    payload = copy.deepcopy(list(bins_data))
    with _export_lock:
        if _export_state["running"]:
            already_running = True
        else:
            already_running = False
            _export_state["running"] = True
            _export_state["message"] = EXPORT_STARTED
            _export_state["stage"] = "start"
            _export_state["bin_index"] = None
            _export_state["bin_total"] = len(payload)
            _export_state["error"] = None
            _export_state["history"] = [EXPORT_STARTED]
            _export_thread = None
    if already_running:
        warn(EXPORT_ALREADY_RUNNING)
        return EXPORT_ALREADY_RUNNING

    # Log before start() so this line cannot land after the worker's first stage.
    info(EXPORT_STARTED)
    thread = threading.Thread(
        target=_export_worker,
        args=(payload, db_path, output_dir, chunk_size),
        daemon=True,
        name="bin-export",
    )
    with _export_lock:
        _export_thread = thread
    thread.start()
    return EXPORT_STARTED


##############################
# BINS + INSPECT + EXPORT (FASTQ OR FASTA, CHUNKED, FULL HEADER)
##############################
@app.callback(
    [
        Output('bins-store','data'),
        Output('error-message','children'),
        Output('bin-table-container','children'),
        Output('bin-list-container','children'),
        Output('export-progress-interval', 'disabled'),
        Output('bin-name-input', 'value'),
    ],
    [
        Input('create-bin-button','n_clicks'),
        Input('inspect-bin-button','n_clicks'),
        Input('export-bins-button','n_clicks'),
    ],
    [
        State({'type':'scatter-plot','index':ALL,'coordinate_system':ALL}, 'selectedData'),  # match the full graph id shape
        State({'type':'scatter-plot','index':ALL,'coordinate_system':ALL}, 'id'),
        State('bin-name-input','value'),
        State('bins-store','data'),
        State({'type':'continuous-filter-min','column_name':ALL}, 'value'),
        State({'type':'continuous-filter-min','column_name':ALL}, 'id'),
        State({'type':'continuous-filter-max','column_name':ALL}, 'value'),
        State({'type':'continuous-filter-max','column_name':ALL}, 'id'),
        State({'type':'cat-checklist','column_name':ALL}, 'value'),
        State({'type':'cat-checklist','column_name':ALL}, 'id'),
        State('color-feature-dropdown','value'),
        State('coordinate-systems-checklist','value'),
    ],
    prevent_initial_call=True
)
@_logged_action("bin_operation", "Bin operation")
def handle_bin_operations(
    create_clicks, inspect_clicks, export_clicks,
    all_sel, all_plot_ids, bin_name, bins_data,   
    all_min_vals, all_min_ids,
    all_max_vals, all_max_ids,
    all_cat_vals, all_cat_ids,
    color_feature, selected_coords
):
    ctx_trig = ctx.triggered_id
    error_message = ""
    table_content = None
    interval_disabled = dash.no_update
    bin_name_value = dash.no_update
    if not bins_data:
        bins_data = []

    fv = {}
    for v, i in zip(all_min_vals, all_min_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["min"] = v
    for v, i in zip(all_max_vals, all_max_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["max"] = v
    for vals, i in zip(all_cat_vals, all_cat_ids):
        fv.setdefault(i["column_name"], {"min": None, "max": None, "cat": []})["cat"] = vals

    if isinstance(selected_coords, str):  
        selected_coords = [selected_coords]

    if ctx_trig == 'create-bin-button':
        # active_lassos = [
        #     (cs, sel)
        #     for sel, cs in zip(all_sel, selected_coords)
        #     if sel and 'lassoPoints' in sel
        # ]
        active_lassos = [   #  derive cs from plot ids
            (graph_id["coordinate_system"], sel)
            for sel, graph_id in zip(all_sel, all_plot_ids)
            if sel and 'lassoPoints' in sel
        ]

        name_error = _bin_name_error(bin_name, [b["bin_name"] for b in bins_data])
        if name_error:
            error_message = name_error
        elif len(active_lassos) == 0:
            error_message = "Please create a lasso selection before creating a bin."
        elif len(active_lassos) > 1:
            error_message = "Only one lasso may be active. Clear the old lasso before creating a new bin."
        else:
            active_cs, active_sel = active_lassos[0]
            polygon = list(zip(
                active_sel['lassoPoints']['x'],
                active_sel['lassoPoints']['y']
            ))

            bin_name = bin_name.strip()
            bins_data.append({
                "bin_name": bin_name,
                "filters": fv,
                "coordinate_system": active_cs,
                "polygon": polygon
            })
            error_message = f"Bin '{bin_name}' created successfully."
            bin_name_value = ""
            _note_action(
                label="bin_create", title="Bin created", name=bin_name,
                embedding=coordinate_system_label(active_cs), polygon_points=len(polygon),
                filters=_format_bin_filters(fv) or "none",
            )

    elif ctx_trig == 'inspect-bin-button':
        active_lassos = [
            (graph_id["coordinate_system"], sel)
            for sel, graph_id in zip(all_sel, all_plot_ids)
            if sel and 'lassoPoints' in sel
        ]

        if len(active_lassos) == 0:
            error_message = "No lasso selection to inspect."
        elif len(active_lassos) > 1:
            error_message = "Only one lasso may be active for inspection."
        else:
            active_cs, active_sel = active_lassos[0]

            df_master = load_coordinates_from_db(
                db_path=GLOBAL_DB_PATH,
                coordinate_systems=[active_cs],
                feature_cols=[color_feature] if color_feature else None,  
                filter_values=fv
            )

            xcol, ycol = f"x_{active_cs}", f"y_{active_cs}"
            pts = list(zip(
                active_sel['lassoPoints']['x'],
                active_sel['lassoPoints']['y']
            ))
            path = Path(pts)
            mask = path.contains_points(df_master[[xcol, ycol]].values)

            _note_action(
                label="bin_inspect", title="Bin inspected", embedding=coordinate_system_label(active_cs),
                polygon_points=len(pts), rows=int(mask.sum()),
            )
            if mask.any():
                sub_df = df_master.loc[mask].copy()
                table_content = dash_table.DataTable(
                    columns=[{"name": c, "id": c} for c in sub_df.columns],
                    data=sub_df.to_dict("records"),
                    page_size=10,
                    style_table={"overflowX": "auto"},
                    style_as_list_view=True,
                )
                error_message = f"Inspect Bin: {len(sub_df)} points found."
            else:
                error_message = "Inspect Bin: 0 points found."

    elif ctx_trig == 'export-bins-button':
        # Return as soon as the thread is running. The interval callback below
        # is what moves the status strip; this POST cannot do that itself.
        if not bins_data:
            error_message = "No bins to export."
        else:
            error_message = start_bin_export(
                bins_data, GLOBAL_DB_PATH, output_dir_default
            )
            _note_action(
                label="bin_export_request", title="Export requested",
                bins=len(bins_data), result=error_message,
            )
            if error_message == EXPORT_STARTED:
                interval_disabled = False

    return (
        bins_data,
        _status_bar(error_message),
        table_content,
        _build_bin_list(bins_data),
        interval_disabled,
        bin_name_value,
    )


@app.callback(
    Output('error-message', 'children', allow_duplicate=True),
    Output('export-progress-interval', 'disabled', allow_duplicate=True),
    Input('export-progress-interval', 'n_intervals'),
    prevent_initial_call=True,
)
def poll_export_progress(_n_intervals):
    """Push the latest export line, then stop polling once the thread finishes."""
    snapshot = export_progress_snapshot()
    if snapshot["running"]:
        return _status_bar(snapshot["message"]), False
    return _status_bar(snapshot["message"]), True


@app.callback(
    Output('bins-store', 'data', allow_duplicate=True),
    Output('bin-list-container', 'children', allow_duplicate=True),
    Input({'type': 'remove-bin-btn', 'index': ALL}, 'n_clicks'),
    State('bins-store', 'data'),
    prevent_initial_call=True,
)
def remove_bin(n_clicks_list, bins_data):
    if not any(n_clicks_list):
        from dash.exceptions import PreventUpdate
        raise PreventUpdate
    bins_data = bins_data or []
    triggered = ctx.triggered_id
    if triggered is None:
        from dash.exceptions import PreventUpdate
        raise PreventUpdate
    idx = triggered["index"]
    if 0 <= idx < len(bins_data):
        info(f"Bin removed: name={bins_data[idx].get('bin_name')}")
        bins_data = [b for i, b in enumerate(bins_data) if i != idx]
    return bins_data, _build_bin_list(bins_data)


@app.callback(
    Output('bins-store', 'data', allow_duplicate=True),
    Output('bin-list-container', 'children', allow_duplicate=True),
    Output('error-message', 'children', allow_duplicate=True),
    Input({'type': 'bin-name-edit', 'index': ALL}, 'value'),
    State('bins-store', 'data'),
    prevent_initial_call=True,
)
def rename_bin_from_list(_values, bins_data):
    """Rename a bin when its name box in the bin list is edited."""
    from dash.exceptions import PreventUpdate
    triggered = ctx.triggered_id
    if not triggered or not ctx.triggered:
        raise PreventUpdate
    new_name = ctx.triggered[0]["value"]
    bins_data, message, renamed = rename_bin(bins_data, triggered["index"], new_name)
    if not message:
        # Same name as stored: the list was just redrawn, nothing was edited.
        raise PreventUpdate
    if renamed:
        info(f"Bin renamed: {message}")
    # Redraw the list either way, so a rejected name goes back to the old one.
    return bins_data, _build_bin_list(bins_data), _status_bar(message)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="INTERACTIVE KMER-BASED READ ORDINATION INTERFACE - BIN2WIN"
    )
    parser.add_argument("-d", "--database", required=True)
    parser.add_argument("-o", "--output_dir", default="bins")

    args = parser.parse_args()

    run_dash_app(
        db_path=args.database,
        output_dir=args.output_dir
    )