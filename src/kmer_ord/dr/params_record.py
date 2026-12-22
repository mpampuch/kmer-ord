"""A written record of the hyperparameters behind each embedding.

Every embedding TSV gets a JSON file beside it, named like the TSV with
``.params.json`` in place of ``.tsv``. It holds what kmer-ord asked the
library for and what the fitted model reports, so the values behind a
"default" embedding or a screened one can always be looked up.
"""
from __future__ import annotations

import inspect
import json
import numbers
from datetime import datetime
from pathlib import Path

from kmer_ord.dr.screen_grid import SCREEN_AXES

RECORD_SUFFIX = ".params.json"
RECORD_VERSION = 1

# Constructor arguments that say nothing about the embedding itself.
_NOT_HYPERPARAMETERS = {"verbose", "n_jobs", "save_tree", "intermediate",
                        "intermediate_snapshots", "return_seq", "knn_tuple",
                        "pair_neighbors", "pair_MN", "pair_FP", "triplets", "weights"}
_MISSING = object()


def record_path_for(tsv_path) -> Path:
    """``x_pacmap_2D.tsv`` -> ``x_pacmap_2D.params.json``."""
    tsv_path = Path(tsv_path)
    if tsv_path.suffix == ".tsv":
        return tsv_path.with_name(tsv_path.name[:-len(".tsv")] + RECORD_SUFFIX)
    return tsv_path.with_name(tsv_path.name + RECORD_SUFFIX)


def _jsonable(value):
    """A value JSON can hold, or None when it is not a plain setting."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        value = float(value)
        return int(value) if value.is_integer() and abs(value) < 1e15 else value
    if isinstance(value, (list, tuple)):
        items = [_jsonable(item) for item in value]
        plain = all(item is not None or original is None for item, original in zip(items, value))
        return items if plain else None
    return None


def effective_params(model) -> dict:
    """The settings a fitted model reports for itself.

    scikit-learn and UMAP models answer through ``get_params()``. PaCMAP,
    LocalMAP and TriMAP do not, so their constructor arguments are read back
    from the attributes of the same name. PaCMAP fills ``n_neighbors`` during
    the fit when it was left unset, so reading after the fit gives the value
    that was really used.
    """
    if model is None:
        return {}
    raw = {}
    getter = getattr(model, "get_params", None)
    if callable(getter):
        try:
            raw = dict(getter(deep=False))
        except Exception:
            raw = {}
    if not raw:
        try:
            names = [name for name in inspect.signature(type(model).__init__).parameters
                     if name != "self"]
        except (TypeError, ValueError):
            names = []
        for name in names:
            value = getattr(model, name, _MISSING)
            if value is not _MISSING:
                raw[name] = value
    params = {}
    for name, value in raw.items():
        if name in _NOT_HYPERPARAMETERS:
            continue
        clean = _jsonable(value)
        if clean is not None or value is None:
            params[name] = clean
    return params


def library_of(model) -> dict:
    """Name and version of the package a model class comes from."""
    if model is None:
        return {}
    package = type(model).__module__.split(".")[0]
    version = None
    try:
        from importlib.metadata import version as package_version
        version = package_version("scikit-learn" if package == "sklearn" else
                                  "umap-learn" if package == "umap" else package)
    except Exception:
        version = None
    return {"name": package, "class": type(model).__name__, "version": version}


def _kmerord_commit() -> str | None:
    try:
        from kmer_ord.utils.benchmark import _get_git_commit
        commit = _get_git_commit()
    except Exception:
        return None
    return None if commit in (None, "", "N/A") else commit


def write_params_record(
    tsv_path,
    *,
    method: str,
    normalisation: str,
    dims: int,
    kind: str,
    set_params: dict,
    effective: dict | None = None,
    library: dict | None = None,
    requested_scale: str | None = None,
    resolved_scale: str | None = None,
    n_sequences: int | None = None,
    n_features: int | None = None,
    seed: int | None = None,
    screened: dict | None = None,
) -> Path:
    """Write the record beside ``tsv_path`` and return its path.

    ``set_params`` is what kmer-ord passed to the library. ``effective`` is
    what the fitted model reports, which also covers the library's own
    defaults. ``kind`` is ``default`` or ``screen``; a screened embedding
    names its two screened values in ``screened``.
    """
    tsv_path = Path(tsv_path)
    record = {
        "record_version": RECORD_VERSION,
        "embedding_file": tsv_path.name,
        "kind": kind,
        "method": method,
        "normalisation": normalisation,
        "dims": int(dims),
        "scale_requested": requested_scale,
        "scale_used": resolved_scale,
        "n_sequences": None if n_sequences is None else int(n_sequences),
        "n_features": None if n_features is None else int(n_features),
        "seed_requested": seed,
        "set_by_kmer_ord": {name: _jsonable(value) for name, value in (set_params or {}).items()
                            if name not in _NOT_HYPERPARAMETERS},
        "effective": dict(effective or {}),
        "screened": screened,
        "library": library or {},
        "kmer_ord_commit": _kmerord_commit(),
        "written_at": datetime.now().isoformat(timespec="seconds"),
    }
    out = record_path_for(tsv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    partial.write_text(json.dumps(record, indent=2) + "\n")
    partial.replace(out)
    return out


def read_params_record(path) -> dict | None:
    """The record at ``path``, or None when it is missing or unreadable."""
    try:
        record = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("method") else None


def record_for_embedding(tsv_path) -> dict | None:
    return read_params_record(record_path_for(tsv_path))


def all_params(record: dict | None) -> dict:
    """Every known setting: the model's own report, else what kmer-ord set."""
    if not record:
        return {}
    merged = dict(record.get("set_by_kmer_ord") or {})
    merged.update(record.get("effective") or {})
    return merged


def _show(value) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def screened_axes_label(method: str, params: dict | None) -> str:
    """The method's two screened parameters, e.g. ``n_neighbors=200 · FP_ratio=5``.

    Empty for a method that has no parameter screen or when neither value is
    known. A value the record does not hold is left out rather than guessed.
    """
    axes = SCREEN_AXES.get(str(method).lower())
    if not axes or not params:
        return ""
    parts = [f"{name}={_show(params[name])}" for name in axes
             if name in params and params[name] is not None]
    return " · ".join(parts)


def full_params_text(record: dict | None, separator: str = ", ") -> str:
    """All settings of a record on one line, screened parameters first."""
    params = all_params(record)
    if not params:
        return ""
    method = str((record or {}).get("method", "")).lower()
    first = [name for name in SCREEN_AXES.get(method, ()) if name in params]
    rest = sorted(name for name in params if name not in first)
    text = separator.join(f"{name}={_show(params[name])}" for name in first + rest)
    scale = (record or {}).get("scale_used")
    if scale and (record or {}).get("kind") == "default":
        asked = record.get("scale_requested")
        preset = f"preset {scale}" + (f" (scale {asked})" if asked and asked != scale else "")
        text = f"{preset}{separator}{text}"
    return text


def discover_params_records(dr_root) -> list[dict]:
    """Records under a project's ``dr`` folder.

    Looks at ``dr/<normalisation>/<method>/*.params.json`` (default
    embeddings) and ``.../parameter_screen/*.params.json`` (screened ones).
    Each record gains ``record_file``, its path.
    """
    dr_root = Path(dr_root)
    if not dr_root.is_dir():
        return []
    found = []
    paths = sorted(dr_root.glob(f"*/*/*{RECORD_SUFFIX}")) + sorted(
        dr_root.glob(f"*/*/parameter_screen/*{RECORD_SUFFIX}"))
    for path in paths:
        record = read_params_record(path)
        if record is not None:
            record["record_file"] = str(path)
            found.append(record)
    return found
