"""Every embedding gets a written record of its hyperparameters.

The record is written beside the embedding TSV when the embedding is made,
copied into the database, and shown by the binner, so the values behind a
"default" embedding are never left to guesswork.
"""
import json
import sqlite3

import numpy as np
import pytest

import kmer_ord.vis.embedding_plots as embedding_plots
from kmer_ord.dr.methods import (
    DR_HYPERPARAMS,
    _run_one_method_and_save,
    _run_parameter_screen,
    default_set_params,
)
from kmer_ord.dr.params_record import (
    all_params,
    effective_params,
    full_params_text,
    read_params_record,
    record_for_embedding,
    record_path_for,
    screened_axes_label,
    write_params_record,
)
from kmer_ord.io.embedding_params import (
    params_in_db,
    resolve_embedding_params,
    store_default_records,
    write_params_table,
)


def _matrix(n=60, features=8, seed=5):
    return np.random.default_rng(seed).normal(size=(n, features)).astype(np.float32)


def _ids(n=60):
    return np.array([f"read_{i:03d}" for i in range(n)])


def _run_default(tmp_path, method="tsne", scale="small", requested="auto", n=60):
    return _run_one_method_and_save(
        X=_matrix(n),
        sequence_ids=_ids(n),
        method=method,
        dims=2,
        seed=42,
        resolved_scale=scale,
        n_jobs=1,
        output_dir=tmp_path / "dr",
        normalisation="clr",
        input_name="sample_6mer_matrix",
        screen_params=False,
        screen_values1=None,
        screen_values2=None,
        screen_range1=None,
        screen_range2=None,
        screen_grid=None,
        log_dir=str(tmp_path / "benchmarking"),
        script_name="dr",
        requested_scale=requested,
    )


# --- the record itself -------------------------------------------------------

def test_record_path_sits_beside_the_embedding(tmp_path):
    tsv = tmp_path / "s_clr_pacmap_n10_FPratio0.1_2D.tsv"
    assert record_path_for(tsv) == tmp_path / "s_clr_pacmap_n10_FPratio0.1_2D.params.json"


def test_effective_params_reads_get_params_models():
    from sklearn.manifold import TSNE
    params = effective_params(TSNE(n_components=2, perplexity=7, random_state=3))
    assert params["perplexity"] == 7
    assert params["random_state"] == 3
    assert "verbose" not in params and "n_jobs" not in params


def test_effective_params_reads_constructor_attributes():
    class Model:
        def __init__(self, n_neighbors=None, FP_ratio=2.0, verbose=False, tree=None):
            self.n_neighbors = n_neighbors
            self.FP_ratio = FP_ratio
            self.verbose = verbose
            self.tree = object()

    model = Model()
    model.n_neighbors = 17          # as PaCMAP does during the fit
    params = effective_params(model)
    assert params == {"n_neighbors": 17, "FP_ratio": 2}


def test_screened_axes_label_names_the_two_screened_parameters():
    assert screened_axes_label("pacmap", {"n_neighbors": 200, "MN_ratio": 0.5, "FP_ratio": 5.0}) \
        == "n_neighbors=200 · FP_ratio=5"
    assert screened_axes_label("trimap", {"n_inliers": 150, "weight_temp": 0.5}) \
        == "n_inliers=150 · weight_temp=0.5"
    assert screened_axes_label("pca", {"n_components": 2}) == ""
    assert screened_axes_label("pacmap", {}) == ""
    # A value the record does not hold is left out, not invented.
    assert screened_axes_label("pacmap", {"FP_ratio": 2}) == "FP_ratio=2"


# --- written when an embedding is made ---------------------------------------

def test_default_embedding_writes_its_record(tmp_path):
    tsv, _graph = _run_default(tmp_path, method="tsne", scale="small", requested="auto")
    record = record_for_embedding(tsv)

    assert record is not None
    assert record["kind"] == "default"
    assert record["method"] == "tsne"
    assert record["normalisation"] == "clr"
    assert record["embedding_file"] == tsv.name
    assert (record["n_sequences"], record["n_features"]) == (60, 8)
    assert record["scale_requested"] == "auto"
    assert record["scale_used"] == "small"
    assert record["seed_requested"] == 42
    # What kmer-ord set is the preset, unchanged.
    assert record["set_by_kmer_ord"] == DR_HYPERPARAMS["tsne"]["small"]
    # What the model reports covers the preset and the library's defaults.
    for name, value in DR_HYPERPARAMS["tsne"]["small"].items():
        assert record["effective"][name] == value
    assert record["effective"]["random_state"] == 42
    assert record["library"]["name"] == "sklearn"
    assert record["library"]["version"]


def test_default_set_params_adds_the_internal_pca_switch():
    assert default_set_params("pacmap", "large", n_feat=100) == {
        "n_neighbors": 200, "MN_ratio": 0.5, "FP_ratio": 5, "apply_pca": False}
    assert default_set_params("pacmap", "large", n_feat=4096) == DR_HYPERPARAMS["pacmap"]["large"]
    assert default_set_params("tsne", "small", n_feat=8) == DR_HYPERPARAMS["tsne"]["small"]


def test_default_embedding_logs_its_arguments_in_the_benchmark(tmp_path):
    _run_default(tmp_path, method="tsne", scale="small")
    lines = (tmp_path / "benchmarking" / "benchmark_log.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    row = dict(zip(header, lines[-1].split("\t")))
    assert row["stage_label"] == "dr_clr_tsne"
    assert "scale=small" in row["input_args"]
    assert "perplexity=30" in row["input_args"]


def test_screen_writes_one_record_per_combination(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding_plots, "render_param_screen_density_grid", lambda **kwargs: None)
    screen_dir = tmp_path / "parameter_screen"
    screen_dir.mkdir()
    paths = _run_parameter_screen(
        X=_matrix(),
        method="tsne",
        dims=2,
        seed=42,
        scale="small",
        output_dir=screen_dir,
        normalisation="clr",
        input_name="sample_6mer_matrix",
        sequence_ids=_ids(),
        n_jobs=1,
        values1=["tsne=5,7"],
        values2=["tsne=100"],
        log_dir=str(tmp_path / "benchmarking"),
        script_name="dr",
    )
    tsvs = [path for path in paths if str(path).endswith(".tsv") and "manifest" not in path.name]
    assert len(tsvs) == 2
    perplexities = set()
    for tsv in tsvs:
        record = record_for_embedding(tsv)
        assert record["kind"] == "screen"
        assert record["screened"] == {"perplexity": record["effective"]["perplexity"],
                                      "learning_rate": 100}
        assert record["effective"]["learning_rate"] == 100
        perplexities.add(record["effective"]["perplexity"])
    assert perplexities == {5, 7}

    # The manifest keeps its five columns.
    header = (screen_dir / "manifest.tsv").read_text().splitlines()[0].split("\t")
    assert header == ["filename", "axis1_name", "axis1_value", "axis2_name", "axis2_value"]

    rows = (tmp_path / "benchmarking" / "benchmark_log.tsv").read_text().splitlines()
    columns = rows[0].split("\t")
    args = [dict(zip(columns, row.split("\t")))["input_args"] for row in rows[1:]]
    assert any("perplexity=5" in value and "learning_rate=100" in value for value in args)


# --- carried into the database -----------------------------------------------

def _project_with_records(tmp_path):
    """dr/clr/<method>/ with a default record for pacmap and trimap."""
    merged = tmp_path / "dr" / "clr" / "sample_clr_2D_merged_embeddings.tsv"
    for method, preset in (("pacmap", {"n_neighbors": 200, "MN_ratio": 0.5, "FP_ratio": 5}),
                           ("trimap", {"n_inliers": 150, "weight_temp": 0.5})):
        tsv = tmp_path / "dr" / "clr" / method / f"sample_clr_{method}_2D.tsv"
        tsv.parent.mkdir(parents=True, exist_ok=True)
        tsv.write_text("sequence_id\tx\ty\n")
        write_params_record(
            tsv, method=method, normalisation="clr", dims=2, kind="default",
            set_params=preset, effective=dict(preset, lr=1.0),
            requested_scale="auto", resolved_scale="large", n_sequences=10, n_features=100, seed=42,
        )
    merged.write_text("sequence_id\n")
    return merged


def test_records_round_trip_through_the_database(tmp_path):
    merged = _project_with_records(tmp_path)
    db = tmp_path / "kmerord.sqlite"
    conn = sqlite3.connect(db)
    stored = store_default_records(conn, [merged], ["pacmap", "trimap", "localmap"])
    assert stored == 2
    records = params_in_db(conn)
    conn.close()

    assert set(records) == {"pacmap", "trimap"}
    assert records["pacmap"]["effective"]["FP_ratio"] == 5
    assert records["pacmap"]["scale_used"] == "large"


def test_database_without_records_gives_nothing(tmp_path):
    db = tmp_path / "kmerord.sqlite"
    sqlite3.connect(db).close()
    conn = sqlite3.connect(db)
    assert params_in_db(conn) == {}
    assert store_default_records(conn, [tmp_path / "dr" / "clr" / "missing.tsv"], ["pacmap"]) == 0
    conn.close()
    assert resolve_embedding_params(db) == {}


def test_resolve_prefers_the_database_then_the_record_files(tmp_path):
    merged = _project_with_records(tmp_path)
    db = tmp_path / "kmerord.sqlite"
    conn = sqlite3.connect(db)
    store_default_records(conn, [merged], ["pacmap"])       # trimap only on disk
    conn.execute("UPDATE embedding_params SET params_json = ? WHERE column_name = 'pacmap'",
                 (json.dumps({"method": "pacmap", "kind": "default",
                              "effective": {"n_neighbors": 11, "FP_ratio": 3}}),))
    conn.commit()
    conn.close()

    records = resolve_embedding_params(db)
    assert records["pacmap"]["effective"]["n_neighbors"] == 11     # from the database
    assert records["trimap"]["effective"]["n_inliers"] == 150      # from the record file


def test_params_table_lists_every_embedding(tmp_path):
    merged = _project_with_records(tmp_path)
    db = tmp_path / "kmerord.sqlite"
    sqlite3.connect(db).close()
    records = resolve_embedding_params(db)
    out = write_params_table(records, ["pacmap", "trimap", "localmap"], tmp_path / "plots" / "p.tsv")
    rows = [line.split("\t") for line in out.read_text().splitlines()]
    by_name = {row[0]: dict(zip(rows[0], row)) for row in rows[1:]}
    assert by_name["pacmap"]["screened_parameters"] == "n_neighbors=200, FP_ratio=5"
    assert "MN_ratio=0.5" in by_name["pacmap"]["all_settings"]
    assert by_name["pacmap"]["scale_used"] == "large"
    assert by_name["localmap"]["all_settings"] == "not recorded"


# --- shown by the binner -----------------------------------------------------

@pytest.fixture
def b2w():
    from kmer_ord.dash import b2w as module
    saved = (dict(module.EMBEDDING_PARAMS), dict(module.SCREEN_VERSIONS))
    yield module
    module.set_embedding_params(saved[0])
    module.set_screen_versions(saved[1])


def test_binner_default_label_names_the_screened_parameters(b2w, tmp_path):
    _project_with_records(tmp_path)
    db = tmp_path / "kmerord.sqlite"
    sqlite3.connect(db).close()
    b2w.set_screen_versions({})
    b2w.set_embedding_params(resolve_embedding_params(db))

    assert b2w.default_option_label("pacmap") == "default (n_neighbors=200 · FP_ratio=5)"
    assert b2w.coordinate_system_label("pacmap") == "pacmap · default (n_neighbors=200 · FP_ratio=5)"
    text = b2w.embedding_params_text("pacmap")
    assert text.startswith("preset large (scale auto)")
    assert "MN_ratio=0.5" in text and "n_neighbors=200" in text


def test_binner_says_when_parameters_were_not_recorded(b2w):
    b2w.set_screen_versions({})
    b2w.set_embedding_params({})
    assert b2w.default_option_label("pacmap") == "default (not recorded)"
    assert b2w.coordinate_system_label("pacmap") == "pacmap"
    assert b2w.embedding_params_text("pacmap") == "hyperparameters not recorded"


def test_binner_default_label_for_a_method_without_screened_parameters(b2w):
    b2w.set_screen_versions({})
    b2w.set_embedding_params({"pca": {"method": "pca", "kind": "default",
                                      "effective": {"n_components": 2}}})
    assert b2w.default_option_label("pca") == "default"


def test_full_params_text_puts_screened_parameters_first():
    record = {"method": "pacmap", "kind": "screen",
              "effective": {"MN_ratio": 0.5, "FP_ratio": 0.1, "n_neighbors": 10, "apply_pca": True}}
    assert full_params_text(record) == "n_neighbors=10, FP_ratio=0.1, MN_ratio=0.5, apply_pca=True"
    assert all_params(None) == {}
    assert read_params_record("/nonexistent/x.params.json") is None


def test_isolated_default_embedding_also_logs_its_arguments(tmp_path):
    """The subprocess path times the method in the parent; that row needs the arguments too.

    PCA keeps the forked worker free of the thread pools t-SNE would inherit.
    """
    from kmer_ord.dr.methods import run_dr_methods

    matrix_path = tmp_path / "m_clr.npy"
    seqid_path = tmp_path / "m_clr_sequence_ids.npy"
    np.save(matrix_path, _matrix())
    np.save(seqid_path, _ids())
    run_dr_methods(
        X=None, methods=["pca"], dims=2, seed=42, scale="auto", screen_params=False,
        output_dir=tmp_path / "dr", normalisation="clr", input_name="m",
        log_dir=str(tmp_path / "benchmarking"), script_name="dr",
        matrix_path=matrix_path, seqid_path=seqid_path, isolate=True,
    )
    lines = (tmp_path / "benchmarking" / "benchmark_log.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"))) for line in lines[1:]]
    row = next(row for row in rows if row["stage_label"] == "dr_clr_pca")
    assert row["input_args"] == "scale=small"
    record = record_for_embedding(tmp_path / "dr" / "clr" / "pca" / "m_clr_pca_2D.tsv")
    assert (record["scale_requested"], record["scale_used"]) == ("auto", "small")
    assert record["effective"]["n_components"] == 2
