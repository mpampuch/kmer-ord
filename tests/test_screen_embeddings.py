"""Screened embedding versions: discovery, TSV reading, binning and database import.

The binner can use a parameter-screen embedding from its TSV or from the
database. Both must select the same reads for the same bin.
"""
import numpy as np
import pandas as pd
import pytest

from kmer_ord.dash import b2w
from kmer_ord.io.database import (
    create_coordinates_table,
    create_features_table,
    initialize_spatialite_db,
    populate_coordinates_table,
    populate_features_table,
)
from kmer_ord.io.screen_embeddings import (
    align_screen_coordinates,
    discover_screen_versions,
    import_screen_versions,
    read_screen_tsv,
    resolve_screen_versions,
    screen_version_key,
)
from kmer_ord.vis.embedding_plots import write_screen_manifest

N_READS = 300
GRID = [(10, 0.1), (10, 2), (25, 0.1), (25, 2)]
POLYGON = [(-0.5, -0.5), (0.6, -0.4), (0.7, 0.7), (-0.4, 0.5)]


def _coordinates(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, size=(N_READS, 2)).astype("float32")


def _key(n, ratio):
    return screen_version_key("pacmap", "clr", "n_neighbors", n, "FP_ratio", ratio)


@pytest.fixture()
def project(tmp_path):
    """A small database with a default pacmap embedding and a 2x2 screen beside it."""
    ids = [f"read{i:04d}/ccs" for i in range(N_READS)]
    features = pd.DataFrame({
        "sequence_id": ids,
        "GC_Content": np.linspace(20, 80, N_READS),
        "class_combined": ["bacteria" if i % 3 else "eukarya" for i in range(N_READS)],
    })
    default = _coordinates(0)
    conn = initialize_spatialite_db(tmp_path / "kmerord.sqlite")
    create_features_table(conn, features)
    populate_features_table(conn, features)
    coords = pd.DataFrame({"sequence_id": ids, "pacmap_1": default[:, 0], "pacmap_2": default[:, 1]})
    populate_coordinates_table(conn, coords, create_coordinates_table(conn, coords))
    conn.close()

    screen_dir = tmp_path / "dr" / "clr" / "pacmap" / "parameter_screen"
    screen_dir.mkdir(parents=True)
    rows = []
    for index, (n, ratio) in enumerate(GRID):
        xy = _coordinates(index + 1)
        frame = pd.DataFrame({"sequence_id": ids, "pacmap_1": xy[:, 0], "pacmap_2": xy[:, 1]})
        if index == 1:
            frame = frame.sample(frac=1, random_state=3)  # file order differs from the database
        name = f"s_6mer_matrix_clr_pacmap_n{n}_FPratio{ratio}_2D.tsv"
        frame.to_csv(screen_dir / name, sep="\t", index=False)
        rows.append({"filename": name, "axis1_name": "n_neighbors", "axis1_value": n,
                     "axis2_name": "FP_ratio", "axis2_value": ratio})
    write_screen_manifest(screen_dir, rows)

    db_path = str(tmp_path / "kmerord.sqlite")
    b2w._coordinate_cache.clear()
    b2w.set_screen_versions(resolve_screen_versions(db_path))
    yield {"db": db_path, "root": tmp_path, "ids": ids}
    b2w.set_screen_versions({})
    b2w._coordinate_cache.clear()


def test_discovery_reads_the_manifest_and_labels_each_version(project):
    versions = discover_screen_versions(project["root"])

    assert [version.key for version in versions] == [_key(n, ratio) for n, ratio in GRID]
    assert versions[1].label == "n_neighbors=10 · FP_ratio=2"
    assert versions[0].key == "pacmap__clr__n_neighbors_10__FP_ratio_0p1"
    assert {version.method for version in versions} == {"pacmap"}
    assert not any(version.in_db for version in versions)


def test_no_screen_folder_means_no_versions(tmp_path):
    assert discover_screen_versions(tmp_path) == []


def test_tsv_rows_are_matched_to_database_reads_by_id(project):
    version = b2w.SCREEN_VERSIONS[_key(10, 2)]   # written in shuffled order
    x, y = align_screen_coordinates(read_screen_tsv(version.path), project["ids"])

    expected = _coordinates(2)
    assert np.allclose(x, expected[:, 0]) and np.allclose(y, expected[:, 1])


def test_reads_missing_from_a_tsv_are_nan_or_refused(project):
    frame = read_screen_tsv(b2w.SCREEN_VERSIONS[_key(10, 0.1)].path).iloc[10:]

    x, _y = align_screen_coordinates(frame, project["ids"])
    assert np.isnan(x[:10]).all() and not np.isnan(x[10:]).any()
    with pytest.raises(ValueError, match="missing 10"):
        align_screen_coordinates(frame, project["ids"], require_all=True)
    with pytest.raises(ValueError, match="shares no sequence ids"):
        align_screen_coordinates(frame, ["other1", "other2"])


def test_picker_values_become_the_embeddings_to_draw(project):
    ids = [{"type": "screen-version", "method": "pacmap"}]

    assert b2w.effective_coordinate_systems(["pacmap"], [["pacmap", _key(25, 2)]], ids) == [
        "pacmap", _key(25, 2)]
    # Nothing chosen, an unknown key, or a method without a screen: the default.
    assert b2w.effective_coordinate_systems(["pacmap"], [[]], ids) == ["pacmap"]
    assert b2w.effective_coordinate_systems(["pacmap"], [["nonsense"]], ids) == ["pacmap"]
    assert b2w.effective_coordinate_systems(["umap", "pacmap"], [[_key(10, 2)]], ids) == [
        "umap", _key(10, 2)]
    assert b2w.effective_coordinate_systems("pacmap") == ["pacmap"]
    assert b2w.coordinate_system_label(_key(10, 2)) == "pacmap · n_neighbors=10 · FP_ratio=2"
    assert b2w.coordinate_system_label("pacmap") == "pacmap"


@pytest.mark.parametrize("cache", [True, False])
def test_tsv_version_loads_beside_the_default_embedding(project, monkeypatch, cache):
    monkeypatch.setattr(b2w, "COORDINATE_CACHE_ENABLED", cache)
    key = _key(25, 0.1)

    df = b2w.load_coordinates_from_db(project["db"], ["pacmap", key], feature_cols=["GC_Content"])

    df = df.set_index("header").loc[project["ids"]]
    assert np.allclose(df[f"x_{key}"], _coordinates(3)[:, 0])
    assert np.allclose(df["y_pacmap"], _coordinates(0)[:, 1], atol=1e-6)


def _filters():
    return {
        "GC_Content": {"min": 30, "max": None, "cat": []},
        "class_combined": {"min": None, "max": None, "cat": ["bacteria"]},
    }


def test_bin_on_a_tsv_version_selects_the_reads_inside_the_polygon(project):
    key = _key(10, 2)
    rows = b2w.bin_rows(project["db"], key, POLYGON, _filters())

    xy = pd.DataFrame(_coordinates(2), index=project["ids"])
    from matplotlib.path import Path as Polygon
    inside = Polygon(POLYGON + [POLYGON[0]]).contains_points(xy.to_numpy(dtype="float64"))
    gc = np.linspace(20, 80, N_READS)
    keep = inside & (gc >= 30) & np.array([i % 3 != 0 for i in range(N_READS)])
    assert sorted(rows["header"]) == sorted(np.array(project["ids"])[keep])
    assert 0 < len(rows) < N_READS
    assert list(rows.columns) == ["header", "GC_Content", "class_combined"]


def test_import_writes_indexed_columns_and_is_repeatable(project):
    before = {key: b2w.bin_rows(project["db"], key, POLYGON, _filters()) for key in b2w.SCREEN_VERSIONS}

    first = import_screen_versions(project["db"])
    second = import_screen_versions(project["db"])

    assert (first["found"], first["imported"], first["failed"]) == (4, 4, 0)
    assert (second["imported"], second["already_in_db"]) == (0, 4)
    resolved = resolve_screen_versions(project["db"])
    assert len(resolved) == 4 and all(version.in_db for version in resolved.values())
    # Screened versions are not offered as extra methods.
    assert b2w.get_available_coordinate_systems(project["db"]) == ["pacmap"]

    # The same bins, now answered by the database's spatial query.
    b2w._coordinate_cache.clear()
    b2w.set_screen_versions(resolved)
    for key, rows in before.items():
        from_db = b2w.bin_rows(project["db"], key, POLYGON, _filters())
        assert not b2w._is_tsv_version(key)
        assert sorted(from_db["header"]) == sorted(rows["header"])
        assert list(from_db.columns) == list(rows.columns)

    conn = b2w.get_connection(project["db"])
    try:
        indexed = conn.execute(
            "SELECT count(*) FROM geometry_columns WHERE f_table_name='coordinates' "
            "AND spatial_index_enabled=1"
        ).fetchone()[0]
    finally:
        conn.close()
    assert indexed == 5   # the default embedding plus four versions


def test_import_refuses_a_tsv_that_does_not_cover_the_database(project):
    version = b2w.SCREEN_VERSIONS[_key(25, 2)]
    read_screen_tsv(version.path).iloc[5:].rename(
        columns={"x": "pacmap_1", "y": "pacmap_2"}
    ).to_csv(version.path, sep="\t", index=False)

    summary = import_screen_versions(project["db"])

    # One pass is one transaction: nothing from the failed pass is left behind.
    assert summary["imported"] == 0 and summary["failed"] == 4
    assert b2w.get_available_coordinate_systems(project["db"]) == ["pacmap"]
    assert not any(version.in_db for version in resolve_screen_versions(project["db"]).values())


def test_imported_version_is_still_usable_after_its_tsv_is_removed(project):
    import_screen_versions(project["db"])
    for path in (project["root"] / "dr").rglob("*_2D.tsv"):
        path.unlink()

    resolved = resolve_screen_versions(project["db"])

    assert len(resolved) == 4 and all(version.in_db for version in resolved.values())
    b2w._coordinate_cache.clear()
    b2w.set_screen_versions(resolved)
    assert len(b2w.bin_rows(project["db"], _key(10, 0.1), POLYGON, {})) > 0


def test_database_step_imports_the_screen_only_when_asked(project):
    import contextlib
    from kmer_ord.workflow.operations import SpatialiteDatabase

    class _Context:
        def benchmark_timer(self, label, **kwargs):
            return contextlib.nullcontext()

    SpatialiteDatabase()._import_screen(_Context(), project["db"])
    assert not any(v.in_db for v in resolve_screen_versions(project["db"]).values())

    SpatialiteDatabase(screen_to_db=True)._import_screen(_Context(), project["db"])
    assert all(v.in_db for v in resolve_screen_versions(project["db"]).values())
