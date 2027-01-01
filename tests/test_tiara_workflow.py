"""visualise writes the Tiara views when the database has class_combined."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

import kmer_ord.vis.embedding_plots as embedding_plots
from kmer_ord.vis.embedding_plots import (
    plot_embeddings_from_db,
    plot_param_screen_features,
    write_screen_manifest,
)
from kmer_ord.vis.highlight_plots import (
    group_markers,
    highlight_groups,
    render_highlight_panel,
)
from kmer_ord.vis.tiara_plots import plot_tiara_summary, with_class

CLASSES = ["eukarya", "bacteria", "unknown", "prokarya", "archaea",
           "mitochondrion", "plastid", None]
N = 320


def _features(**drop):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "sequence_id": [f"r{i}" for i in range(N)],
        "class_combined": [CLASSES[i % 8] for i in range(N)],
        "rdna_order": [("A" if i % 20 else "B") if i % 10 == 0 else None for i in range(N)],
        "rdna_taxonomy_source": [("silva" if i % 20 else "pr2") if i % 10 == 0 else None
                                 for i in range(N)],
        "Length": rng.integers(500, 30_000, N),
        "GC_Content": rng.uniform(20, 75, N),
    })
    return frame.drop(columns=list(drop))


def _coordinates(seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"sequence_id": [f"r{i}" for i in range(N)],
                         "pacmap_1": rng.normal(size=N), "pacmap_2": rng.normal(size=N)})


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run both halves of the plotting step on a table, without SpatiaLite."""
    def go(features, mode="all"):
        db = tmp_path / "kmerord.sqlite"
        with sqlite3.connect(db) as conn:
            features.to_sql("features", conn, index=False)
        screen = tmp_path / "dr" / "clr" / "pacmap" / "parameter_screen"
        screen.mkdir(parents=True)
        rows = []
        for i, neighbours in enumerate((5, 25)):
            name = f"n{neighbours}.tsv"
            _coordinates(i).to_csv(screen / name, sep="\t", index=False)
            rows.append({"filename": name, "axis1_name": "n_neighbors",
                         "axis1_value": neighbours, "axis2_name": "min_dist", "axis2_value": 0.1})
        write_screen_manifest(screen, rows)
        monkeypatch.setattr(embedding_plots, "_connect_spatialite", sqlite3.connect)
        monkeypatch.setattr(embedding_plots, "_discover_geometry_methods", lambda c: ["pacmap"])
        monkeypatch.setattr(embedding_plots, "_extract_method_coordinates",
                            lambda c, m: _coordinates(0))
        out = tmp_path / "plots"
        plot_embeddings_from_db(db, out / "embeddings", mode=mode)
        plot_param_screen_features(db, out / "param_screen", mode=mode)
        return {str(path.relative_to(out)) for path in out.rglob("*.png")}
    return go


TIARA_FILES = {
    "embeddings/tiara_vs_rdna_order.png",
    "embeddings/gc_length_by_tiara_class.png",
    "embeddings/pacmap/pacmap_tiara_class_panels.png",
    "embeddings/pacmap/pacmap_gc_and_length.png",
    "embeddings/pacmap/pacmap_by_rdna_order_highlight_tiara_hist.png",
    "embeddings/pacmap/pacmap_by_rdna_order_highlight_tiara_gc_hist.png",
    "param_screen/clr/pacmap/pacmap_by_rdna_order_highlight_tiara_hist.png",
    "param_screen/clr/pacmap/pacmap_by_rdna_order_highlight_tiara_gc_hist.png",
}


def test_every_view_is_written_beside_the_existing_plots(run):
    names = run(_features())
    assert TIARA_FILES <= names
    assert "embeddings/pacmap/pacmap_by_rdna_order_highlight_hist.png" in names
    assert not [n for n in names if "taxonomy_source_highlight_tiara" in n]


def test_without_tiara_none_are_written(run):
    names = run(_features(class_combined=None))
    assert not {n for n in names if "tiara" in n}
    assert "embeddings/pacmap/pacmap_by_rdna_order_highlight_hist.png" in names


def test_without_length_and_gc_the_rest_is_still_written(run):
    names = run(_features(Length=None, GC_Content=None))
    assert "embeddings/pacmap/pacmap_by_rdna_order_highlight_tiara.png" in names
    assert "embeddings/pacmap/pacmap_tiara_class_panels.png" in names
    assert "embeddings/tiara_vs_rdna_order.png" in names
    assert not {n for n in names if "gc_length" in n or "tiara_gc" in n or "gc_and" in n}


@pytest.mark.parametrize("mode", ["density", "continuous"])
def test_modes_without_categories_write_none(run, mode):
    assert not {n for n in run(_features(), mode=mode) if "tiara" in n}


def test_every_read_gets_the_class_it_has():
    frame = _features()
    cls = with_class(frame)["cls"]
    assert (cls == frame["class_combined"].fillna("no value")).all()


def test_the_summary_is_skipped_without_rdna_labels(tmp_path):
    plot_tiara_summary(_features(rdna_order=None, rdna_taxonomy_source=None), tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"gc_length_by_tiara_class.png"}


def test_a_screen_panel_shows_the_source_and_the_gc():
    frame = _features().merge(_coordinates(0), on="sequence_id")
    groups = highlight_groups(frame, "rdna_order")
    plain = render_highlight_panel(frame.drop(columns="rdna_taxonomy_source"), "pacmap",
                                   groups, 220, tiara=True)
    shaped = render_highlight_panel(frame, "pacmap", groups, 220, tiara=True)
    shaded = render_highlight_panel(frame, "pacmap", groups, 220, tiara=True, gc_field=True)
    assert plain.tobytes() != shaped.tobytes() != shaded.tobytes()
    assert np.asarray(shaded.convert("L")).mean() < np.asarray(shaped.convert("L")).mean()


def test_a_legend_group_has_the_shape_its_reads_share():
    frame = _features()
    groups = highlight_groups(frame, "rdna_order")
    labels = [group.label for group in groups.groups]
    frame.loc[frame["rdna_order"] == "B", "rdna_taxonomy_source"] = "pr2"
    frame.loc[frame["rdna_order"] == "A", "rdna_taxonomy_source"] = "silva"
    rdna = frame[frame["rdna_order"].notna()]
    assert dict(zip(labels, group_markers(groups, rdna))) == {"A": "o", "B": "^"}
