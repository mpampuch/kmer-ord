"""Readable rDNA plots: small faded reads with larger coloured rDNA reads on top."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kmer_ord.io.database import (
    create_coordinates_table,
    create_features_table,
    initialize_spatialite_db,
    populate_coordinates_table,
    populate_features_table,
)
from kmer_ord.vis.categorical_palettes import HIGHLIGHT_OTHER, HIGHLIGHT_PALETTE, HIGHLIGHT_UNRANKED
from kmer_ord.vis.embedding_plots import plot_embeddings_from_db
from kmer_ord.vis.highlight_plots import (
    display_name,
    highlight_groups,
    render_background,
    save_highlight_plot,
)


def _features(family, domain=None):
    family = pd.Series(family, dtype=object)
    if domain is None:
        domain = family.where(family.isna(), "Bacteria")
    return pd.DataFrame({
        "sequence_id": [f"r{i}" for i in range(len(family))],
        "rdna_domain": pd.Series(domain, dtype=object),
        "rdna_family": family,
    })


def _legend(groups):
    return [(group.label, group.count) for group in groups.groups]


def test_groups_are_ordered_by_size_and_take_palette_colours_in_order():
    groups = highlight_groups(_features(["B"] * 2 + ["A"] * 5 + [None] * 9), "rdna_family")

    assert _legend(groups) == [("A", 5), ("B", 2)]
    assert [group.color for group in groups.groups] == list(HIGHLIGHT_PALETTE[:2])


def test_equal_counts_are_ordered_by_name():
    groups = highlight_groups(_features(["B", "A", "C", None]), "rdna_family")
    assert [group.label for group in groups.groups] == ["A", "B", "C"]


def test_groups_past_the_palette_fold_into_other():
    n = len(HIGHLIGHT_PALETTE)
    names = [f"F{i:02d}" for i in range(n + 3) for _ in range(n + 4 - i)]
    groups = highlight_groups(_features(names), "rdna_family")

    assert len(groups.groups) == n + 1
    last = groups.groups[-1]
    assert (last.label, last.color) == ("other (3 groups)", HIGHLIGHT_OTHER)
    assert sum(group.count for group in groups.groups) == len(names)


def test_a_single_extra_group_keeps_its_name():
    n = len(HIGHLIGHT_PALETTE)
    names = [f"F{i:02d}" for i in range(n + 1) for _ in range(n + 2 - i)]
    last = highlight_groups(_features(names), "rdna_family").groups[-1]
    assert (last.label, last.color) == (f"F{n:02d}", HIGHLIGHT_OTHER)


def test_rdna_reads_without_a_label_at_this_rank_are_their_own_group():
    features = _features(["A", None, None, None], domain=["Bacteria", "Bacteria", "Bacteria", None])
    groups = highlight_groups(features, "rdna_family")

    assert _legend(groups) == [("A", 1), ("no family", 2)]
    assert groups.groups[-1].color == HIGHLIGHT_UNRANKED
    assert groups.key.to_dict() == {"r0": 0, "r1": 1, "r2": 1}  # r3 has no rDNA


def test_empty_strings_count_as_missing():
    groups = highlight_groups(_features(["A", "", None], domain=["Bacteria", "", None]), "rdna_family")
    assert _legend(groups) == [("A", 1)]


def test_column_without_labels_gives_no_groups():
    assert highlight_groups(_features([None, None], domain=["Bacteria", None]), "rdna_family") is None


@pytest.mark.parametrize("raw, shown", [
    ("Sphaeropleales_X", "Sphaeropleales (unclassified)"),
    ("Sphaeropleales_XXX", "Sphaeropleales (unclassified)"),
    ("Sphaeropleales_X:plas", "Sphaeropleales (unclassified):plas"),
    ("Comamonadaceae", "Comamonadaceae"),
    ("Clade_Xa", "Clade_Xa"),
])
def test_pr2_placeholder_names_are_readable(raw, shown):
    assert display_name(raw) == shown


def test_names_that_would_look_the_same_stay_separate():
    groups = highlight_groups(_features(["Algae_X"] * 3 + ["Algae_XX"] * 2), "rdna_family")
    assert _legend(groups) == [("Algae_X", 3), ("Algae_XX", 2)]


def _pixels(path, hex_color, tolerance=6):
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)])
    image = np.asarray(Image.open(path).convert("RGB")).astype(int)
    return int((np.abs(image - rgb).max(axis=2) <= tolerance).sum())


def _plot(tmp_path, family, name="out.png"):
    features = _features(family)
    rng = np.random.default_rng(0)
    merged = features.assign(pacmap_1=rng.uniform(-1, 1, len(features)),
                             pacmap_2=rng.uniform(-1, 1, len(features)))
    background = render_background(merged, "pacmap_1", "pacmap_2")
    out = tmp_path / name
    save_highlight_plot(merged, "pacmap", "rdna_family",
                        highlight_groups(features, "rdna_family"), background, out)
    return out


def test_rdna_reads_cover_more_pixels_than_the_same_number_of_background_reads(tmp_path):
    from kmer_ord.vis.categorical_palettes import HIGHLIGHT_BACKGROUND

    out = _plot(tmp_path, ["A"] * 200 + [None] * 200)
    # The legend marker is one more dot, far smaller than the margin tested here.
    assert _pixels(out, HIGHLIGHT_BACKGROUND) > 0
    data = np.asarray(Image.open(out).convert("RGB")).astype(int)
    coloured = int(((data.max(axis=2) - data.min(axis=2)) > 60).sum())
    assert coloured > 10 * _pixels(out, HIGHLIGHT_BACKGROUND)


def test_a_long_legend_is_not_clipped(tmp_path):
    short = Image.open(_plot(tmp_path, ["A", None], "short.png"))
    long = Image.open(_plot(tmp_path, ["A" * 80, None], "long.png"))
    assert long.width > short.width and long.height == short.height
    # A white strip is left at the right edge.
    assert (np.asarray(long.convert("RGB"))[:, -5:] == 255).all()


def _database(tmp_path, features):
    rng = np.random.default_rng(1)
    coords = {"sequence_id": features["sequence_id"]}
    for method in ("pacmap", "umap"):
        coords[f"{method}_1"], coords[f"{method}_2"] = rng.uniform(-1, 1, (2, len(features)))
    coords = pd.DataFrame(coords)
    conn = initialize_spatialite_db(tmp_path / "kmerord.sqlite")
    create_features_table(conn, features)
    populate_features_table(conn, features)
    populate_coordinates_table(conn, coords, create_coordinates_table(conn, coords))
    conn.close()
    return tmp_path / "kmerord.sqlite"


def test_visualise_writes_the_readable_plot_beside_the_existing_one(tmp_path):
    features = _features(["A"] * 5 + ["B"] * 3 + [None] * 60).assign(
        GC_Content=50.0, class_combined="bacteria")
    db = _database(tmp_path, features)

    plot_embeddings_from_db(db, tmp_path / "plots", mode="categorical")

    for method in ("pacmap", "umap"):
        names = {path.name for path in (tmp_path / "plots" / method).glob("*.png")}
        assert {f"{method}_by_rdna_family.png", f"{method}_by_rdna_family_highlight.png",
                f"{method}_by_rdna_domain_highlight.png"} <= names
        # Only rDNA columns get one.
        assert f"{method}_by_class_combined_highlight.png" not in names


@pytest.mark.parametrize("mode", ["density", "continuous"])
def test_other_modes_do_not_write_it(tmp_path, mode):
    db = _database(tmp_path, _features(["A"] * 5 + [None] * 30).assign(GC_Content=50.0))
    plot_embeddings_from_db(db, tmp_path / "plots", mode=mode)
    assert not list((tmp_path / "plots").rglob("*_highlight.png"))


def test_a_database_without_rdna_columns_still_plots(tmp_path):
    features = _features([None] * 20).drop(columns=["rdna_domain", "rdna_family"])
    db = _database(tmp_path, features.assign(class_combined="bacteria"))
    plot_embeddings_from_db(db, tmp_path / "plots", mode="categorical")
    assert (tmp_path / "plots" / "pacmap" / "pacmap_by_class_combined.png").is_file()
    assert not list((tmp_path / "plots").rglob("*_highlight.png"))
