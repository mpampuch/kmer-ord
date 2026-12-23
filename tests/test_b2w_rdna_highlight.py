"""The binner's optional rDNA highlight style. The standard style must not change."""
import base64
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kmer_ord.dash import b2w
from kmer_ord.io.database import (
    create_coordinates_table,
    create_features_table,
    initialize_spatialite_db,
    populate_coordinates_table,
    populate_features_table,
)
from kmer_ord.vis.categorical_palettes import (
    HIGHLIGHT_DARK,
    HIGHLIGHT_LIGHT,
)
from kmer_ord.vis.highlight_plots import highlight_groups

N = 400


@pytest.fixture()
def database(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    family = ["A"] * 12 + ["B"] * 6 + [None] * (N - 18)
    domain = ["Bacteria"] * 21 + [None] * (N - 21)
    features = pd.DataFrame({
        "sequence_id": [f"r{i}" for i in range(N)],
        "GC_Content": np.linspace(20, 80, N),
        "class_combined": "bacteria",
        "rdna_domain": domain,
        "rdna_family": family,
    })
    xy = rng.uniform(-1, 1, (N, 2))
    coords = pd.DataFrame({"sequence_id": features["sequence_id"],
                           "pacmap_1": xy[:, 0], "pacmap_2": xy[:, 1]})
    path = tmp_path / "kmerord.sqlite"
    conn = initialize_spatialite_db(path)
    create_features_table(conn, features)
    populate_features_table(conn, features)
    populate_coordinates_table(conn, coords, create_coordinates_table(conn, coords))
    conn.close()
    b2w._coordinate_cache.clear()
    monkeypatch.setattr(b2w, "GLOBAL_DB_PATH", str(path), raising=False)
    yield str(path)
    b2w._coordinate_cache.clear()


def _update(feature, style, *, mode="dr-comparison", overlay=None, gc_max=None, monkeypatch):
    class Context:
        triggered_id = "update-plots-button"
    monkeypatch.setattr(b2w, "ctx", Context)
    ids = [{"column_name": "GC_Content"}]
    return b2w.update_multiple_coord_plots(
        1, overlay, mode, ["pacmap"] if mode == "dr-comparison" else "pacmap",
        feature, [feature], "viridis", "glasbey",
        [None], ids, [gc_max], ids, [], [], 3, [], [], style, 6,
    )


def _image(result):
    figure = result[2][0][0]["figure"]
    encoded = figure["layout"]["images"][0]["source"].split(",", 1)[1]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGBA"))


def _text(component):
    if component is None or isinstance(component, (str, int, float)):
        return str(component or "")
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        return " | ".join(filter(None, map(_text, children)))
    return _text(children)


def _colored(image):
    rgb = image[..., :3].astype(int)
    return int(((rgb.max(axis=2) - rgb.min(axis=2) > 60) & (image[..., 3] > 0)).sum())


def test_groups_take_the_theme_they_are_asked_for():
    features = pd.DataFrame({"sequence_id": ["a", "b"], "rdna_family": ["A", None],
                             "rdna_domain": ["Bacteria", "Bacteria"]})
    for theme in (HIGHLIGHT_LIGHT, HIGHLIGHT_DARK):
        groups = highlight_groups(features, "rdna_family", theme)
        assert [group.color for group in groups.groups] == [theme.palette[0], theme.unranked]


def test_standard_style_is_the_default_and_unchanged(database, monkeypatch):
    frame = b2w.load_coordinates_from_db(database, ["pacmap"], ["rdna_family"])
    expected = b2w.create_datashader_image(frame, "x_pacmap", "y_pacmap", "rdna_family",
                                           "glasbey", px_spread=3)
    result = _update("rdna_family", "standard", monkeypatch=monkeypatch)
    assert np.array_equal(_image(result), np.asarray(expected.convert("RGBA")))
    assert "NA" in _text(result[1])


def test_highlight_makes_rdna_reads_larger_and_counts_them(database, monkeypatch):
    standard = _update("rdna_family", "standard", monkeypatch=monkeypatch)
    highlight = _update("rdna_family", "highlight", monkeypatch=monkeypatch)

    assert _image(highlight).shape == _image(standard).shape
    assert _colored(_image(highlight)) > 2 * _colored(_image(standard))
    legend = _text(highlight[1])
    for entry in ("A (12)", "B (6)", "no family (3)"):
        assert entry in legend


def test_highlight_points_sit_where_the_standard_points_do(database):
    """Lasso selection uses the axis ranges, so the image must cover the same area."""
    frame = b2w.load_coordinates_from_db(database, ["pacmap"], ["rdna_family", "rdna_domain"])
    groups = b2w.rdna_highlight(database, "rdna_family")
    image = np.asarray(b2w.create_highlight_image(
        frame, "x_pacmap", "y_pacmap", groups, point_px=4, plot_width=600, plot_height=600))
    x, y = frame["x_pacmap"], frame["y_pacmap"]
    background = np.array([int(HIGHLIGHT_DARK.background[i:i + 2], 16) for i in (1, 3, 5)])
    checked = 0
    for i in range(12):
        col = int((x[i] - x.min()) / (x.max() - x.min()) * 600)
        row = 599 - int((y[i] - y.min()) / (y.max() - y.min()) * 600)
        if 5 < col < 594 and 5 < row < 594:
            pixel = image[row, col]
            assert pixel[3] > 150 and np.abs(pixel[:3].astype(int) - background).max() > 40
            checked += 1
    assert checked > 5


def test_filter_changes_counts_but_not_colours(database, monkeypatch):
    # GC rises with the read number, so this keeps r0 to r8: only family A.
    everything = b2w.rdna_highlight(database, "rdna_family")
    result = _update("rdna_family", "highlight", gc_max=21.3, monkeypatch=monkeypatch)
    legend = _text(result[1])
    assert "A (9)" in legend and "B (" not in legend and "no family" not in legend
    assert everything.groups[0].color == HIGHLIGHT_DARK.palette[0]


def test_a_filter_that_leaves_no_reads_does_not_fail(database, monkeypatch):
    """Same outcome as the standard style, whatever that is."""
    outcomes = []
    for style in ("standard", "highlight"):
        try:
            _update("rdna_family", style, gc_max=1, monkeypatch=monkeypatch)
            outcomes.append(None)
        except Exception as exc:
            outcomes.append(type(exc))
    assert outcomes[0] == outcomes[1] or outcomes[1] is None


@pytest.mark.parametrize("feature", ["class_combined", "GC_Content", b2w.DENSITY_FEATURE])
def test_other_features_ignore_the_highlight_style(database, monkeypatch, feature):
    standard = _update(feature, "standard", monkeypatch=monkeypatch)
    highlight = _update(feature, "highlight", monkeypatch=monkeypatch)
    assert np.array_equal(_image(standard), _image(highlight))


def test_feature_comparison_uses_the_highlight_legend(database, monkeypatch):
    result = _update("rdna_family", "highlight", mode="feature-comparison", monkeypatch=monkeypatch)
    assert "A (12)" in _text(result[0])


def test_overlay_is_still_drawn_over_the_highlight(database, monkeypatch):
    result = _update("rdna_family", "highlight", overlay=["r1", "r2"], monkeypatch=monkeypatch)
    assert len(result[2][0][0]["figure"]["layout"]["images"]) == 2


def test_same_groups_without_the_cache(database, monkeypatch):
    cached = _text(_update("rdna_family", "highlight", monkeypatch=monkeypatch)[1])
    monkeypatch.setattr(b2w, "COORDINATE_CACHE_ENABLED", False)
    assert _text(_update("rdna_family", "highlight", monkeypatch=monkeypatch)[1]) == cached


def test_sidebar_offers_the_style_with_standard_selected(database):
    sidebar = b2w.build_dynamic_sidebar([{"column_name": "rdna_family", "type": "categorical"}])
    controls = {str(getattr(c, "id", None)): c for c in sidebar._traverse()}
    assert controls["rdna-style-toggle"].value == "standard"
    assert [o["value"] for o in controls["rdna-style-toggle"].options] == ["standard", "highlight"]
    assert "rdna-point-size-input" in controls


def test_point_size_is_shown_only_for_the_highlight_style():
    assert b2w.toggle_rdna_point_size("standard") == {"display": "none"}
    assert b2w.toggle_rdna_point_size("highlight") == {"display": "block"}
