"""Binner legends show every entry and scroll instead of being cut off.

The per-panel legend area used to be 40px high with overflow hidden, so a
feature with more than a handful of categories lost most of its legend.
"""
import pandas as pd

from kmer_ord.dash.b2w import (
    PANEL_LEGEND_MAX_HEIGHT,
    create_panel_legend,
    feature_panel_col_style,
    feature_panel_row_style,
    panel_legend_slot_style,
    shared_legend_container_style,
)


def _entries(component):
    return [child for child in component.children if getattr(child, "title", None)]


def test_panel_legend_area_scrolls_and_has_no_fixed_height():
    style = panel_legend_slot_style()

    assert style["overflowY"] == "auto"
    assert "overflow" not in style
    assert "height" not in style
    assert style["maxHeight"] == PANEL_LEGEND_MAX_HEIGHT


def test_shared_legend_is_capped_and_scrolls():
    style = shared_legend_container_style()

    assert style["overflowY"] == "auto"
    assert "maxHeight" in style


def test_row_and_columns_share_title_plot_and_legend_tracks():
    row = feature_panel_row_style(3)
    col = feature_panel_col_style()

    assert row["display"] == "grid"
    assert row["gridTemplateColumns"] == "repeat(3, minmax(0, 1fr))"
    assert len(row["gridTemplateRows"].split(" auto")) == 2  # auto, plot track, auto
    assert col["gridTemplateRows"] == "subgrid"
    assert col["gridRow"] == "span 3"


def test_many_category_legend_keeps_every_entry_with_a_tooltip():
    names = [f"Genus_with_a_long_name_{i:02d}" for i in range(40)]
    df = pd.DataFrame({"genus": names + [None]})

    component, kind = create_panel_legend(df, "genus", "viridis", "glasbey")

    assert kind == "categorical"
    titles = [entry.title for entry in _entries(component)]
    assert titles[:40] == names
    assert len(titles) == 41  # 40 genera plus the NA entry


def test_continuous_legend_fits_the_minimum_legend_area():
    df = pd.DataFrame({"gc": [20.0, 40.0, 80.0]})

    component, kind = create_panel_legend(df, "gc", "viridis", "glasbey")

    assert kind == "continuous"
    assert component.figure.layout.height <= 60
    assert component.style["height"] == "60px"
