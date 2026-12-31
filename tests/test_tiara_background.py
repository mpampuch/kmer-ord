"""The combined view: Tiara's classes as the map, rDNA as the points.

Written against the behaviour, not the drawing calls, wherever a number can
be checked instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from kmer_ord.vis.categorical_palettes import (
    HIGHLIGHT_BACKGROUND,
    TIARA_COLUMN,
    TIARA_REGIONS,
    TIARA_UNKNOWN,
    TIARA_UNKNOWN_LABEL,
)
from kmer_ord.vis.highlight_hist import sum_length_bins
from kmer_ord.vis.highlight_plots import (
    highlight_groups,
    panel_legend_key,
    render_background,
    render_highlight_panel,
    save_highlight_plot,
    tiara_region_masks,
)


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    classes = (["eukarya"] * 200 + ["bacteria"] * 100 + ["unknown"] * 50
               + ["prokarya"] * 20 + ["archaea"] * 10
               + ["mitochondrion"] * 15 + ["plastid"] * 5)
    classes = classes[:n]
    family = [None] * n
    for i in range(0, n, 40):
        family[i] = "Famy A" if i % 80 == 0 else "Famy B"
    return pd.DataFrame({
        "sequence_id": [f"r{i}" for i in range(n)],
        "class_combined": classes,
        "rdna_family": pd.Series(family, dtype=object),
        "pacmap_1": rng.normal(size=n),
        "pacmap_2": rng.normal(size=n),
        "Length": rng.integers(8_000, 20_000, size=n).astype(float),
    })


class TestTheRegions:
    def test_tiaras_seven_classes_become_four_regions_and_a_grey(self):
        masks = tiara_region_masks(_frame())
        labels = {label for label, _mask, _color in masks}
        assert labels == {TIARA_UNKNOWN_LABEL, "eukarya", "bacteria",
                          "other prokaryote", "organelle"}

    def test_a_region_holds_every_read_of_its_classes(self):
        frame = _frame()
        masks = {label: mask for label, mask, _ in tiara_region_masks(frame)}
        assert int(masks["organelle"].sum()) == 20      # mitochondrion + plastid
        assert int(masks["other prokaryote"].sum()) == 30   # prokarya + archaea

    def test_every_read_lands_in_exactly_one_region(self):
        frame = _frame()
        masks = [mask for _label, mask, _ in tiara_region_masks(frame)]
        assert int(sum(mask.astype(int) for mask in masks).max()) == 1
        assert int(sum(mask.sum() for mask in masks)) == len(frame)

    def test_an_unrecognised_class_falls_to_unknown(self):
        frame = _frame()
        frame.loc[0, TIARA_COLUMN] = "something new"
        frame.loc[1, TIARA_COLUMN] = None
        masks = {label: mask for label, mask, _ in tiara_region_masks(frame)}
        assert bool(masks[TIARA_UNKNOWN_LABEL][0]) and bool(masks[TIARA_UNKNOWN_LABEL][1])

    def test_regions_come_back_largest_first(self):
        sizes = [int(mask.sum()) for _l, mask, _c in tiara_region_masks(_frame())]
        assert sizes == sorted(sizes, reverse=True)


class TestTheBackgroundImage:
    def test_without_tiara_the_image_is_unchanged(self):
        frame = _frame()
        plain = render_background(frame, "pacmap_1", "pacmap_2")
        assert plain.regions == ()
        painted = {to_hex(c) for c in np.unique(plain.image.reshape(-1, 3), axis=0)}
        assert to_hex(HIGHLIGHT_BACKGROUND) in painted

    def test_with_tiara_each_region_paints_pixels(self):
        background = render_background(_frame(), "pacmap_1", "pacmap_2", tiara=True)
        painted = {to_hex(c) for c in np.unique(background.image.reshape(-1, 3), axis=0)}
        for _label, _names, color in TIARA_REGIONS:
            assert to_hex(color) in painted
        assert to_hex(TIARA_UNKNOWN) in painted

    def test_the_regions_carry_their_counts(self):
        background = render_background(_frame(), "pacmap_1", "pacmap_2", tiara=True)
        counts = {region.label: region.count for region in background.regions}
        assert counts["organelle"] == 20
        assert counts["eukarya"] == 200

    def test_a_region_name_is_placed_inside_the_plot(self):
        background = render_background(_frame(), "pacmap_1", "pacmap_2", tiara=True)
        placed = [r for r in background.regions if r.at is not None]
        assert placed
        for region in placed:
            assert background.x_range[0] <= region.at[0] <= background.x_range[1]
            assert background.y_range[0] <= region.at[1] <= background.y_range[1]

    def test_two_names_are_never_written_on_top_of_each_other(self):
        from kmer_ord.vis.highlight_plots import LABEL_GAP
        background = render_background(_frame(), "pacmap_1", "pacmap_2", tiara=True)
        spans = (background.x_range[1] - background.x_range[0],
                 background.y_range[1] - background.y_range[0])
        placed = [r.at for r in background.regions if r.at is not None]
        for i, first in enumerate(placed):
            for second in placed[i + 1:]:
                assert (abs(first[0] - second[0]) >= spans[0] * LABEL_GAP
                        or abs(first[1] - second[1]) >= spans[1] * LABEL_GAP)


class TestTheMarginals:
    def _bins(self, masks):
        frame = _frame()
        groups = highlight_groups(frame, "rdna_family")
        return frame, groups, sum_length_bins(
            frame, "pacmap_1", groups, n_bins=8, value_range=(-3.0, 3.0),
            include_background=True,
            background_masks=tiara_region_masks(frame) if masks else None)

    def test_one_background_column_per_region(self):
        frame, groups, bins = self._bins(masks=True)
        assert bins.shape[1] == len(groups.groups) + len(tiara_region_masks(frame))

    def test_a_region_column_holds_that_regions_summed_length(self):
        """Checked against a groupby, not against the drawing."""
        frame, groups, bins = self._bins(masks=True)
        masks = tiara_region_masks(frame)
        labelled = frame["sequence_id"].isin(groups.key.index)
        for offset, (_label, mask, _color) in enumerate(masks):
            rows = frame[mask.values & ~labelled.values]
            inside = rows[(rows["pacmap_1"] >= -3.0) & (rows["pacmap_1"] <= 3.0)]
            column = bins[:, len(groups.groups) + offset].sum()
            assert column == pytest.approx(inside["Length"].sum(), rel=1e-9)

    def test_without_masks_the_old_single_column_is_kept(self):
        _frame_, groups, bins = self._bins(masks=False)
        assert bins.shape[1] == len(groups.groups) + 1


class TestTheFigures:
    def test_the_plain_plot_is_untouched(self, tmp_path):
        """The combined view is an addition; the rDNA-only figure must not move."""
        frame = _frame()
        groups = highlight_groups(frame, "rdna_family")
        background = render_background(frame, "pacmap_1", "pacmap_2")
        first = tmp_path / "a.png"
        save_highlight_plot(frame, "pacmap", "rdna_family", groups, background, first)
        before = first.read_bytes()
        second = tmp_path / "b.png"
        save_highlight_plot(frame, "pacmap", "rdna_family", groups, background, second)
        assert second.read_bytes() == before

    def test_the_combined_plot_differs_from_the_plain_one(self, tmp_path):
        frame = _frame()
        groups = highlight_groups(frame, "rdna_family")
        plain = tmp_path / "plain.png"
        combined = tmp_path / "combined.png"
        save_highlight_plot(frame, "pacmap", "rdna_family", groups,
                            render_background(frame, "pacmap_1", "pacmap_2"), plain)
        save_highlight_plot(frame, "pacmap", "rdna_family", groups,
                            render_background(frame, "pacmap_1", "pacmap_2", tiara=True),
                            combined)
        assert combined.read_bytes() != plain.read_bytes()
        assert combined.stat().st_size > 0

    def test_a_panel_takes_the_tiara_background(self):
        frame = _frame()
        groups = highlight_groups(frame, "rdna_family")
        plain = render_highlight_panel(frame, "pacmap", groups, 220)
        tiara = render_highlight_panel(frame, "pacmap", groups, 220, tiara=True)
        assert tiara.size == plain.size
        assert tiara.tobytes() != plain.tobytes()

    def test_the_grid_legend_lists_the_regions_after_the_groups(self):
        frame = _frame()
        groups = highlight_groups(frame, "rdna_family")
        background = render_background(frame, "pacmap_1", "pacmap_2", tiara=True)
        key = panel_legend_key(groups, background)
        assert len(key) == len(groups.groups) + len(background.regions)
        assert list(key)[len(groups.groups)].endswith("background")
