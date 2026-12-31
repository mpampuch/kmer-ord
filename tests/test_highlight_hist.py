"""Sum-length marginal histograms on the rDNA highlight plots.

The highlight plots say where the labelled reads sit, not how much sequence
each cluster holds. BlobToolKit's blob plots answer that with marginal
histograms whose bars are stacked by category and whose height is the summed
span of the sequences in the bin, not their number. These tests cover the same
idea for kmer-ord, where the span of a read is its `Length` column.

Two variants per column: `all` stacks every read, so the grey unlabelled mass
is visible behind the coloured groups; `rdna` stacks only the rDNA reads, so
the small labelled fraction is at full scale. The plots that exist today must
not move.
"""
import sqlite3

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kmer_ord.vis.categorical_palettes import HIGHLIGHT_BACKGROUND
from kmer_ord.vis.embedding_plots import (
    PARAM_SCREEN_PANEL_PX,
    plot_param_screen_features,
    write_screen_manifest,
)
from kmer_ord.vis.highlight_hist import (
    OUTLINE_ALPHA,
    OUTLINE_WIDTH,
    PANEL_OUTLINE_WIDTH,
    BACKGROUND_ROW,
    GROUP_ALPHA,
    draw_sum_length_hist,
    sum_length_bins,
)
from kmer_ord.vis.highlight_plots import (
    highlight_groups,
    render_background,
    render_highlight_panel,
    save_highlight_plot,
)


# --- fixtures ---------------------------------------------------------------

def _frame(family, x, length):
    """A merged embedding+features frame: what the plotting code is handed."""
    n = len(family)
    return pd.DataFrame({
        "sequence_id": [f"r{i}" for i in range(n)],
        "rdna_family": pd.Series(family, dtype=object),
        "pacmap_1": np.asarray(x, dtype=float),
        "pacmap_2": np.linspace(0.0, 1.0, n),
        "Length": np.asarray(length, dtype=float),
    })


def _groups(frame):
    return highlight_groups(frame, "rdna_family")


def _spread(n, seed=0):
    return np.random.default_rng(seed).normal(size=n)


# --- the numbers ------------------------------------------------------------

class TestTheBinsHoldSummedLength:
    def test_a_bin_holds_the_summed_length_of_its_reads(self):
        """Checked against a plain groupby, not against anything drawn."""
        frame = _frame(["A"] * 6, x=[0.0, 0.1, 0.2, 0.9, 0.95, 1.0],
                       length=[10, 20, 30, 100, 200, 300])
        bins = sum_length_bins(frame, "pacmap_1", _groups(frame), n_bins=2,
                               value_range=(0.0, 1.0), include_background=False)

        assert bins.shape[1] == 1                 # one group, "A"
        assert bins[0, 0] == pytest.approx(60.0)  # 10 + 20 + 30
        assert bins[1, 0] == pytest.approx(600.0)  # 100 + 200 + 300

    def test_total_equals_the_total_length_of_the_reads_included(self):
        frame = _frame(["A"] * 5 + ["B"] * 5, x=_spread(10),
                       length=np.arange(1, 11) * 1000.0)
        bins = sum_length_bins(frame, "pacmap_1", _groups(frame), n_bins=8,
                               value_range=(frame.pacmap_1.min(), frame.pacmap_1.max()),
                               include_background=False)
        assert bins.sum() == pytest.approx(frame["Length"].sum())

    def test_summed_length_is_not_read_count(self):
        """One long read against ten short ones in the same bin."""
        frame = _frame(["A"] + ["B"] * 10, x=[0.5] * 11,
                       length=[100_000] + [100] * 10)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=1,
                               value_range=(0.0, 1.0), include_background=False)
        labels = [g.label for g in groups.groups]

        by_length = dict(zip(labels, bins[0]))
        by_count = {g.label: g.count for g in groups.groups}
        assert by_length["A"] > by_length["B"]   # length says A dominates
        assert by_count["A"] < by_count["B"]     # count says the opposite

    def test_a_group_with_no_reads_in_a_bin_contributes_zero(self):
        frame = _frame(["A"] * 3 + ["B"] * 3, x=[0.1, 0.2, 0.3, 0.8, 0.85, 0.9],
                       length=[10] * 6)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=2,
                               value_range=(0.0, 1.0), include_background=False)
        order = [g.label for g in groups.groups]
        assert bins[0, order.index("B")] == 0.0
        assert bins[1, order.index("A")] == 0.0

    def test_reads_outside_the_range_are_not_counted_twice(self):
        frame = _frame(["A"] * 3, x=[-5.0, 0.5, 5.0], length=[7, 7, 7])
        bins = sum_length_bins(frame, "pacmap_1", _groups(frame), n_bins=4,
                               value_range=(0.0, 1.0), include_background=False)
        assert bins.sum() == pytest.approx(7.0)

    def test_the_last_bin_includes_its_right_edge(self):
        frame = _frame(["A"], x=[1.0], length=[42])
        bins = sum_length_bins(frame, "pacmap_1", _groups(frame), n_bins=4,
                               value_range=(0.0, 1.0), include_background=False)
        assert bins[-1, 0] == pytest.approx(42.0)


class TestTheTwoVariants:
    def test_background_adds_a_row_for_the_unlabelled_reads(self):
        frame = _frame(["A"] * 4 + [None] * 6, x=_spread(10),
                       length=[10] * 4 + [1000] * 6)
        groups = _groups(frame)
        rdna_only = sum_length_bins(frame, "pacmap_1", groups, n_bins=5,
                                    value_range=(-3.0, 3.0), include_background=False)
        with_background = sum_length_bins(frame, "pacmap_1", groups, n_bins=5,
                                          value_range=(-3.0, 3.0), include_background=True)

        assert with_background.shape[1] == rdna_only.shape[1] + 1
        assert with_background.sum() == pytest.approx(frame["Length"].sum())
        assert rdna_only.sum() == pytest.approx(40.0)

    def test_the_background_row_is_the_one_named_by_the_constant(self):
        frame = _frame(["A"] * 2 + [None] * 2, x=_spread(4), length=[5, 5, 50, 50])
        bins = sum_length_bins(frame, "pacmap_1", _groups(frame), n_bins=3,
                               value_range=(-3.0, 3.0), include_background=True)
        assert bins[:, BACKGROUND_ROW].sum() == pytest.approx(100.0)


class TestOutlines:
    """Each group's shape is traced in its own colour at full opacity, so two
    overlapping translucent fills can still be told apart."""

    def _drawn(self, orientation="horizontal", bare=False):
        from matplotlib.figure import Figure
        frame = _frame(["A"] * 6 + ["B"] * 6 + [None] * 12, x=_spread(24),
                       length=[10] * 24)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=6,
                               value_range=(-3.0, 3.0), include_background=True)
        figure = Figure(figsize=(3, 1), dpi=100)
        axes = figure.add_subplot(111)
        draw_sum_length_hist(axes, bins, groups, orientation=orientation,
                             log=True, bare=bare)
        return axes, bins, groups

    def test_every_group_with_data_gets_an_outline(self):
        axes, bins, groups = self._drawn()
        with_data = sum(1 for index in range(len(groups.groups))
                        if bins[:, index].any())
        assert len(axes.lines) == with_data

    def test_an_outline_carries_its_group_colour(self):
        from matplotlib.colors import to_hex
        axes, _bins, groups = self._drawn()
        drawn = {to_hex(line.get_color()) for line in axes.lines}
        for group in groups.groups:
            assert to_hex(group.color) in drawn

    def test_the_outline_is_opaque(self):
        axes, _bins, _groups = self._drawn()
        assert axes.lines
        assert OUTLINE_ALPHA == 1.0
        for line in axes.lines:
            assert (line.get_alpha() or 1.0) == OUTLINE_ALPHA

    def test_the_fill_stays_translucent_under_it(self):
        from matplotlib.colors import to_hex
        axes, _bins, _groups = self._drawn()
        group_patches = [patch for patch in axes.patches
                         if to_hex(patch.get_facecolor())
                         != to_hex(HIGHLIGHT_BACKGROUND)]
        assert group_patches
        for patch in group_patches:
            assert patch.get_alpha() == GROUP_ALPHA < 1.0

    def test_the_outline_traces_the_tops_of_that_group_s_bars(self):
        from matplotlib.colors import to_hex
        axes, bins, groups = self._drawn()
        positive = bins[bins > 0]
        floor = float(positive.min()) * 0.5
        tops = {to_hex(line.get_color()): max(line.get_ydata())
                for line in axes.lines}
        for index, group in enumerate(groups.groups):
            if bins[:, index].any():
                assert tops[to_hex(group.color)] == pytest.approx(
                    float(bins[:, index].max()) + floor, rel=1e-6)

    def test_the_trace_closes_down_to_the_floor_at_each_end(self):
        """So a group reads as a closed shape, not a floating cap."""
        axes, bins, _groups = self._drawn()
        positive = bins[bins > 0]
        floor = float(positive.min()) * 0.5
        assert any(np.nanmin(line.get_ydata()) == pytest.approx(floor)
                   for line in axes.lines)

    def test_the_trace_breaks_over_an_empty_bin(self):
        """A gap in the bars must be a gap in the line, not a run along the
        floor: those baseline runs pile up into a solid bar at the axis."""
        from matplotlib.figure import Figure
        frame = _frame(["A", "A", "A"], x=[-2.5, 2.5, 2.4], length=[10, 10, 10])
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=6,
                               value_range=(-3.0, 3.0), include_background=False)
        empty = [i for i in range(6) if bins[i, 0] == 0]
        assert empty, "fixture must leave a bin empty"
        figure = Figure(figsize=(3, 1), dpi=100)
        axes = figure.add_subplot(111)
        draw_sum_length_hist(axes, bins, groups, orientation="horizontal",
                             log=True)
        assert np.isnan(axes.lines[0].get_ydata()).any()

    def test_orientation_swaps_the_outline_axes(self):
        flat, _b, _g = self._drawn("horizontal")
        upright, _b2, _g2 = self._drawn("vertical")
        assert max(flat.lines[0].get_xdata()) <= 1.0
        assert max(upright.lines[0].get_ydata()) <= 1.0
        assert max(upright.lines[0].get_xdata()) > 1.0

    def test_a_panel_outline_is_thinner(self):
        full, _b, _g = self._drawn(bare=False)
        panel, _b2, _g2 = self._drawn(bare=True)
        assert panel.lines[0].get_linewidth() == PANEL_OUTLINE_WIDTH
        assert full.lines[0].get_linewidth() == OUTLINE_WIDTH
        assert PANEL_OUTLINE_WIDTH < OUTLINE_WIDTH

    def test_the_background_silhouette_has_no_outline(self):
        from matplotlib.colors import to_hex
        axes, _bins, _groups = self._drawn()
        drawn = {to_hex(line.get_color()) for line in axes.lines}
        assert to_hex(HIGHLIGHT_BACKGROUND) not in drawn


class TestDrawing:
    def _axes(self):
        from matplotlib.figure import Figure
        figure = Figure(figsize=(3, 1), dpi=100)
        return figure, figure.add_subplot(111)

    def test_bars_take_the_group_colours_of_the_scatter(self):
        frame = _frame(["A"] * 5 + ["B"] * 5, x=_spread(10), length=[10] * 10)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=4,
                               value_range=(-3.0, 3.0), include_background=False)
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal", log=True)

        from matplotlib.colors import to_hex
        drawn = {to_hex(patch.get_facecolor()) for patch in axes.patches}
        for group in groups.groups:
            assert to_hex(group.color) in drawn

    def test_the_background_is_drawn_in_the_background_grey(self):
        frame = _frame(["A"] * 3 + [None] * 7, x=_spread(10), length=[10] * 10)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=4,
                               value_range=(-3.0, 3.0), include_background=True)
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal", log=True)

        from matplotlib.colors import to_hex
        drawn = {to_hex(patch.get_facecolor()) for patch in axes.patches}
        assert to_hex(HIGHLIGHT_BACKGROUND) in drawn

    def test_an_all_zero_histogram_does_not_raise_on_the_log_axis(self):
        frame = _frame(["A"] * 3, x=[9.0] * 3, length=[10] * 3)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=4,
                               value_range=(0.0, 1.0), include_background=False)
        assert bins.sum() == 0.0
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal", log=True)

        figure.canvas.draw()  # the log limits must be usable

    def test_the_group_bars_are_translucent(self):
        """The grey silhouette sits behind them; alpha is what lets it show."""
        frame = _frame(["A"] * 3 + ["B"] * 3 + [None] * 10, x=_spread(16),
                       length=[10] * 16)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=4,
                               value_range=(-3.0, 3.0), include_background=True)
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal", log=True)

        from matplotlib.colors import to_hex
        grey = to_hex(HIGHLIGHT_BACKGROUND)
        group_alphas, background_alphas = [], []
        for patch in axes.patches:
            alpha = patch.get_facecolor()[3]
            (background_alphas if to_hex(patch.get_facecolor()) == grey
             else group_alphas).append(alpha)
        assert group_alphas and background_alphas
        assert all(a == pytest.approx(GROUP_ALPHA) for a in group_alphas)
        assert all(a == pytest.approx(1.0) for a in background_alphas), \
            "the silhouette is what shows through; it stays opaque"

    def test_the_rdna_only_variant_is_translucent_too(self):
        """No background column there, but the groups still overlap each other."""
        frame = _frame(["A"] * 4 + ["B"] * 4, x=_spread(8), length=[10] * 8)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=4,
                               value_range=(-3.0, 3.0), include_background=False)
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal", log=True)

        assert axes.patches
        assert all(patch.get_facecolor()[3] == pytest.approx(GROUP_ALPHA)
                   for patch in axes.patches)

    def test_alpha_is_a_partial_transparency(self):
        assert 0.0 < GROUP_ALPHA < 1.0

    def test_the_grey_shows_through_a_coloured_bar(self):
        """Rendered: a pixel inside a group bar is not the flat group colour."""
        from matplotlib.colors import to_rgb
        frame = _frame(["A"] * 4 + [None] * 40, x=np.zeros(44), length=[10] * 44)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=1,
                               value_range=(-1.0, 1.0), include_background=True)
        figure, axes = self._axes()
        axes.set_position([0.0, 0.0, 1.0, 1.0])

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal",
                             log=True, bare=True)
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba())[:, :, :3] / 255.0

        flat = np.asarray(to_rgb(groups.groups[0].color))
        inside = np.abs(pixels - flat).sum(axis=2) < 0.02
        assert not inside.any(), \
            "a bar drawn at full opacity hides the silhouette behind it"

    def test_the_groups_are_overlaid_not_stacked(self):
        """Every group starts at the same floor, so a bar is that group's own
        total and the group behind it stays visible through the alpha."""
        frame = _frame(["A"] * 5 + ["B"] * 5, x=np.zeros(10),
                       length=[10] * 5 + [100] * 5)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=1,
                               value_range=(-1.0, 1.0), include_background=False)
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal", log=True)

        bottoms = {round(patch.get_y(), 9) for patch in axes.patches}
        assert len(bottoms) == 1, "a stacked bar would start on top of its neighbour"
        heights = sorted(round(patch.get_height(), 6) for patch in axes.patches)
        assert heights[-1] > heights[0], "each bar is its own group's total"

    def test_a_group_behind_a_shorter_one_is_still_visible(self):
        """The taller group shows above the shorter one drawn over it."""
        frame = _frame(["A"] * 5 + ["B"] * 2, x=np.zeros(7),
                       length=[100] * 5 + [10] * 2)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_1", groups, n_bins=1,
                               value_range=(-1.0, 1.0), include_background=False)
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="horizontal", log=True)

        tops = sorted(patch.get_y() + patch.get_height() for patch in axes.patches)
        assert tops[-1] > tops[0]

    def test_vertical_bars_run_along_the_other_axis(self):
        frame = _frame(["A"] * 6, x=_spread(6), length=[10] * 6)
        groups = _groups(frame)
        bins = sum_length_bins(frame, "pacmap_2", groups, n_bins=4,
                               value_range=(0.0, 1.0), include_background=False)
        figure, axes = self._axes()

        draw_sum_length_hist(axes, bins, groups, orientation="vertical", log=True)

        widths = [patch.get_width() for patch in axes.patches]
        heights = [patch.get_height() for patch in axes.patches]
        assert len(set(np.round(heights, 9))) == 1   # one bar thickness
        assert len(set(np.round(widths, 9))) > 1     # lengths differ


# --- the single-embedding plots ---------------------------------------------

def _save(frame, out_dir, name, histograms):
    groups = _groups(frame)
    background = render_background(frame, "pacmap_1", "pacmap_2")
    path = out_dir / name
    save_highlight_plot(frame, "pacmap", "rdna_family", groups, background, path,
                        histograms=histograms)
    return path


class TestTheSinglePlots:
    def test_the_plot_without_histograms_is_byte_identical(self, tmp_path):
        frame = _frame(["A"] * 20 + ["B"] * 10 + [None] * 200,
                       x=_spread(230), length=[15000] * 230)
        before = _save(frame, tmp_path, "a.png", histograms=None).read_bytes()
        _save(frame, tmp_path, "withhist.png", histograms="all")
        after = _save(frame, tmp_path, "b.png", histograms=None).read_bytes()
        assert before == after

    @pytest.mark.parametrize("variant", ["all", "rdna"])
    def test_the_histogram_variant_is_taller_and_wider(self, tmp_path, variant):
        frame = _frame(["A"] * 20 + ["B"] * 10 + [None] * 200,
                       x=_spread(230), length=[15000] * 230)
        plain = Image.open(_save(frame, tmp_path, "plain.png", histograms=None))
        withhist = Image.open(_save(frame, tmp_path, f"{variant}.png", histograms=variant))
        assert withhist.height > plain.height
        assert withhist.width > plain.width

    def test_the_two_variants_differ(self, tmp_path):
        frame = _frame(["A"] * 20 + [None] * 200, x=_spread(220), length=[15000] * 220)
        a = _save(frame, tmp_path, "all.png", histograms="all").read_bytes()
        b = _save(frame, tmp_path, "rdna.png", histograms="rdna").read_bytes()
        assert a != b

    def test_an_unknown_variant_is_refused(self, tmp_path):
        frame = _frame(["A"] * 5 + [None] * 20, x=_spread(25), length=[15000] * 25)
        with pytest.raises(ValueError):
            _save(frame, tmp_path, "x.png", histograms="counts")

    def test_a_frame_without_a_length_column_is_refused(self, tmp_path):
        frame = _frame(["A"] * 5 + [None] * 20, x=_spread(25), length=[1] * 25)
        frame = frame.drop(columns=["Length"])
        with pytest.raises(KeyError):
            _save(frame, tmp_path, "x.png", histograms="all")


# --- the parameter-screen panels --------------------------------------------

class TestTheScreenPanels:
    def _panel(self, frame, histograms):
        return render_highlight_panel(frame, "pacmap", _groups(frame),
                                      PARAM_SCREEN_PANEL_PX, histograms=histograms)

    def test_the_panel_without_histograms_is_unchanged(self):
        frame = _frame(["A"] * 20 + [None] * 100, x=_spread(120), length=[15000] * 120)
        before = np.asarray(self._panel(frame, None))
        self._panel(frame, "all")
        after = np.asarray(self._panel(frame, None))
        assert np.array_equal(before, after)

    def test_a_histogram_panel_is_still_square_at_the_panel_size(self):
        """The grid compositor assumes every panel is the same size."""
        frame = _frame(["A"] * 20 + [None] * 100, x=_spread(120), length=[15000] * 120)
        panel = self._panel(frame, "all")
        assert panel.size == (PARAM_SCREEN_PANEL_PX, PARAM_SCREEN_PANEL_PX)

    def test_the_histogram_panel_differs_from_the_plain_one(self):
        frame = _frame(["A"] * 20 + [None] * 100, x=_spread(120), length=[15000] * 120)
        plain = np.asarray(self._panel(frame, None))
        withhist = np.asarray(self._panel(frame, "all"))
        assert not np.array_equal(plain, withhist)


# --- end to end through the screen grids ------------------------------------

def _project(tmp_path, families, n_background=300, method="pacmap", with_length=True):
    project = tmp_path / "project"
    screen = project / "dr" / "clr" / method / "parameter_screen"
    screen.mkdir(parents=True)
    ids = [f"read_{i:04d}" for i in range(len(families) + n_background)]
    rng = np.random.default_rng(7)
    rows = []
    for a in (5, 25):
        name = f"reads_clr_{method}_n{a}_min0.1_2D.tsv"
        pd.DataFrame({
            "sequence_id": ids,
            f"{method}_1": rng.normal(size=len(ids)),
            f"{method}_2": rng.normal(size=len(ids)),
        }).to_csv(screen / name, sep="\t", index=False)
        rows.append({"filename": name, "axis1_name": "n_neighbors", "axis1_value": a,
                     "axis2_name": "min_dist", "axis2_value": 0.1})
    write_screen_manifest(screen, rows)
    features = pd.DataFrame({
        "sequence_id": ids,
        "header": [f"hdr_{i}" for i in range(len(ids))],
        "rdna_family": list(families) + [None] * n_background,
        "class_combined": ["bacteria"] * len(ids),
    })
    if with_length:
        features["Length"] = np.full(len(ids), 15000.0)
    with sqlite3.connect(project / "kmerord.sqlite") as conn:
        features.to_sql("features", conn, index=False)
    return project, method


class TestTheScreenGrids:
    def _names(self, project, method):
        out = project / "plots" / "param_screen"
        plot_param_screen_features(project / "kmerord.sqlite", out, mode="categorical")
        return {p.name for p in (out / "clr" / method).glob("*.png")}

    def test_both_histogram_grids_are_written_beside_the_others(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20 + ["B"] * 10)
        names = self._names(project, method)
        assert f"{method}_by_rdna_family.png" in names
        assert f"{method}_by_rdna_family_highlight.png" in names
        assert f"{method}_by_rdna_family_highlight_hist.png" in names
        assert f"{method}_by_rdna_family_highlight_hist_rdna.png" in names

    def test_no_histogram_grid_without_a_length_column(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20, with_length=False)
        names = self._names(project, method)
        assert f"{method}_by_rdna_family_highlight.png" in names
        assert not [n for n in names if n.endswith("_hist.png")]

    def test_the_plain_grids_keep_their_bytes(self, tmp_path):
        a, method = _project(tmp_path / "a", ["A"] * 20 + ["B"] * 10)
        b, _ = _project(tmp_path / "b", ["A"] * 20 + ["B"] * 10, with_length=False)
        out_a = a / "plots" / "param_screen"
        out_b = b / "plots" / "param_screen"
        plot_param_screen_features(a / "kmerord.sqlite", out_a, mode="categorical")
        plot_param_screen_features(b / "kmerord.sqlite", out_b, mode="categorical")
        name = f"{method}_by_rdna_family_highlight.png"
        assert (out_a / "clr" / method / name).read_bytes() == \
               (out_b / "clr" / method / name).read_bytes()
