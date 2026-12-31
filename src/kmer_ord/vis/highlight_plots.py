"""Readable versions of the rDNA embedding plots.

Few reads carry rDNA, so in the datashader plots they are single pixels among
hundreds of thousands of grey ones. Here the reads without rDNA are a faint
layer of single pixels and the rDNA reads are larger coloured points on top.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from kmer_ord.vis.categorical_palettes import (
    TIARA_COLUMN,
    TIARA_REGIONS,
    TIARA_UNKNOWN,
    TIARA_UNKNOWN_LABEL,
    HIGHLIGHT_BACKGROUND,
    HIGHLIGHT_LIGHT,
    HighlightTheme,
)

RDNA_PREFIX = "rdna_"

# The background is one image pixel per bin, so the axes have exactly this size.
PLOT_W, PLOT_H = 1200, 960
MARGIN_LEFT, MARGIN_BOTTOM, MARGIN_TOP, MARGIN_RIGHT = 50, 50, 60, 24
LEGEND_GAP = 16
DPI = 170
POINT_AREA = 9          # points squared: about 7 px across at DPI
POINT_ALPHA = 0.8
LABEL_GAP = 0.07   # closest two region names may sit, as a share of the axis
RANGE_PAD_PX = 12       # keeps a coloured point on the edge inside the axes

# Sum-length marginal histograms, when asked for: a strip above the plot and
# one to its right, each HIST_PX deep with HIST_GAP of white between it and
# the plot. HIST_BINS is the bar count along the full axis.
HIST_PX = 140
HIST_GAP = 8
HIST_BINS = 120

_METHOD_NAMES = {"pacmap": "PaCMAP", "localmap": "LocalMAP", "umap": "UMAP",
                 "tsne": "t-SNE", "trimap": "TriMap", "pca": "PCA"}


@dataclass(frozen=True)
class HighlightGroup:
    label: str
    count: int
    color: str


@dataclass(frozen=True)
class HighlightGroups:
    """groups are in legend order. key holds the position in groups of every
    rDNA read, indexed by sequence_id; other reads are absent. n_named groups
    come first, followed by the grey ones."""
    groups: tuple[HighlightGroup, ...]
    key: pd.Series
    n_named: int

    @property
    def draw_order(self) -> list[int]:
        """Greys underneath, then the largest group first so rare ones stay visible."""
        return [*range(len(self.groups) - 1, self.n_named - 1, -1), *range(self.n_named)]


def rdna_columns(columns) -> list[str]:
    return [column for column in columns if column.startswith(RDNA_PREFIX)]


def rank_name(column: str) -> str:
    return column.removeprefix(RDNA_PREFIX).replace("_", " ")


def display_name(raw: str) -> str:
    """PR2 marks a rank it cannot name with the parent name plus _X, _XX, ..."""
    return re.sub(r"_X+(?=$|:)", " (unclassified)", raw)


def _labels(series: pd.Series) -> pd.Series:
    """The non-blank labels only. Few reads have one, so this stays cheap."""
    text = series.dropna().astype(str)
    return text[text.str.strip() != ""]


def highlight_groups(features_df: pd.DataFrame, column: str,
                     theme: HighlightTheme = HIGHLIGHT_LIGHT) -> HighlightGroups | None:
    """Groups, counts and colours for one rDNA column, or None if it has no labels.

    Computed from the features table, so every embedding method gets the same
    colours. The largest groups take the palette in order and the rest share
    one grey. An rDNA read without a label at this rank gets its own group.
    """
    labels = _labels(features_df[column])
    counts = labels.value_counts()
    if counts.empty:
        return None
    ordered = sorted(counts.index, key=lambda name: (-counts[name], name))
    shown = {name: display_name(name) for name in ordered}
    clashes = pd.Series(list(shown.values())).value_counts()
    shown = {name: text if clashes[text] == 1 else name for name, text in shown.items()}

    top, rest = ordered[:len(theme.palette)], ordered[len(theme.palette):]
    groups = [HighlightGroup(shown[name], int(counts[name]), color)
              for name, color in zip(top, theme.palette)]
    position = {name: index for index, name in enumerate(top)}
    if rest:
        position.update({name: len(groups) for name in rest})
        label = shown[rest[0]] if len(rest) == 1 else f"other ({len(rest)} groups)"
        groups.append(HighlightGroup(label, int(counts[rest].sum()), theme.other))
    key = labels.map(position).astype(int)

    has_rdna = pd.Index([])
    for other in rdna_columns(features_df.columns):
        has_rdna = has_rdna.union(_labels(features_df[other]).index)
    unranked = has_rdna.difference(labels.index)
    if len(unranked):
        key = pd.concat([key, pd.Series(len(groups), index=unranked)])
        groups.append(HighlightGroup(f"no {rank_name(column)}", len(unranked), theme.unranked))

    key.index = features_df.loc[key.index, "sequence_id"]
    return HighlightGroups(tuple(groups), key, n_named=len(top))


@dataclass(frozen=True)
class BackgroundRegion:
    """One Tiara region of the background map: its colour, its size, and where
    to write its name on the plot."""
    label: str
    count: int
    color: str
    at: tuple[float, float] | None = None


@dataclass(frozen=True)
class Background:
    image: np.ndarray
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    regions: tuple[BackgroundRegion, ...] = ()


def _densest_point(mask: np.ndarray, x_range, y_range, box: int = 41):
    """Where to put a region's name: the centre of its densest patch.

    A centroid can land in a hole between two lobes of the same class, so the
    mask is smoothed with a box filter and the brightest pixel wins.
    """
    if not mask.any():
        return None
    pad = box // 2
    padded = np.pad(mask.astype(np.float32), pad)
    cumulative = padded.cumsum(0).cumsum(1)
    cumulative = np.pad(cumulative, ((1, 0), (1, 0)))
    smooth = (cumulative[box:, box:] - cumulative[:-box, box:]
              - cumulative[box:, :-box] + cumulative[:-box, :-box])
    row, col = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    height, width = mask.shape
    x = x_range[0] + (col + 0.5) / width * (x_range[1] - x_range[0])
    y = y_range[0] + (row + 0.5) / height * (y_range[1] - y_range[0])
    return float(x), float(y)


def render_background(df: pd.DataFrame, xcol: str, ycol: str,
                      tiara: bool = False) -> Background:
    """Every read as one faint pixel. Drawn once per method and used for all columns.

    With tiara, the pixels are painted by Tiara's class_combined instead of a
    single grey, so the plot carries both annotations: the map underneath is
    what Tiara calls every read, the bright points on top are the rDNA
    assignments. Regions are painted largest first, so a rare class — the
    organelle reads above all — is never buried under a common one.
    """
    from kmer_ord.vis.embedding_plots import _padded_data_range

    x_range = _padded_data_range(df[xcol], PLOT_W, RANGE_PAD_PX)
    y_range = _padded_data_range(df[ycol], PLOT_H, RANGE_PAD_PX)
    canvas = ds.Canvas(plot_width=PLOT_W, plot_height=PLOT_H, x_range=x_range, y_range=y_range)
    image = np.ones((PLOT_H, PLOT_W, 3))

    if not tiara or TIARA_COLUMN not in df.columns:
        filled = canvas.points(df, xcol, ycol, ds.count()).values > 0
        image[filled] = to_rgb(HIGHLIGHT_BACKGROUND)
        return Background(image, x_range, y_range)

    regions = []
    placed: list[tuple[float, float]] = []
    span = (x_range[1] - x_range[0], y_range[1] - y_range[0])
    for label, mask, color in tiara_region_masks(df):
        pixels = canvas.points(df[mask.values], xcol, ycol, ds.count()).values > 0
        image[pixels] = to_rgb(color)
        at = _densest_point(pixels, x_range, y_range)
        # Two names on top of each other are worse than one name and a legend
        # entry, so a label too close to one already placed is dropped.
        if at is not None and any(abs(at[0] - x) < span[0] * LABEL_GAP
                                  and abs(at[1] - y) < span[1] * LABEL_GAP
                                  for x, y in placed):
            at = None
        if at is not None:
            placed.append(at)
        regions.append(BackgroundRegion(label, int(mask.sum()), color, at))
    return Background(image, x_range, y_range, tuple(regions))


def tiara_region_masks(df: pd.DataFrame) -> list[tuple[str, pd.Series, str]]:
    """Tiara's classes merged into the background regions, largest first.

    Largest first is the drawing order everywhere: painted that way, a rare
    class such as the organelle reads ends up on top instead of buried.
    """
    values = df[TIARA_COLUMN].astype("string")
    named = {name for _label, names, _color in TIARA_REGIONS for name in names}
    members = [(TIARA_UNKNOWN_LABEL, values.isna() | ~values.isin(named), TIARA_UNKNOWN)]
    members += [(label, values.isin(names), color)
                for label, names, color in TIARA_REGIONS]
    members = [m for m in members if m[1].any()]
    return sorted(members, key=lambda m: -int(m[1].sum()))


def save_highlight_plot(df: pd.DataFrame, method: str, column: str, groups: HighlightGroups,
                        background: Background, out_path: Path,
                        histograms: str | None = None) -> None:
    """Draw the rDNA reads over the background and write a PNG.

    A Figure without pyplot, so nothing here changes the style of other plots.

    histograms adds a sum-length marginal histogram on each axis: "all" stacks
    every read with the unlabelled ones in the background grey, "rdna" only
    the labelled reads. None, the default, writes exactly the plot that this
    function has always written.
    """
    from kmer_ord.vis.highlight_hist import (
        check_variant,
        draw_sum_length_hist,
        require_length,
        sum_length_bins,
    )

    check_variant(histograms)
    if histograms is not None:
        require_length(df)
    strip = HIST_PX + HIST_GAP if histograms else 0

    style = {"font.family": "sans-serif", "font.size": 11, "text.color": "#191919",
             "axes.edgecolor": "#bbbbbb", "axes.labelcolor": "#666666", "axes.linewidth": 0.8,
             "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False}
    with rc_context(style):
        height = MARGIN_BOTTOM + PLOT_H + strip + MARGIN_TOP
        figure = Figure(figsize=(1, 1), dpi=DPI, facecolor="white")
        canvas = FigureCanvasAgg(figure)
        axes = figure.add_axes((0, 0, 1, 1))

        axes.imshow(background.image, origin="lower", interpolation="nearest", aspect="auto",
                    extent=(*background.x_range, *background.y_range), zorder=0)
        rdna = df[df["sequence_id"].isin(groups.key.index)]
        position = rdna["sequence_id"].map(groups.key)
        for index in groups.draw_order:
            reads = rdna[position == index]
            axes.scatter(reads[f"{method}_1"], reads[f"{method}_2"], s=POINT_AREA, linewidths=0,
                         alpha=POINT_ALPHA, color=groups.groups[index].color)
        for region in background.regions:
            if region.at is None:
                continue
            text = axes.text(*region.at, region.label, fontsize=9, color="#3f3f3f",
                             ha="center", va="center", zorder=4)
            # The names sit on the map they describe, so a region is never
            # identified by its colour alone.
            text.set_path_effects([withStroke(linewidth=2.5, foreground="white")])
        axes.set_xlim(background.x_range)
        axes.set_ylim(background.y_range)
        axes.set_xticks([])
        axes.set_yticks([])
        name = _METHOD_NAMES.get(method, method)
        axes.set_xlabel(f"{name} 1")
        axes.set_ylabel(f"{name} 2")
        title = f"rDNA reads by {rank_name(column)}"
        if background.regions:
            title += " on Tiara's classes"
        if histograms:
            reads = "all reads" if histograms == "all" else "rDNA reads only"
            title += f" — sum read length (bases, log, {reads})"

        top_axes = right_axes = None
        if histograms:
            include_background = histograms == "all"
            top_axes = figure.add_axes((0, 0, 1, 1))
            right_axes = figure.add_axes((0, 0, 1, 1))
            masks = (tiara_region_masks(df)
                     if background.regions and include_background else None)
            colors = [color for _label, _mask, color in masks] if masks else None
            for strip_axes, axis_col, data_range, orientation, bin_px in (
                    (top_axes, f"{method}_1", background.x_range, "horizontal", PLOT_W),
                    (right_axes, f"{method}_2", background.y_range, "vertical", PLOT_H)):
                bins = sum_length_bins(df, axis_col, groups, n_bins=HIST_BINS,
                                       value_range=data_range,
                                       include_background=include_background,
                                       background_masks=masks)
                draw_sum_length_hist(strip_axes, bins, groups, orientation=orientation,
                                     log=True, background_colors=colors)
            top_axes.set_title(title, loc="left", fontweight="bold", fontsize=12)
        else:
            axes.set_title(title, loc="left", fontweight="bold", fontsize=12)

        handles = [Line2D([], [], marker="o", linestyle="", color=group.color, markersize=6,
                          label=f"{group.label} ({group.count:,})") for group in groups.groups]
        if background.regions:
            # Squares, not dots: the map underneath is a different kind of
            # thing from the reads plotted on top of it.
            handles.append(Line2D([], [], linestyle="", label="Tiara class, background:"))
            handles += [Line2D([], [], marker="s", linestyle="", color=region.color,
                               markersize=8, label=f"{region.label} ({region.count:,})")
                        for region in sorted(background.regions, key=lambda r: -r.count)]
        # The axes edge is LEGEND_GAP pixels to the left of the legend, plus the
        # width of the right-hand histogram strip when there is one.
        legend = axes.legend(handles=handles, loc="upper left", frameon=False, borderpad=0,
                             borderaxespad=0, handletextpad=0.3, fontsize=10,
                             bbox_to_anchor=(1 + (strip + LEGEND_GAP) / PLOT_W, 1))
        legend_w = legend.get_window_extent(canvas.get_renderer()).width

        width = int(np.ceil(MARGIN_LEFT + PLOT_W + strip + LEGEND_GAP + legend_w + MARGIN_RIGHT))
        figure.set_size_inches(width / DPI, height / DPI)
        axes.set_position((MARGIN_LEFT / width, MARGIN_BOTTOM / height,
                           PLOT_W / width, PLOT_H / height))
        if histograms:
            top_axes.set_position((MARGIN_LEFT / width,
                                   (MARGIN_BOTTOM + PLOT_H + HIST_GAP) / height,
                                   PLOT_W / width, HIST_PX / height))
            right_axes.set_position(((MARGIN_LEFT + PLOT_W + HIST_GAP) / width,
                                     MARGIN_BOTTOM / height,
                                     HIST_PX / width, PLOT_H / height))
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.print_png(str(out_path))


# --- parameter-screen panels ------------------------------------------------
# A screen panel is PARAM_SCREEN_PANEL_PX across, against 1200 for a single
# plot, so the same read must be drawn relatively larger to stay visible. The
# marker is sized in pixels here rather than scaled down with the panel.
PANEL_POINT_PX = 2.6
PANEL_BACKGROUND_ALPHA = 0.55
# A panel keeps its outer size so the grid compositor still lines up, so the
# histogram strips take their depth out of the scatter. At this size they read
# as a shape, not as a readable scale: no ticks, no labels.
PANEL_HIST_PX = 34
PANEL_HIST_BINS = 40


def render_highlight_panel(df: pd.DataFrame, method: str, groups: HighlightGroups,
                           size: int, histograms: str | None = None,
                           tiara: bool = False) -> "Image.Image":
    """One parameter-screen cell in the highlight style, as a PIL image.

    No axes, labels or legend: the grid draws those once around the panels.
    Reads without an rDNA label become the faint background; the rDNA reads are
    drawn over them in the colours the single-embedding plots use, so a reader
    can match the two.

    histograms, as in save_highlight_plot, adds a bare sum-length histogram on
    each axis within the same panel size. With tiara the faint background is
    painted by Tiara's classes instead of one grey, as in the single plots;
    the panel is too small for the region names, which the grid's legend
    carries instead.
    """
    from PIL import Image

    from kmer_ord.vis.highlight_hist import (
        check_variant,
        draw_sum_length_hist,
        require_length,
        sum_length_bins,
    )

    check_variant(histograms)
    if histograms is not None:
        require_length(df)

    xcol, ycol = f"{method}_1", f"{method}_2"
    frame = df.dropna(subset=[xcol, ycol])
    if frame.empty:
        return Image.new("RGBA", (size, size), (255, 255, 255, 255))

    figure = Figure(figsize=(size / DPI, size / DPI), dpi=DPI, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    share = PANEL_HIST_PX / size if histograms else 0.0
    axes = figure.add_axes((0, 0, 1 - share, 1 - share))
    axes.set_facecolor("white")

    rdna_ids = groups.key.index
    is_rdna = frame["sequence_id"].isin(rdna_ids)
    background = frame[~is_rdna]
    use_tiara = tiara and TIARA_COLUMN in frame.columns
    if use_tiara:
        # Largest first again, so the organelle reads land on top.
        for _label, mask, color in tiara_region_masks(background):
            part = background[mask.values]
            axes.scatter(part[xcol], part[ycol], s=PANEL_POINT_PX * 0.35, linewidths=0,
                         alpha=PANEL_BACKGROUND_ALPHA, color=color)
    else:
        axes.scatter(background[xcol], background[ycol], s=PANEL_POINT_PX * 0.35,
                     linewidths=0, alpha=PANEL_BACKGROUND_ALPHA,
                     color=HIGHLIGHT_BACKGROUND)

    rdna = frame[is_rdna]
    position = rdna["sequence_id"].map(groups.key)
    for index in groups.draw_order:
        reads = rdna[position == index]
        if reads.empty:
            continue
        axes.scatter(reads[xcol], reads[ycol], s=PANEL_POINT_PX ** 2, linewidths=0,
                     alpha=POINT_ALPHA, color=groups.groups[index].color)

    # Same padding rule as the standard panels, so the two grids line up.
    from kmer_ord.vis.embedding_plots import PARAM_SCREEN_RANGE_PAD_PX, _padded_data_range

    x_range = _padded_data_range(frame[xcol], size, PARAM_SCREEN_RANGE_PAD_PX)
    y_range = _padded_data_range(frame[ycol], size, PARAM_SCREEN_RANGE_PAD_PX)
    axes.set_xlim(x_range)
    axes.set_ylim(y_range)
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)

    if histograms:
        include_background = histograms == "all"
        for position, axis_col, data_range, orientation in (
                ((0.0, 1 - share, 1 - share, share), xcol, x_range, "horizontal"),
                ((1 - share, 0.0, share, 1 - share), ycol, y_range, "vertical")):
            strip_axes = figure.add_axes(position)
            strip_axes.set_facecolor("white")
            masks = (tiara_region_masks(frame)
                     if use_tiara and include_background else None)
            colors = [color for _label, _mask, color in masks] if masks else None
            bins = sum_length_bins(frame, axis_col, groups, n_bins=PANEL_HIST_BINS,
                                   value_range=data_range,
                                   include_background=include_background,
                                   background_masks=masks)
            draw_sum_length_hist(strip_axes, bins, groups, orientation=orientation,
                                 log=True, bare=True, background_colors=colors)

    canvas.draw()
    image = Image.frombuffer("RGBA", canvas.get_width_height(),
                             canvas.buffer_rgba(), "raw", "RGBA", 0, 1).copy()
    return image.resize((size, size)).convert("RGBA")


def panel_legend_key(groups: HighlightGroups,
                     background: "Background | None" = None) -> dict:
    """Legend entries for the screen grid: the same labels and counts as the
    single-embedding plots, in the shape _draw_legend_onto expects.

    With a Tiara background, its regions follow the groups, since the panels
    are too small to carry the region names themselves."""
    key = {f"{group.label} ({group.count:,})": group.color for group in groups.groups}
    if background is not None and background.regions:
        for region in sorted(background.regions, key=lambda r: -r.count):
            key[f"{region.label} ({region.count:,}), background"] = region.color
    return key
