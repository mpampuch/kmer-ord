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
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from kmer_ord.vis.categorical_palettes import (
    TIARA_COLUMN,
    TIARA_MISSING,
    TIARA_MISSING_LABEL,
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
LEGEND_PAD, LEGEND_BOX_GAP = 12, 14   # inside a legend's box, and between boxes
DPI = 170
POINT_AREA = 9          # points squared: about 7 px across at DPI
POINT_ALPHA = 0.8
LABEL_GAP = 0.07   # closest two region names may sit, as a share of the axis
LABEL_ALPHA = 0.65  # region names, so the map shows through them
LABEL_MIN_FRACTION = 0.001  # smallest share of reads that gets a name on the map
RANGE_PAD_PX = 12       # keeps a coloured point on the edge inside the axes

# Sum-length marginal histograms, when asked for: a strip above the plot and
# one to its right, each HIST_PX deep with HIST_GAP of white between it and
# the plot. HIST_BINS is the bar count along the full axis.
HIST_PX = 140
HIST_GAP = 8
HIST_BINS = 120

_METHOD_NAMES = {"pacmap": "PaCMAP", "localmap": "LocalMAP", "umap": "UMAP",
                 "tsne": "t-SNE", "trimap": "TriMap", "pca": "PCA"}


# The reference database that named an rDNA read, as the point's shape:
# value -> (name, marker, area relative to a circle's). A triangle needs more
# area than a circle to read as the same size.
SOURCE_COLUMN = "rdna_taxonomy_source"
SOURCE_MARKERS = {"silva": ("SILVA", "o", 1.0), "pr2": ("PR2", "^", 2.2)}
OTHER_SOURCE = ("other source", "s", 1.0)


def source_markers(rdna: pd.DataFrame) -> list[tuple[str, str, float, pd.Series]]:
    """(name, marker, relative area, mask) of each source among the rDNA reads.

    One unnamed circle for all of them when the frame has no source column."""
    if SOURCE_COLUMN not in rdna.columns:
        return [("", "o", 1.0, pd.Series(True, index=rdna.index))]
    source = rdna[SOURCE_COLUMN].astype("string").str.lower()
    found = [(*style, (source == value).fillna(False).astype(bool))
             for value, style in SOURCE_MARKERS.items()]
    found.append((*OTHER_SOURCE, ~source.isin(list(SOURCE_MARKERS)).fillna(False).astype(bool)))
    return [entry for entry in found if entry[3].any()]


def group_markers(groups: "HighlightGroups", rdna: pd.DataFrame) -> list[str]:
    """Each group's shape, for the legend: the one all its reads share, or a
    circle when they are mixed."""
    position = rdna["sequence_id"].map(groups.key)
    used = [{marker for _name, marker, _area, of_source in source_markers(rdna)
             if (of_source & (position == index)).any()}
            for index in range(len(groups.groups))]
    return [markers.pop() if len(markers) == 1 else "o" for markers in used]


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
    gc_field: bool = False


# GC field: the empty space around the reads, shaded by the GC of the reads
# nearby. Grey, because every hue is taken by a Tiara class or an rDNA group.
# The range is fixed, so a shade means the same GC in every sample.
GC_COLUMN = "GC_Content"
GC_RANGE = (30.0, 70.0)
GC_GREYS = ("#f7f7f7", "#858585")
GC_SMOOTH_PX = 8         # blur of the field
GC_REACH_PX = (12, 30)   # full strength up to the first distance, gone at the second
GC_FULL_WEIGHT = 0.03    # smoothed cover at full strength; a lone read stays faint
GC_GAP_PX = 2            # white rim that keeps the pale reads off the grey


# The same for a parameter-screen panel, whose map is about a seventh as wide.
GC_PANEL = {"smooth": 3, "reach": (4, 9), "full_weight": 0.08, "gap": 1.5}


def paint_gc_field(image: np.ndarray, mean_gc: np.ndarray, smooth: float = GC_SMOOTH_PX,
                   reach: tuple[float, float] = GC_REACH_PX,
                   full_weight: float = GC_FULL_WEIGHT, gap: float = GC_GAP_PX) -> np.ndarray:
    """image with its empty pixels shaded by the GC of the reads around them.

    mean_gc is the mean GC of the reads in each pixel, NaN where there are
    none. Every occupied pixel counts once, so a dense pile of reads does not
    spread its GC over its neighbours.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    filled = np.isfinite(mean_gc)
    if not filled.any():
        return image
    weight = gaussian_filter(filled.astype(float), smooth)
    total = gaussian_filter(np.where(filled, mean_gc, 0.0), smooth)
    gc = np.divide(total, weight, out=np.full_like(total, GC_RANGE[0]), where=weight > 1e-9)
    share = np.clip((gc - GC_RANGE[0]) / (GC_RANGE[1] - GC_RANGE[0]), 0, 1)
    low, high = (np.array(to_rgb(color)) for color in GC_GREYS)
    shade = low + share[..., None] * (high - low)

    distance = distance_transform_edt(~filled)
    near, far = reach
    strength = (np.clip((far - distance) / (far - near), 0, 1)
                * np.clip(weight / full_weight, 0, 1))
    strength[distance < gap] = 0
    return np.where(filled[..., None], image, 1 - strength[..., None] * (1 - shade))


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
                      tiara: bool = False, gc_field: bool = False) -> Background:
    """Every read as one faint pixel. Drawn once per method and used for all columns.

    With tiara, the pixels are painted by Tiara's class_combined instead of a
    single grey, so the plot carries both annotations: the map underneath is
    what Tiara calls every read, the bright points on top are the rDNA
    assignments. Regions are painted largest first, so a rare class — the
    organelle calls above all — is never buried under a common one.

    gc_field, with tiara, also shades the space around the reads by their GC.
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
        # A handful of scattered reads has no area of its own to name; its label
        # would sit on another class. Those are in the legend only.
        at = (_densest_point(pixels, x_range, y_range)
              if mask.mean() >= LABEL_MIN_FRACTION else None)
        # Two names on top of each other are worse than one name and a legend
        # entry, so a label too close to one already placed is dropped.
        if at is not None and any(abs(at[0] - x) < span[0] * LABEL_GAP
                                  and abs(at[1] - y) < span[1] * LABEL_GAP
                                  for x, y in placed):
            at = None
        if at is not None:
            placed.append(at)
        regions.append(BackgroundRegion(label, int(mask.sum()), color, at))
    if gc_field:
        image = paint_gc_field(image, canvas.points(df, xcol, ycol, ds.mean(GC_COLUMN)).values)
    return Background(image, x_range, y_range, tuple(regions), gc_field=gc_field)


def tiara_region_masks(df: pd.DataFrame) -> list[tuple[str, pd.Series, str]]:
    """Tiara's class_combined values as background regions, largest first.

    Largest first is the drawing order everywhere: painted that way, a rare
    class such as plastid ends up on top instead of buried.
    """
    values = df[TIARA_COLUMN].astype("string")
    named = {name for _label, names, _color in TIARA_REGIONS for name in names}
    missing = values.isna()
    members = [(TIARA_UNKNOWN_LABEL, ~missing & ~values.isin(named), TIARA_UNKNOWN),
               (TIARA_MISSING_LABEL, missing, TIARA_MISSING)]
    members += [(label, values.isin(names), color)
                for label, names, color in TIARA_REGIONS]
    members = [m for m in members if m[1].any()]
    return sorted(members, key=lambda m: -int(m[1].sum()))


def _draw_legends(axes, renderer, sections, left: float, top: float) -> float:
    """Stack the legends downwards from (left, top), in pixels of the plot area,
    and return the width they take.

    sections is a list of (title, handles). Several get a titled box each, all
    of one width; a single one is drawn plain, as it needs no telling apart.
    """
    def place(handles, title, x, y):
        legend = axes.legend(handles=handles, title=title, loc="upper left", frameon=False,
                             borderpad=0, borderaxespad=0, handletextpad=0.3, fontsize=10,
                             labelspacing=0.4 if title else 0.5, alignment="left",
                             title_fontproperties={"size": 10, "weight": "bold"},
                             bbox_to_anchor=(x / PLOT_W, y / PLOT_H))
        extent = legend.get_window_extent(renderer)
        return legend, extent.width, extent.height

    if len(sections) == 1:
        return place(sections[0][1], None, left, PLOT_H)[1]

    boxes, widest = [], 0.0
    for title, handles in sections:
        legend, width, height = place(handles, title, left + LEGEND_PAD, top - LEGEND_PAD)
        if len(boxes) < len(sections) - 1:
            axes.add_artist(legend)      # or the next axes.legend() replaces it
        boxes.append((top, height + 2 * LEGEND_PAD))
        top -= height + 2 * LEGEND_PAD + LEGEND_BOX_GAP
        widest = max(widest, width)
    for box_top, height in boxes:
        axes.add_patch(Rectangle((left / PLOT_W, (box_top - height) / PLOT_H),
                                 (widest + 2 * LEGEND_PAD) / PLOT_W, height / PLOT_H,
                                 transform=axes.transAxes, clip_on=False, fill=False,
                                 edgecolor="#999999", linewidth=0.7))
    return widest + 2 * LEGEND_PAD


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
        sources = source_markers(rdna)
        for index in groups.draw_order:
            for _name, marker, area, of_source in sources:
                reads = rdna[(position == index) & of_source]
                if reads.empty:
                    continue
                axes.scatter(reads[f"{method}_1"], reads[f"{method}_2"], s=POINT_AREA * area,
                             marker=marker, linewidths=0, alpha=POINT_ALPHA,
                             color=groups.groups[index].color)
        for region in background.regions:
            if region.at is None:
                continue
            text = axes.text(*region.at, region.label, fontsize=9, color="#3f3f3f",
                             ha="center", va="center", zorder=4, alpha=LABEL_ALPHA)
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
            strips = [(strip_axes, orientation,
                       sum_length_bins(df, axis_col, groups, n_bins=HIST_BINS,
                                       value_range=data_range,
                                       include_background=include_background,
                                       background_masks=masks))
                      for strip_axes, axis_col, data_range, orientation in (
                          (top_axes, f"{method}_1", background.x_range, "horizontal"),
                          (right_axes, f"{method}_2", background.y_range, "vertical"))]
            # One scale for both strips, marked as on the parameter screens.
            bars = np.concatenate([bins[bins > 0] for _axes, _orientation, bins in strips])
            span = (float(bars.min()) * 0.8, float(bars.max()) * 1.2) if bars.size else None
            for strip_axes, orientation, bins in strips:
                draw_sum_length_hist(strip_axes, bins, groups, orientation=orientation,
                                     log=True, background_colors=colors, span=span)
            top_axes.set_title(title, loc="left", fontweight="bold", fontsize=12)
        else:
            axes.set_title(title, loc="left", fontweight="bold", fontsize=12)

        markers = group_markers(groups, rdna)
        sections = [(f"rDNA-miner: {rank_name(column)} (reads)", [
            Line2D([], [], marker=markers[index], linestyle="", color=group.color,
                   markersize=6, label=f"{group.label} ({group.count:,})")
            for index, group in enumerate(groups.groups)])]
        if SOURCE_COLUMN in rdna.columns and sources:
            sections.insert(0, ("rDNA classified with:", [
                Line2D([], [], marker=marker, linestyle="", color="#4d4d4d",
                       markerfacecolor="white", markersize=6,
                       label=f"{name} ({int(of_source.sum()):,})")
                for name, marker, _area, of_source in sources]))
        if background.regions:
            # Squares, not dots: the map underneath is a different kind of
            # thing from the reads plotted on top of it.
            sections.append(("Tiara: class_combined (reads)", [
                Line2D([], [], marker="s", linestyle="", color=region.color, markersize=8,
                       label=f"{region.label} ({region.count:,})")
                for region in sorted(background.regions, key=lambda r: -r.count)]))
        # The axes edge is LEGEND_GAP pixels to the left of the legends, plus the
        # width of the right-hand histogram strip when there is one.
        legend_w = _draw_legends(axes, canvas.get_renderer(), sections,
                                 left=PLOT_W + strip + LEGEND_GAP, top=PLOT_H + strip)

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
        if background.gc_field:
            # Bottom right, below the legend.
            left = MARGIN_LEFT + PLOT_W + strip + LEGEND_GAP + 16
            bar = figure.add_axes((left / width, (MARGIN_BOTTOM + 34) / height,
                                   230 / width, 16 / height))
            ramp = LinearSegmentedColormap.from_list("gc", GC_GREYS)
            bar.imshow(np.linspace(0, 1, 256)[None], cmap=ramp, aspect="auto",
                       extent=(*GC_RANGE, 0, 1))
            bar.set_yticks([])
            low, high = GC_RANGE
            middle = (low + high) / 2
            bar.set_xticks([low, middle, high], [f"≤{low:.0f}", f"{middle:.0f}", f"≥{high:.0f}"])
            bar.tick_params(labelsize=8, length=2.5)
            bar.set_title("shading: mean GC (%)\nof nearby reads", loc="left", fontsize=10)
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
# With a shared scale the strips carry decade marks and need the room.
PANEL_HIST_SCALED_PX = 46


def panel_hist_span(df: pd.DataFrame, method: str, groups: HighlightGroups, size: int,
                    tiara: bool = False) -> tuple[float, float]:
    """Smallest and largest bar of one panel's histograms, all reads.

    Combined over a grid's panels this gives the scale they can share."""
    frame = df.dropna(subset=[f"{method}_1", f"{method}_2"])
    bars = [bins[bins > 0] for _axis, bins, _colors in _panel_strips(
        frame, method, groups, size, "all", tiara and TIARA_COLUMN in frame.columns)]
    bars = np.concatenate(bars)
    return (float(bars.min()), float(bars.max())) if bars.size else (np.inf, 0.0)


def _panel_strips(frame, method, groups, size, histograms, use_tiara):
    """(orientation, bins, background colours) of a panel's two histograms."""
    from kmer_ord.vis.embedding_plots import PARAM_SCREEN_RANGE_PAD_PX, _padded_data_range
    from kmer_ord.vis.highlight_hist import sum_length_bins

    include_background = histograms == "all"
    masks = tiara_region_masks(frame) if use_tiara and include_background else None
    colors = [color for _label, _mask, color in masks] if masks else None
    for axis_col, orientation in ((f"{method}_1", "horizontal"), (f"{method}_2", "vertical")):
        value_range = _padded_data_range(frame[axis_col], size, PARAM_SCREEN_RANGE_PAD_PX)
        yield orientation, sum_length_bins(
            frame, axis_col, groups, n_bins=PANEL_HIST_BINS, value_range=value_range,
            include_background=include_background, background_masks=masks), colors


def render_highlight_panel(df: pd.DataFrame, method: str, groups: HighlightGroups,
                           size: int, histograms: str | None = None,
                           tiara: bool = False,
                           hist_span: tuple[float, float] | None = None,
                           gc_field: bool = False) -> "Image.Image":
    """One parameter-screen cell in the highlight style, as a PIL image.

    No axes, labels or legend: the grid draws those once around the panels.
    Reads without an rDNA label become the faint background; the rDNA reads are
    drawn over them in the colours the single-embedding plots use, so a reader
    can match the two.

    histograms, as in save_highlight_plot, adds a bare sum-length histogram on
    each axis within the same panel size. With tiara the faint background is
    painted by Tiara's classes instead of one grey, as in the single plots;
    the panel is too small for the region names, which the grid's legend
    carries instead. hist_span puts the histograms on a fixed log scale with
    decade marks; the grid prints the labels at its edge. gc_field shades
    the space around the reads by their GC, as in the single plots.
    """
    from PIL import Image

    from kmer_ord.vis.highlight_hist import (
        check_variant,
        draw_sum_length_hist,
        require_length,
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
    strip_px = PANEL_HIST_PX if hist_span is None else PANEL_HIST_SCALED_PX
    share = strip_px / size if histograms else 0.0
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
    sources = source_markers(rdna)
    position = rdna["sequence_id"].map(groups.key)
    for index in groups.draw_order:
        reads = rdna[position == index]
        if reads.empty:
            continue
        for _name, marker, area, of_source in sources:
            part = reads[of_source.loc[reads.index]]
            if not part.empty:
                axes.scatter(part[xcol], part[ycol], s=PANEL_POINT_PX ** 2 * area,
                             marker=marker, linewidths=0, alpha=POINT_ALPHA,
                             color=groups.groups[index].color)

    # Same padding rule as the standard panels, so the two grids line up.
    from kmer_ord.vis.embedding_plots import PARAM_SCREEN_RANGE_PAD_PX, _padded_data_range

    x_range = _padded_data_range(frame[xcol], size, PARAM_SCREEN_RANGE_PAD_PX)
    y_range = _padded_data_range(frame[ycol], size, PARAM_SCREEN_RANGE_PAD_PX)
    if gc_field:
        pixels = round(size * (1 - share))
        mean = ds.Canvas(plot_width=pixels, plot_height=pixels, x_range=x_range,
                         y_range=y_range).points(frame, xcol, ycol, ds.mean(GC_COLUMN)).values
        axes.imshow(paint_gc_field(np.ones((pixels, pixels, 3)), mean, **GC_PANEL),
                    origin="lower", interpolation="nearest", aspect="auto",
                    extent=(*x_range, *y_range), zorder=0)
    axes.set_xlim(x_range)
    axes.set_ylim(y_range)
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)

    if histograms:
        positions = {"horizontal": (0.0, 1 - share, 1 - share, share),
                     "vertical": (1 - share, 0.0, share, 1 - share)}
        for orientation, bins, colors in _panel_strips(
                frame, method, groups, size, histograms, use_tiara):
            strip_axes = figure.add_axes(positions[orientation])
            strip_axes.set_facecolor("white")
            draw_sum_length_hist(strip_axes, bins, groups, orientation=orientation,
                                 log=True, bare=True, background_colors=colors,
                                 span=hist_span)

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
