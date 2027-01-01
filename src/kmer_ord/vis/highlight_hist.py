"""Sum-length marginal histograms for the rDNA highlight plots.

The highlight plots show where the labelled reads sit; they do not show how
much sequence a cluster holds. BlobToolKit answers that on its blob plots with
a histogram along each axis, stacked by category, whose bars are the summed
span of the sequences in the bin rather than their number. The same idea here:
the span of a read is its `Length`, so a bar is a number of bases.

The groups are drawn overlaid rather than stacked: every bar starts at the
same floor, so a bar is that group's own summed length and a group behind a
shorter one is still readable through the alpha. Stacked bars hid both the
grey mass and each other.

Two variants. `all` draws every read, the unlabelled ones as a background
grey silhouette, so the labelled groups are seen against the whole sample.
`rdna` draws only the rDNA reads, so the small labelled fraction fills the
axis. Which reads are in the plot is the only difference; the binning,
colours and order are shared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kmer_ord.vis.categorical_palettes import HIGHLIGHT_BACKGROUND
from kmer_ord.vis.highlight_plots import HighlightGroups

LENGTH_COLUMN = "Length"
VARIANTS = ("all", "rdna")

# The background column is appended after the groups, so a group's index is
# the same with and without it; the drawing order puts it underneath.
BACKGROUND_ROW = -1

AXIS_LABEL = "sum read length (bases, log)"

# The coloured bars are drawn over the grey silhouette of the unlabelled
# reads and over each other. At full opacity the front bar hides whatever it
# covers; transparency lets the grey and the group behind show through while
# the hue stays identifiable. 0.6 was chosen by eye on a real figure: 0.8 is
# hard to tell from opaque, 0.5 washes the smaller groups out of the legend.
# The silhouette itself stays opaque, since it is the thing shown through.
GROUP_ALPHA = 0.6

# Tiara's background regions: a shade more transparent than the groups, so
# the bright rDNA bars still come first.
REGION_ALPHA = 0.5

# The fill alone leaves an overlap ambiguous: two translucent blocks blend into
# a third colour and neither outline is visible. Each group's shape is
# therefore also traced along the tops of its bars, in its own colour at full
# opacity, so the boundary of every group can be followed through the blend.
# The silhouette gets no trace: it is context, not a group.
OUTLINE_ALPHA = 1.0
OUTLINE_WIDTH = 1.0
PANEL_OUTLINE_WIDTH = 0.6


# Named decades of a base count; the decades between them get a bare tick.
NAMED_DECADES = {0: "1 b", 3: "1 kb", 6: "1 Mb", 9: "1 Gb", 12: "1 Tb"}


def decade_ticks(span: tuple[float, float]) -> list[tuple[float, str]]:
    """(position, label) of every decade strictly inside a log span.

    position is the fraction of the axis, 0 at its floor. The label is empty
    for the decades between the named ones, which are too dense to print."""
    low, high = np.log10(span[0]), np.log10(span[1])
    return [((decade - low) / (high - low), NAMED_DECADES.get(decade, ""))
            for decade in range(int(np.ceil(low)), int(np.floor(high)) + 1)
            if low < decade < high]


def check_variant(histograms: str | None) -> None:
    if histograms is not None and histograms not in VARIANTS:
        raise ValueError(
            f"histograms must be None or one of {VARIANTS}, not {histograms!r}")


def require_length(frame: pd.DataFrame) -> None:
    if LENGTH_COLUMN not in frame.columns:
        raise KeyError(
            f"{LENGTH_COLUMN!r} is needed for a sum-length histogram; "
            f"the frame has {list(frame.columns)[:8]}...")


def sum_length_bins(frame: pd.DataFrame, axis_col: str, groups: HighlightGroups,
                    n_bins: int, value_range: tuple[float, float],
                    include_background: bool,
                    background_masks: list | None = None) -> np.ndarray:
    """Summed `Length` per bin and group, shaped (n_bins, n_columns).

    Columns are the highlight groups in legend order; with
    include_background a final column holds every read that carries no rDNA
    label at all; with background_masks — Tiara's regions, largest first, as
    (label, mask, colour) — that one column becomes one per region, so the
    silhouette under the groups is the same map the scatter is drawn on. value_range is the range the scatter is drawn over, so a bar
    sits above the points it counts. Reads outside it are dropped, and the
    last bin includes its right edge, as `numpy.histogram` does.
    """
    require_length(frame)
    n_groups = len(groups.groups)
    n_background = 0
    if include_background:
        n_background = len(background_masks) if background_masks else 1
    columns = n_groups + n_background
    bins = np.zeros((n_bins, columns), dtype=float)

    position = frame["sequence_id"].map(groups.key)
    is_rdna = position.notna()
    usable = frame[axis_col].notna() & frame[LENGTH_COLUMN].notna()

    def fill(column: int, rows: pd.Series) -> None:
        if not rows.any():
            return
        counts, _ = np.histogram(frame.loc[rows, axis_col].to_numpy(dtype=float),
                                 bins=n_bins, range=value_range,
                                 weights=frame.loc[rows, LENGTH_COLUMN].to_numpy(dtype=float))
        bins[:, column] = counts

    for index in range(n_groups):
        fill(index, usable & is_rdna & (position == index))
    if include_background and background_masks:
        for offset, (_label, mask, _color) in enumerate(background_masks):
            fill(n_groups + offset, usable & ~is_rdna & mask.to_numpy())
    elif include_background:
        fill(n_groups, usable & ~is_rdna)
    return bins


def _colors(groups: HighlightGroups, columns: int,
            background_colors: list[str] | None = None) -> list[str]:
    colors = [group.color for group in groups.groups]
    missing = columns - len(colors)
    if missing > 0:
        colors += (background_colors or [HIGHLIGHT_BACKGROUND] * missing)[:missing]
    return colors


def draw_sum_length_hist(axes, bins: np.ndarray, groups: HighlightGroups,
                         orientation: str, log: bool, bare: bool = False,
                         background_colors: list[str] | None = None,
                         span: tuple[float, float] | None = None) -> None:
    """Stacked bars of summed length along one axis of a highlight plot.

    orientation is "horizontal" for the strip above the plot (bars rise) and
    "vertical" for the strip beside it (bars run right). With log the value
    axis is logarithmic, floored just under the smallest non-zero bar. bare
    drops the ticks, labels and spines, for a parameter-screen panel.

    Every bar starts at the same floor: the groups are overlaid, not stacked,
    and each carries GROUP_ALPHA, so the silhouette behind them and a group
    behind its neighbour both stay visible. A bar is one group's own summed
    length.

    Over each fill, the group's shape is traced in the same colour at full
    opacity, dropping to the floor in the bins it does not occupy. Where two
    fills blend, the traces are what still separate them.

    The unlabelled reads are drawn as a silhouette behind the groups rather
    than as the base of a stack. They outweigh the labelled reads by three
    orders of magnitude here, and on a log axis a small stack sitting on a
    large one is an invisible sliver; drawn behind, the grey still gives the
    scale of the sample and the coloured groups stay legible.

    The largest group is drawn first, so the rare ones end up in front.

    span fixes the value axis, so that several panels can share one scale; its
    low end must be below every non-zero bar. A strip with a span also gets
    decade marks: a line across it at each named decade, a short tick at the
    others. They are labelled 1 kb, 1 Mb, ... here unless the strip is bare.
    """
    n_bins, columns = bins.shape
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]
    colors = _colors(groups, columns, background_colors)
    n_background = columns - len(groups.groups)

    positive = bins[bins > 0]
    floor = float(positive.min()) * 0.5 if positive.size else 1.0
    if span is not None:
        floor = span[0]

    def draw(values: np.ndarray, base: np.ndarray, color: str,
             alpha: float = GROUP_ALPHA) -> np.ndarray:
        if not values.any():
            return base
        # Bars start at the floor and end at their value, not at floor + value,
        # which on a log axis overstates the short ones.
        values = np.where(values > 0, values - floor, 0.0)
        if orientation == "horizontal":
            axes.bar(centres, values, width=width, bottom=base,
                     color=color, alpha=alpha, linewidth=0, align="center")
        else:
            axes.barh(centres, values, height=width, left=base,
                      color=color, alpha=alpha, linewidth=0, align="center")
        return base + values

    line_width = PANEL_OUTLINE_WIDTH if bare else OUTLINE_WIDTH

    def trace(values: np.ndarray, color: str) -> None:
        """The outline of one group's shape: up from the floor, across the bar
        tops, back down to the floor, once per run of occupied bins.

        Runs are separated by NaN rather than joined along the floor. A line
        that ran along the floor between runs would stack up with every other
        group into a solid bar at the axis, which is exactly the confusion
        these traces are meant to remove.
        """
        if not values.any():
            return
        along: list[float] = []
        across: list[float] = []
        index = 0
        while index < n_bins:
            if values[index] <= 0:
                index += 1
                continue
            end = index
            while end + 1 < n_bins and values[end + 1] > 0:
                end += 1
            if along:                       # break from the previous run
                along.append(np.nan)
                across.append(np.nan)
            along.append(edges[index])
            across.append(floor)
            for position in range(index, end + 1):
                top = values[position]
                along.extend((edges[position], edges[position + 1]))
                across.extend((top, top))
            along.append(edges[end + 1])
            across.append(floor)
            index = end + 1
        first, second = (along, across) if orientation == "horizontal" \
            else (across, along)
        axes.plot(first, second, color=color, alpha=OUTLINE_ALPHA,
                  linewidth=line_width, solid_joinstyle="miter",
                  solid_capstyle="butt", zorder=3)

    # A log axis cannot start at zero, so every bar starts at the floor.
    start = np.full(n_bins, floor, dtype=float)
    base = start
    # The background columns are the map under the groups. One opaque grey
    # silhouette is drawn as-is; Tiara's regions overlap each other, so they
    # take the same treatment as the groups — translucent fill, own-colour
    # trace — and a region hidden behind a taller one can still be followed.
    for offset in range(n_background):
        column = len(groups.groups) + offset
        alpha = 1.0 if n_background == 1 else REGION_ALPHA
        base = np.maximum(base, draw(bins[:, column], start, colors[column], alpha=alpha))
    if n_background > 1:
        for offset in range(n_background):
            column = len(groups.groups) + offset
            trace(bins[:, column], colors[column])
    for index in groups.draw_order:
        base = np.maximum(base, draw(bins[:, index], start, colors[index]))
    # Traced after every fill, so no later fill washes a trace out.
    for index in groups.draw_order:
        trace(bins[:, index], colors[index])

    if span is None:
        span = (floor, max(float(base.max()), floor * 10))
        marks = []
    else:
        marks = decade_ticks(span) if log else []
    if orientation == "horizontal":
        axes.set_xlim(0.0, 1.0)
        if log:
            axes.set_yscale("log")
        axes.set_ylim(*span)
    else:
        axes.set_ylim(0.0, 1.0)
        if log:
            axes.set_xscale("log")
        axes.set_xlim(*span)

    line = axes.axhline if orientation == "horizontal" else axes.axvline
    marks = [(span[0] * (span[1] / span[0]) ** fraction, label) for fraction, label in marks]
    for value, label in marks:
        if label or bare:
            line(value, 0.0, 1.0 if label else 0.03, color="#333333",
                 alpha=0.55 if label else 0.9, linewidth=0.4, zorder=4)

    if bare:
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_visible(False)
    else:
        from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        value_axis = axes.yaxis if orientation == "horizontal" else axes.xaxis
        if marks:
            value_axis.set_major_locator(FixedLocator([v for v, label in marks if label]))
            value_axis.set_major_formatter(FixedFormatter([label for _v, label in marks if label]))
            value_axis.set_minor_locator(FixedLocator([v for v, label in marks if not label]))
            value_axis.set_minor_formatter(NullFormatter())
            # "1 Mb" is wider than a power of ten; this keeps it in the margin.
            value_axis.set_tick_params(which="major", length=2.5, pad=1)
        elif log:
            # Three decade labels at most: the strip is narrow and the numbers
            # run into the plot's own axis labels when there are more.
            value_axis.set_major_locator(LogLocator(base=10, numticks=3))
            value_axis.set_minor_formatter(NullFormatter())
        # Only the decade ticks: an axis label here would sit in the figure's
        # margin, where it is clipped. The title carries the unit instead.
        if orientation == "horizontal":
            axes.set_xticks([])
            axes.tick_params(axis="y", labelsize=7)
        else:
            axes.set_yticks([])
            axes.tick_params(axis="x", labelsize=7, labelrotation=90)
