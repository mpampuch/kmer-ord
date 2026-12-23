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

from kmer_ord.vis.categorical_palettes import (
    HIGHLIGHT_BACKGROUND,
    HIGHLIGHT_OTHER,
    HIGHLIGHT_PALETTE,
    HIGHLIGHT_UNRANKED,
)

RDNA_PREFIX = "rdna_"

# The background is one image pixel per bin, so the axes have exactly this size.
PLOT_W, PLOT_H = 1200, 960
MARGIN_LEFT, MARGIN_BOTTOM, MARGIN_TOP, MARGIN_RIGHT = 50, 50, 60, 24
LEGEND_GAP = 16
DPI = 170
POINT_AREA = 9          # points squared: about 7 px across at DPI
POINT_ALPHA = 0.8
RANGE_PAD_PX = 12       # keeps a coloured point on the edge inside the axes

_METHOD_NAMES = {"pacmap": "PaCMAP", "localmap": "LocalMAP", "umap": "UMAP",
                 "tsne": "t-SNE", "trimap": "TriMap", "pca": "PCA"}


@dataclass(frozen=True)
class HighlightGroup:
    label: str
    count: int
    color: str


@dataclass(frozen=True)
class HighlightGroups:
    """groups are in legend order. key holds each read's position in groups,
    or NA for a read without rDNA, and is indexed by sequence_id."""
    groups: tuple[HighlightGroup, ...]
    key: pd.Series


def rdna_columns(columns) -> list[str]:
    return [column for column in columns if column.startswith(RDNA_PREFIX)]


def display_name(raw: str) -> str:
    """PR2 marks a rank it cannot name with the parent name plus _X, _XX, ..."""
    return re.sub(r"_X+(?=$|:)", " (unclassified)", raw)


def _labels(series: pd.Series) -> pd.Series:
    text = series.astype(object).where(series.notna(), None)
    return text.map(lambda value: str(value) if value is not None and str(value).strip() else None)


def highlight_groups(features_df: pd.DataFrame, column: str) -> HighlightGroups | None:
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

    top, rest = ordered[:len(HIGHLIGHT_PALETTE)], ordered[len(HIGHLIGHT_PALETTE):]
    groups = [HighlightGroup(shown[name], int(counts[name]), color)
              for name, color in zip(top, HIGHLIGHT_PALETTE)]
    position = {name: index for index, name in enumerate(top)}
    if rest:
        position.update({name: len(groups) for name in rest})
        label = shown[rest[0]] if len(rest) == 1 else f"other ({len(rest)} groups)"
        groups.append(HighlightGroup(label, int(counts[rest].sum()), HIGHLIGHT_OTHER))
    key = labels.map(position).astype("Int64")

    has_rdna = pd.Series(False, index=features_df.index)
    for other in rdna_columns(features_df.columns):
        has_rdna |= _labels(features_df[other]).notna()
    unranked = has_rdna & labels.isna()
    if unranked.any():
        key[unranked] = len(groups)
        rank = column.removeprefix(RDNA_PREFIX).replace("_", " ")
        groups.append(HighlightGroup(f"no {rank}", int(unranked.sum()), HIGHLIGHT_UNRANKED))

    key.index = features_df["sequence_id"]
    return HighlightGroups(tuple(groups), key)


@dataclass(frozen=True)
class Background:
    image: np.ndarray
    x_range: tuple[float, float]
    y_range: tuple[float, float]


def render_background(df: pd.DataFrame, xcol: str, ycol: str) -> Background:
    """Every read as one faint pixel. Drawn once per method and used for all columns."""
    from kmer_ord.vis.embedding_plots import _padded_data_range

    x_range = _padded_data_range(df[xcol], PLOT_W, RANGE_PAD_PX)
    y_range = _padded_data_range(df[ycol], PLOT_H, RANGE_PAD_PX)
    canvas = ds.Canvas(plot_width=PLOT_W, plot_height=PLOT_H, x_range=x_range, y_range=y_range)
    filled = canvas.points(df, xcol, ycol, ds.count()).values > 0
    image = np.ones((PLOT_H, PLOT_W, 3))
    image[filled] = to_rgb(HIGHLIGHT_BACKGROUND)
    return Background(image, x_range, y_range)


def save_highlight_plot(df: pd.DataFrame, method: str, column: str, groups: HighlightGroups,
                        background: Background, out_path: Path) -> None:
    """Draw the rDNA reads over the background and write a PNG.

    A Figure without pyplot, so nothing here changes the style of other plots.
    """
    style = {"font.family": "sans-serif", "font.size": 11, "text.color": "#191919",
             "axes.edgecolor": "#bbbbbb", "axes.labelcolor": "#666666", "axes.linewidth": 0.8,
             "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False}
    with rc_context(style):
        height = MARGIN_BOTTOM + PLOT_H + MARGIN_TOP
        figure = Figure(figsize=(1, 1), dpi=DPI, facecolor="white")
        canvas = FigureCanvasAgg(figure)
        axes = figure.add_axes((0, 0, 1, 1))

        axes.imshow(background.image, origin="lower", interpolation="nearest", aspect="auto",
                    extent=(*background.x_range, *background.y_range), zorder=0)
        position = df["sequence_id"].map(groups.key)
        # Legend order is largest first, so the rarest named group is drawn last.
        # The greys carry the least information and go underneath.
        greys = [i for i, group in enumerate(groups.groups)
                 if group.color in (HIGHLIGHT_OTHER, HIGHLIGHT_UNRANKED)]
        named = [i for i in range(len(groups.groups)) if i not in greys]
        for index in (*reversed(greys), *named):
            reads = df[(position == index).fillna(False).to_numpy(dtype=bool)]
            axes.scatter(reads[f"{method}_1"], reads[f"{method}_2"], s=POINT_AREA, linewidths=0,
                         alpha=POINT_ALPHA, color=groups.groups[index].color)
        axes.set_xlim(background.x_range)
        axes.set_ylim(background.y_range)
        axes.set_xticks([])
        axes.set_yticks([])
        name = _METHOD_NAMES.get(method, method)
        axes.set_xlabel(f"{name} 1")
        axes.set_ylabel(f"{name} 2")
        rank = column.removeprefix(RDNA_PREFIX).replace("_", " ")
        axes.set_title(f"rDNA reads by {rank}", loc="left", fontweight="bold", fontsize=12)

        handles = [Line2D([], [], marker="o", linestyle="", color=group.color, markersize=6,
                          label=f"{group.label} ({group.count:,})") for group in groups.groups]
        # The axes edge is LEGEND_GAP pixels to the left of the legend.
        legend = axes.legend(handles=handles, loc="upper left", frameon=False, borderpad=0,
                             borderaxespad=0, handletextpad=0.3, fontsize=10,
                             bbox_to_anchor=(1 + LEGEND_GAP / PLOT_W, 1))
        legend_w = legend.get_window_extent(canvas.get_renderer()).width

        width = int(np.ceil(MARGIN_LEFT + PLOT_W + LEGEND_GAP + legend_w + MARGIN_RIGHT))
        figure.set_size_inches(width / DPI, height / DPI)
        axes.set_position((MARGIN_LEFT / width, MARGIN_BOTTOM / height,
                           PLOT_W / width, PLOT_H / height))
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.print_png(str(out_path))
