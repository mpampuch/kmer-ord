"""Figures that set Tiara's class_combined beside the rDNA labels, GC and length.

The combined highlight plots paint every class on one map. These take the
classes apart: one panel per class, a table of how the two annotations agree,
and the composition behind them. All are magnitudes, so one blue ramp serves
every figure and no panel depends on telling pale tints apart.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.figure import Figure

from kmer_ord.utils.logging_utils import info
from kmer_ord.vis.categorical_palettes import (
    TIARA_COLUMN,
    TIARA_MISSING_LABEL,
    TIARA_REGIONS,
    TIARA_UNKNOWN_LABEL,
)
from kmer_ord.vis.highlight_hist import LENGTH_COLUMN
from kmer_ord.vis.highlight_plots import (
    _METHOD_NAMES,
    GC_COLUMN,
    rank_name,
    rdna_columns,
    tiara_region_masks,
)

INK, MUTED, GREY, BLUE = "#191919", "#666666", "#dddddd", "#256abf"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
CLASSES = [*(label for label, _names, _color in TIARA_REGIONS),
           TIARA_UNKNOWN_LABEL, TIARA_MISSING_LABEL]
PX = 600          # side of a map panel, in pixels
MAX_ROWS = 40     # rDNA groups in the agreement table, largest first
STYLE = {"font.family": "sans-serif", "font.size": 10, "text.color": INK,
         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
         "axes.titlesize": 10.5, "axes.grid": False}


def _save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    info(f"Saved : {path}")


def with_class(frame: pd.DataFrame) -> pd.DataFrame:
    """frame with a `cls` column: the region every read belongs to."""
    cls = pd.Series(TIARA_MISSING_LABEL, index=frame.index, dtype=object)
    for label, mask, _color in tiara_region_masks(frame):
        cls[mask] = label
    return frame.assign(cls=cls)


def _in_view(v):
    """Reads inside the plotted range. A few far outliers can squash the rest
    of the map into a corner; when they would, they are left out (and counted
    in the title) instead."""
    v = np.asarray(v, float)
    lo, hi = np.percentile(v, [0.05, 99.95])
    pad = 0.05 * (hi - lo)
    if np.ptp(v) <= 1.5 * (hi - lo):
        return np.ones(len(v), bool)
    return (v >= lo - pad) & (v <= hi + pad)


def _pixels(x, y):
    """Integer pixel of every read on a PX square."""
    def scale(v):
        v = np.asarray(v, float)
        return ((v - v.min()) / (np.ptp(v) or 1.0) * (PX - 9) + 4).astype(int)
    return scale(y) * PX + scale(x)


def _grow(mask, r):
    """Thicken marks so sparse reads stay visible."""
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(mask, (dy, dx), (0, 1))
    return out


def _bare(ax):
    ax.set(xticks=[], yticks=[])


def plot_tiara_rdna_agreement(f, rank_column, out_path):
    """Reads of each rDNA group (rows) by Tiara class (columns).

    Shaded by the share of the row, so small groups can be read too."""
    hits = f[f[rdna_columns(f.columns)].notna().any(axis=1)]
    if hits.empty:
        return
    row = hits[rank_column].fillna(f"no {rank_name(rank_column)}").astype(str)
    # Organelle rDNA is expected to sit in a different Tiara class, so the
    # domain and the origin are part of the row when they are known.
    extra = [hits[col].fillna("unknown").astype(str)
             for col in ("rdna_domain", "rdna_origin")
             if col in hits and col != rank_column]
    if extra:
        row = row + "  (" + (extra[0] if len(extra) == 1 else extra[0] + ", " + extra[1]) + ")"
    table = pd.crosstab(row, hits["cls"])
    table = table.loc[table.sum(1).sort_values(ascending=False).index[:MAX_ROWS],
                      [c for c in CLASSES if c in table]]
    share = table.div(table.sum(1), axis=0)
    fig = Figure(figsize=(1.15 * table.shape[1] + 1, 0.36 * len(table) + 0.8))
    ax = fig.subplots()
    edges = [np.arange(k + 1) - .5 for k in table.shape[::-1]]
    image = ax.pcolormesh(*edges, np.ma.masked_equal(share.values, 0), cmap=BLUES,
                          vmin=0, vmax=1, edgecolor="white", linewidth=2)
    ax.invert_yaxis()
    for (i, j), n in np.ndenumerate(table.values):
        if n:
            ax.text(j, i, f"{n:,}", ha="center", va="center",
                    color="white" if share.values[i, j] > 0.5 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(len(table)), [f"{k}   n={n:,}" for k, n in table.sum(1).items()])
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, pad=0.02, label="share of the row's reads",
                 format=lambda v, _: f"{v:.0%}").outline.set_visible(False)
    # Left-aligned with the row labels, which reach far outside the axes.
    FigureCanvasAgg(fig).draw()
    left = ax.get_tightbbox().x0 / fig.bbox.width
    fig.text(left, 1.06, f"rDNA-miner {rank_name(rank_column)} (rows) against Tiara "
             "class_combined (columns), reads", fontsize=12, fontweight="bold", va="bottom")
    _save(fig, out_path)


def plot_gc_length_by_class(f, out_path):
    """GC against read length, a panel per Tiara class on shared axes."""
    f = f.dropna(subset=[LENGTH_COLUMN, GC_COLUMN])
    if f.empty:
        return
    fig = Figure(figsize=(12, 6), layout="constrained")
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    kb = f[LENGTH_COLUMN] / 1000
    bins = [np.linspace(0, max(np.ceil(kb.quantile(.9995)), 1), 90), np.linspace(0, 100, 101)]
    hists = {c: np.histogram2d(kb[f.cls == c], f[GC_COLUMN][f.cls == c], bins)[0] for c in CLASSES}
    norm = LogNorm(1, max(10, *(h.max() for h in hists.values())))
    for ax, c in zip(axes.flat, CLASSES):
        h = hists[c]
        mesh = ax.pcolormesh(*bins, np.where(h > 0, h, np.nan).T, cmap=BLUES, norm=norm,
                             rasterized=True)
        sel = f[GC_COLUMN][f.cls == c]
        ax.set_title(f"{c}  ({len(sel):,})")
        if len(sel):
            ax.axhline(sel.median(), color=INK, lw=0.8, ls=(0, (4, 3)))
            ax.text(.98, .97, f"median GC {sel.median():.1f}%", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("read length (kb)", color=MUTED, fontsize=10)
    fig.supylabel("GC (%)", color=MUTED, fontsize=10)
    fig.colorbar(mesh, ax=axes, label="reads per bin (log)", shrink=.7).outline.set_visible(False)
    fig.suptitle("GC against read length by Tiara class_combined",
                 x=0.01, ha="left", fontweight="bold")
    _save(fig, out_path)


def _class_panels(m, px, name, hidden, out_path):
    everything = np.bincount(px, minlength=PX * PX).reshape(PX, PX) > 0
    fig = Figure(figsize=(13, 7), layout="constrained")
    axes = fig.subplots(2, 4)
    for ax, c in zip(axes.flat, CLASSES):
        sel = (m.cls == c).values
        on = np.bincount(px[sel], minlength=PX * PX).reshape(PX, PX) > 0
        image = np.ones((PX, PX, 3))
        image[everything] = to_rgb(GREY)
        image[_grow(on, 1 if sel.sum() > 3000 else 2)] = to_rgb(BLUE)
        ax.imshow(image, origin="lower", interpolation="none")
        ax.set_title(f"{c}  ({sel.sum():,}, {sel.mean():.2%})")
        _bare(ax)
    fig.suptitle(f"{name}: reads of each Tiara class_combined value (blue) "
                 f"over all reads (grey){hidden}", x=0.01, ha="left", fontweight="bold")
    _save(fig, out_path)


def _gc_and_length(m, px, name, hidden, out_path):
    n = np.bincount(px, minlength=PX * PX)
    fig = Figure(figsize=(13, 6), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, v, label in ((axes[0], m[GC_COLUMN], "mean GC (%)"),
                         (axes[1], m[LENGTH_COLUMN] / 1000, "mean read length (kb)")):
        with np.errstate(invalid="ignore"):
            mean = (np.bincount(px, v, PX * PX) / n).reshape(PX, PX)
        lo, hi = np.nanpercentile(mean, [1, 99])
        image = ax.imshow(mean, origin="lower", cmap=BLUES, vmin=lo, vmax=hi,
                          interpolation="none")
        ax.set_title(label)
        _bare(ax)
        fig.colorbar(image, ax=ax, shrink=.8, extend="both").outline.set_visible(False)
    fig.suptitle(f"{name}: GC and read length, mean of the reads in each pixel "
                 f"(colour range: 1st to 99th percentile){hidden}", x=0.01, ha="left", fontweight="bold")
    _save(fig, out_path)


def plot_tiara_summary(features: pd.DataFrame, output_root: Path) -> None:
    """The figures that need no embedding. Each is skipped without its columns."""
    f = with_class(features.reset_index(drop=True))
    ranks = rdna_columns(f.columns)
    with rc_context(STYLE):
        if ranks:
            rank = "rdna_order" if "rdna_order" in ranks else ranks[0]
            plot_tiara_rdna_agreement(f, rank, Path(output_root) / f"tiara_vs_{rank}.png")
        if {GC_COLUMN, LENGTH_COLUMN} <= set(f.columns):
            plot_gc_length_by_class(f, Path(output_root) / "gc_length_by_tiara_class.png")


def plot_tiara_maps(merged: pd.DataFrame, method: str, method_dir: Path) -> None:
    """A map per Tiara class, and the map coloured by GC and by read length."""
    xcol, ycol = f"{method}_1", f"{method}_2"
    m = with_class(merged.dropna(subset=[xcol, ycol]).reset_index(drop=True))
    if m.empty:
        return
    keep = _in_view(m[xcol]) & _in_view(m[ycol])
    hidden = f"; {(~keep).sum():,} outlying reads not shown" if not keep.all() else ""
    m = m[keep]
    px = _pixels(m[xcol], m[ycol])
    name = _METHOD_NAMES.get(method, method)
    with rc_context(STYLE):
        _class_panels(m, px, name, hidden, Path(method_dir) / f"{method}_tiara_class_panels.png")
        if {GC_COLUMN, LENGTH_COLUMN} <= set(m.columns):
            known = m[[GC_COLUMN, LENGTH_COLUMN]].notna().all(axis=1).to_numpy()
            if known.any():
                _gc_and_length(m[known], px[known], name, hidden,
                               Path(method_dir) / f"{method}_gc_and_length.png")
