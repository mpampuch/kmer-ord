# src/kmer_ord/vis/embedding_plots.py

from pathlib import Path
import csv
import re
import shutil
import sqlite3
import pandas as pd
import numpy as np

import datashader as ds
import datashader.transfer_functions as tf
from datashader.utils import export_image
from colorcet import fire, CET_L17
from PIL import Image, ImageColor, ImageDraw, ImageFont

from kmer_ord.utils.logging_utils import section, info, warn
from kmer_ord.vis.categorical_palettes import (
    DEFAULT_CATEGORICAL_PALETTE,
    NA_COLOR,
    NA_LABEL,
    TIARA_COLUMN,
    categorical_hex_colors,
)
from kmer_ord.vis.highlight_hist import LENGTH_COLUMN
from kmer_ord.vis.highlight_plots import (
    GC_COLUMN,
    GC_GREYS,
    GC_RANGE,
    SOURCE_COLUMN,
    group_markers,
    highlight_groups,
    panel_hist_span,
    panel_legend_key,
    rank_name,
    rdna_columns,
    render_background,
    render_highlight_panel,
    save_highlight_plot,
    source_markers,
    tiara_region_masks,
)

# Internal identifier columns (one unique value per sequence) that must never
# be treated as plottable features — colouring an embedding by them is
# meaningless, and datashader's ds.by() allocates a
# (height, width, n_categories) uint32 array, so ~880k sequence_ids at
# 400x400 means a ~526 GiB allocation (MemoryError).
IGNORE_FEATURES = {"sequence_id", "header"}

# Missing feature values stay visible (grey) instead of being dropped, so a
# panel's coordinate range is the full embedding. NA_LABEL and NA_COLOR live
# in categorical_palettes so the parameter-screen colour key uses the same grey.

# Hard cap on the ds.by() aggregation array size for a single categorical
# plot. 1 GiB allows ~1,600 categories at 400x400 — already far beyond a
# few-hundred-colour qualitative palette, so anything skipped here would have
# been an unreadable plot anyway.
MAX_CATEGORICAL_AGG_BYTES = 2**30

# Same cell size and margins as render_param_screen_density_grid, so a
# feature grid lines up with the density grid from the same screen.
PARAM_SCREEN_PANEL_PX = 220
PARAM_SCREEN_PADDING = 6
PARAM_SCREEN_TITLE_H = 22
PARAM_SCREEN_COL_LABEL_H = 20
PARAM_SCREEN_ROW_LABEL_W = 95
# Pixels of data span kept empty inside each panel so a point on the far
# edge is not dropped and dynspread can paint past it. Pixels of sheet left
# after the last column and last row so that border is inside the PNG.
PARAM_SCREEN_RANGE_PAD_PX = 4
PARAM_SCREEN_EDGE_PAD = 8
PARAM_SCREEN_HIST_LABEL_H = 36  # under the grid, when the histograms share a scale
SCREEN_MANIFEST_NAME = "manifest.tsv"
SCREEN_MANIFEST_COLUMNS = (
    "filename",
    "axis1_name",
    "axis1_value",
    "axis2_name",
    "axis2_value",
)

# Suffixes written by _run_parameter_screen. Used only when a screen directory
# predates manifest.tsv. The method's directory name picks the pattern, so
# umap's `_n` and pacmap's `_n` are not ambiguous.
_SCREEN_FILENAME_SUFFIX = {
    "umap": re.compile(r"_n(?P<a1>\d+(?:\.\d+)?)(?:_min(?P<a2>\d+(?:\.\d+)?))?_\d+D\.tsv$"),
    "tsne": re.compile(r"_p(?P<a1>\d+(?:\.\d+)?)(?:_lr(?P<a2>\d+(?:\.\d+)?))?_\d+D\.tsv$"),
    "trimap": re.compile(
        r"_inliers(?P<a1>\d+(?:\.\d+)?)(?:_weighttemp(?P<a2>\d+(?:\.\d+)?))?_\d+D\.tsv$"
    ),
    "pacmap": re.compile(
        r"_n(?P<a1>\d+(?:\.\d+)?)(?:_FPratio(?P<a2>\d+(?:\.\d+)?))?_\d+D\.tsv$"
    ),
    "localmap": re.compile(
        r"_n(?P<a1>\d+(?:\.\d+)?)(?:_FPratio(?P<a2>\d+(?:\.\d+)?))?_\d+D\.tsv$"
    ),
}


def _plottable_feature_columns(features_df):
    """Split a features table into (categorical, continuous) column lists
    suitable for embedding plots, excluding internal identifier columns.
    Returns empty lists when the features table is absent (None)."""
    if features_df is None:
        return [], []
    categorical = [
        col for col in features_df.select_dtypes(include=["object", "category"]).columns
        if col not in IGNORE_FEATURES
    ]
    continuous = [
        col for col in features_df.select_dtypes(include=[np.number]).columns
        if col not in IGNORE_FEATURES
    ]
    return categorical, continuous


def _connect_spatialite(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)

    try:
        conn.execute("SELECT load_extension('mod_spatialite');")
    except sqlite3.OperationalError:
        # On macOS / conda sometimes name differs
        try:
            conn.execute("SELECT load_extension('mod_spatialite.so');")
        except Exception as e:
            raise RuntimeError(
                "SpatiaLite extension could not be loaded. "
                "Ensure mod_spatialite is installed."
            ) from e

    return conn


def _report_embedding_hyperparameters(db_path, methods, output_root) -> None:
    """Say which hyperparameters each plotted embedding used.

    Logs one line per embedding and writes embedding_hyperparameters.tsv
    beside the plots. An embedding made before kmer-ord kept records is
    listed as not recorded.
    """
    from kmer_ord.dr.params_record import full_params_text
    from kmer_ord.io.embedding_params import resolve_embedding_params, write_params_table
    from kmer_ord.io.screen_embeddings import resolve_screen_versions

    try:
        versions = resolve_screen_versions(db_path)
        records = resolve_embedding_params(db_path, screen_versions=versions)
    except Exception as exc:
        warn(f"Embedding hyperparameters could not be read ({type(exc).__name__}: {exc})")
        return
    screen_columns = set(versions)
    defaults = [method for method in methods if method not in screen_columns]
    for method in defaults:
        text = full_params_text(records.get(method)) or "hyperparameters not recorded"
        info(f"embedding {method}: {text}")
    ordered = defaults + sorted(versions, key=lambda key: versions[key].sort_key)
    out_path = write_params_table(records, ordered, Path(output_root) / "embedding_hyperparameters.tsv")
    info(f"Saved : {out_path}")


def plot_embeddings_from_db(db_path: Path, output_root: Path, mode: str = "all"):
    conn = _connect_spatialite(db_path)
    methods = _discover_geometry_methods(conn)
    if not methods:
        return

    _report_embedding_hyperparameters(db_path, methods, output_root)

    features_df = _load_features(conn)
    cluster_df = _load_clusters(conn)
    categorical_cols, continuous_cols = _plottable_feature_columns(features_df)

    # Store precomputed images per method/feature
    per_method_feature = {method: {"categorical": {}, "continuous": {}} for method in methods}

    # Global value range per continuous feature, computed once so every DR
    # method's panel — and the shared legend on a multi-method composite —
    # maps the same value to the same color.
    continuous_ranges = {}
    for col in continuous_cols:
        vals = features_df[col].dropna()
        if not vals.empty:
            continuous_ranges[col] = (float(vals.min()), float(vals.max()))

    # Readable rDNA plots, written beside the datashader ones. Groups come from
    # the features table once, so colours agree between methods.
    highlights = {}
    if mode in ("categorical", "all"):
        for col in rdna_columns(categorical_cols):
            groups = highlight_groups(features_df, col)
            if groups is None:
                info(f"No labels in {col}: highlight plot not written")
            else:
                highlights[col] = groups

    # With Tiara's classes in the table, the same plots on Tiara's map.
    has_tiara = (mode in ("categorical", "all") and features_df is not None
                 and _has_labels(features_df, TIARA_COLUMN))
    if has_tiara:
        from kmer_ord.vis.tiara_plots import plot_tiara_maps, plot_tiara_summary

        plot_tiara_summary(features_df, output_root)

    for method in methods:
        emb_df = _extract_method_coordinates(conn, method)
        if emb_df.empty:
            continue

        merged = _merge_tables(emb_df, features_df, cluster_df)
        xcol = f"{method}_1"
        ycol = f"{method}_2"
        method_dir = output_root / method
        method_dir.mkdir(parents=True, exist_ok=True)

        # Compute and save density plots
        if mode in ("density", "all"):
            _render_density(merged, xcol, ycol, method_dir, method)

        # Loop over categorical features
        if mode in ("categorical", "all"):
            for col in categorical_cols:
                img, color_key = _render_feature_to_image(merged, xcol, ycol, col, mode="categorical")
                if img is not None:
                    per_method_feature[method]["categorical"][col] = (img, color_key)
                    legend_img = _add_categorical_legend(img, color_key)
                    legend_img.save(str(method_dir / f"{method}_by_{col}.png"))

        if highlights:
            background = render_background(merged, xcol, ycol)
            for col, groups in highlights.items():
                stem = method_dir / f"{method}_by_{col}_highlight"
                save_highlight_plot(merged, method, col, groups, background,
                                    stem.with_suffix(".png"))
                # Sum-length marginals, when the reads carry a length. Written
                # beside the plain variant, never in place of it.
                if LENGTH_COLUMN in merged.columns:
                    for variant, suffix in (("all", "_hist"), ("rdna", "_hist_rdna")):
                        save_highlight_plot(
                            merged, method, col, groups, background,
                            stem.with_name(stem.name + suffix).with_suffix(".png"),
                            histograms=variant)

        if has_tiara:
            plot_tiara_maps(merged, method, method_dir)
        if has_tiara and highlights:
            _save_tiara_highlights(merged, method, highlights, method_dir)

        # Loop over continuous features
        if mode in ("continuous", "all"):
            for col in continuous_cols:
                img, value_range = _render_feature_to_image(
                    merged, xcol, ycol, col, mode="continuous",
                    value_range=continuous_ranges.get(col))
                if img is not None:
                    per_method_feature[method]["continuous"][col] = (img, value_range)
                    legend_img = _add_continuous_legend(img, value_range)
                    legend_img.save(str(method_dir / f"{method}_by_{col}.png"))

    # Build feature composites from cached images
    for col in categorical_cols:
        _render_feature_composite_from_cache(per_method_feature, col, output_root / "feature_composites", mode="categorical")

    for col in continuous_cols:
        _render_feature_composite_from_cache(per_method_feature, col, output_root / "feature_composites", mode="continuous")

    conn.close()




def _has_labels(features_df, column) -> bool:
    return column in features_df.columns and features_df[column].notna().any()


def _save_tiara_highlights(merged, method, highlights, method_dir):
    """The rDNA highlight plots on Tiara's map, plain and with the GC field.

    Written beside the grey-background plots. The sum-length histograms are
    included when the reads carry a length."""
    hist = "all" if LENGTH_COLUMN in merged.columns else None
    suffix = "_hist" if hist else ""
    xcol, ycol = f"{method}_1", f"{method}_2"
    backgrounds = {"tiara": render_background(merged, xcol, ycol, tiara=True)}
    if GC_COLUMN in merged.columns and merged[GC_COLUMN].notna().any():
        backgrounds["tiara_gc"] = render_background(merged, xcol, ycol, tiara=True,
                                                    gc_field=True)
    for col, groups in highlights.items():
        if col == SOURCE_COLUMN:      # the point shapes already say this
            continue
        for name, background in backgrounds.items():
            save_highlight_plot(
                merged, method, col, groups, background,
                method_dir / f"{method}_by_{col}_highlight_{name}{suffix}.png",
                histograms=hist)


def _discover_geometry_methods(conn):
    query = """
        SELECT f_geometry_column
        FROM geometry_columns
        WHERE f_table_name = 'coordinates';
    """

    df = pd.read_sql_query(query, conn)

    if df.empty:
        return []

    return df["f_geometry_column"].tolist()

def _extract_method_coordinates(conn, method):
    select_sql = f"""
        SELECT
            sequence_id,
            ST_X({method}) AS {method}_1,
            ST_Y({method}) AS {method}_2
        FROM coordinates;
    """
    df = pd.read_sql_query(select_sql, conn)
    return df.dropna(subset=[f"{method}_1", f"{method}_2"])


def _load_features(conn):
    try:
        return pd.read_sql_query("SELECT * FROM features;", conn)
    except Exception:
        return None


def _load_clusters(conn):
    try:
        return pd.read_sql_query("SELECT * FROM clusters;", conn)
    except Exception:
        return None


def _merge_tables(emb_df, features_df, cluster_df=None):
    df = emb_df.copy()
    if features_df is not None:
        df = df.merge(features_df, on="sequence_id", how="left") 
    if cluster_df is not None:
        df = df.merge(cluster_df, on="sequence_id", how="left")
    
    return df


# ============================================================

def _base_canvas(df, xcol, ycol, width=1200, height=1000):
    return ds.Canvas(
        plot_width=width,
        plot_height=height,
        x_range=(df[xcol].min(), df[xcol].max()),
        y_range=(df[ycol].min(), df[ycol].max()),
    )


def _render_density(df, xcol, ycol, outdir, method):
    info(f"plotting datashader density for method: {method}")

    cvs = _base_canvas(df, xcol, ycol)
    agg = cvs.points(df, xcol, ycol)
    img = tf.shade(agg, cmap=fire)
    img = tf.dynspread(img)

    export_image(img, filename=f"{method}_density", export_path=str(outdir))


def _padded_data_range(series, plot_px, pad_px=PARAM_SCREEN_RANGE_PAD_PX):
    """Expand a data extent so edge points and dynspread glyphs stay on the canvas.

    Datashader's bins are half-open, so a point exactly at the maximum is
    dropped, and dynspread clips any glyph that would paint past the array.
    On the exported image that clip is the right edge and the bottom edge.
    pad_px is the margin in pixels of the data span. A zero span has no
    pixels to scale, so it gets a fixed range instead and the canvas stays valid.
    """
    lo = float(series.min())
    hi = float(series.max())
    span = hi - lo
    if span == 0 or plot_px <= 0:
        return lo - 1.0, hi + 1.0
    pad = span * pad_px / plot_px
    return lo - pad, hi + pad


def _render_feature_to_image(
    df, xcol, ycol, feature_col, mode="categorical", width=400, height=400,
    value_range=None, color_key=None, background=None, range_pad_px=0,
):
    """
    Generate a datashader image for a single feature (categorical or continuous) for one DR method.
    Returns (datashader.Image, legend_info): for categorical mode legend_info is a color_key dict
    (category label -> hex color); for continuous mode it's the (vmin, vmax) span actually used.
    None whenever no image is produced.

    value_range : optional (vmin, vmax) to use for continuous shading instead of this panel's own
    local min/max. Pass the feature's global min/max (computed once, before looping over DR
    methods) so every method's panel maps the same value to the same color — a fixed per-panel
    span from local data would otherwise make identical colors mean different things in different
    panels, which is especially misleading once panels share one legend in a composite.

    color_key : optional category -> hex map. When set, it is used as-is instead of assigning
    the default glasbey palette from the categories present in this frame. Parameter-screen panels pass one key
    built from the whole feature column; rebuilding it here would give a label a new colour
    in any panel that happens to lack one of the categories.

    background : optional colour for empty bins, applied after dynspread. Parameter-screen
    panels pass "black", matching the density grid. Left unset, empty bins stay transparent
    so the standalone embedding plots are unchanged.

    range_pad_px : pixels of data span added on every side of the coordinate range.
    Zero keeps the exact data min and max, which is what the standalone plots use.
    """
    if mode == "categorical":
        # Keep every point with valid coordinates, regardless of whether it
        # has this feature — sequences lacking the feature (e.g. reads with
        # no rDNA hit) are shown in grey rather than dropped, so the canvas
        # range reflects the full embedding and colored points keep their
        # spatial context instead of being plotted on an otherwise-empty,
        # cropped-to-subset canvas.
        df_local = df[[xcol, ycol, feature_col]].dropna(subset=[xcol, ycol]).copy()
    else:
        df_local = df[[xcol, ycol, feature_col]].dropna().copy()
    if df_local.empty:
        return None, None

    if range_pad_px:
        x_range = _padded_data_range(df_local[xcol], width, range_pad_px)
        y_range = _padded_data_range(df_local[ycol], height, range_pad_px)
    else:
        x_range = (float(df_local[xcol].min()), float(df_local[xcol].max()))
        y_range = (float(df_local[ycol].min()), float(df_local[ycol].max()))
    cvs = ds.Canvas(
        plot_width=width,
        plot_height=height,
        x_range=x_range,
        y_range=y_range,
    )

    if mode == "categorical":
        is_na = df_local[feature_col].isna()
        df_local[feature_col] = df_local[feature_col].astype(object)
        df_local.loc[is_na, feature_col] = NA_LABEL
        df_local[feature_col] = df_local[feature_col].astype(str).astype("category")

        # ds.by() allocates a (height, width, n_categories) uint32 array, so
        # a high-cardinality column (e.g. an identifier that slipped past
        # column filtering) would request hundreds of GiB. Skip instead.
        n_categories = len(df_local[feature_col].cat.categories)
        agg_bytes = width * height * n_categories * 4
        if agg_bytes > MAX_CATEGORICAL_AGG_BYTES:
            warn(f"Skipping {feature_col}: {n_categories} unique values would "
                 f"need {agg_bytes / 2**30:.1f} GiB to aggregate")
            return None, None

        agg = cvs.points(df_local, xcol, ycol, ds.by(feature_col, ds.count()))
        categories = list(df_local[feature_col].cat.categories)

        if not categories:
            return None, None

        real_categories = [c for c in categories if c != NA_LABEL]
        if color_key is None:
            if len(real_categories) == 1:
                color_key = {real_categories[0]: "#FF0000"}
            else:
                # A sequential colormap such as `fire` puts neighbouring
                # categories on nearly the same colour (fire[0] and fire[1]
                # are both effectively black). The shared qualitative palette
                # keeps those labels apart.
                palette = categorical_hex_colors(
                    len(real_categories), DEFAULT_CATEGORICAL_PALETTE,
                )
                color_key = dict(zip(real_categories, palette))
            if NA_LABEL in categories:
                color_key[NA_LABEL] = NA_COLOR
        else:
            color_key = dict(color_key)
            if NA_LABEL in categories and NA_LABEL not in color_key:
                color_key[NA_LABEL] = NA_COLOR

        # min_alpha=255: with categories this imbalanced (NA usually vastly
        # outnumbers real hits), most cells hold count 1-3 at this
        # resolution. The default alpha scaling renders those near-transparent,
        # making the majority category (here, the grey NA background) barely
        # visible even though every point is being drawn.
        img = tf.shade(agg, color_key=color_key, how="eq_hist", alpha=255, min_alpha=255)

    elif mode == "continuous":
        df_local[feature_col] = df_local[feature_col].astype(float)
        agg = cvs.points(df_local, xcol, ycol, ds.mean(feature_col))
        if value_range is not None:
            vmin, vmax = value_range
        else:
            vmin, vmax = float(df_local[feature_col].min()), float(df_local[feature_col].max())
        # how="linear" + an explicit span, not "eq_hist": eq_hist equalizes
        # against this panel's own histogram, so the same color would mean
        # different values in different panels — fine standalone, but
        # unfaithful once panels are compared side by side or share a legend.
        img = tf.shade(agg, cmap=CET_L17, how="linear", span=(vmin, vmax), alpha=255, min_alpha=255)
        color_key = (vmin, vmax)

    else:
        raise ValueError(f"Unknown mode: {mode}")

    img = tf.dynspread(img)
    # After dynspread, so pixels the spread just painted are covered too.
    # Only parameter-screen panels ask for this; standalone plots stay transparent.
    if background is not None:
        img = tf.set_background(img, background)
    return img, color_key


def _draw_legend_onto(pil_img, color_key, swatch=14, row_h=20, padding=8):
    """Return a copy of pil_img with a legend panel (swatch + label per
    category) appended to its right edge."""
    if not color_key:
        return pil_img

    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    measurer = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    labels = list(color_key.items())
    max_text_w = max(
        measurer.textbbox((0, 0), str(label), font=font)[2] for label, _ in labels
    )
    legend_w = padding * 3 + swatch + max_text_w
    legend_h = padding * 2 + row_h * len(labels)

    canvas_h = max(pil_img.height, legend_h)
    composite = Image.new("RGBA", (pil_img.width + legend_w, canvas_h), (255, 255, 255, 255))
    composite.paste(pil_img, (0, 0), pil_img)

    draw = ImageDraw.Draw(composite)
    y = padding
    for label, color in labels:
        swatch_box = [pil_img.width + padding, y, pil_img.width + padding + swatch, y + swatch]
        draw.rectangle(swatch_box, fill=color, outline="black")
        draw.text((pil_img.width + padding * 2 + swatch, y - 1), str(label), fill="black", font=font)
        y += row_h

    return composite


GC_LEGEND = "gc"   # marker of the legend section that holds the GC scale


def _draw_marker(draw, x, y, size, marker, color, outlined=False):
    """One legend marker in the size-wide square at (x, y)."""
    style = {"outline": "#4d4d4d", "fill": "white"} if outlined else {"fill": color}
    if marker == "o":
        draw.ellipse([x + 2, y + 2, x + size - 2, y + size - 2], **style)
    elif marker == "^":
        draw.polygon([(x + size / 2, y + 1), (x + size - 1, y + size - 2),
                      (x + 1, y + size - 2)], **style)
    else:
        draw.rectangle([x, y, x + size, y + size], fill=style["fill"], outline="black")


def _draw_legend_sections_onto(pil_img, sections, swatch=14, row_h=20, padding=8):
    """Like _draw_legend_onto, for several separate legends.

    sections is a list of (title, color_key, markers), each drawn as its own
    titled box, stacked at the right edge. markers is one matplotlib marker
    ("o", "^", "s") for the whole section or a list with one per entry. A
    colour of None draws the marker as an outline. GC_LEGEND as the marker
    draws the scale of the GC field instead of entries."""
    sections = [section for section in sections if section[1] or section[2] == GC_LEGEND]
    if not sections:
        return pil_img

    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    measurer = ImageDraw.Draw(Image.new("RGBA", (1, 1)))

    def text_w(text):
        return measurer.textbbox((0, 0), str(text), font=font)[2]

    box_w = padding * 2 + max(
        max([text_w(title), *(swatch + padding + text_w(label) for label in key)])
        for title, key, _ in sections
    )
    gap = padding * 2
    heights = [padding * 2 + row_h * (3 if marker == GC_LEGEND else len(key) + 1)
               for _, key, marker in sections]
    legend_h = padding * 2 + sum(heights) + gap * (len(sections) - 1)

    composite = Image.new(
        "RGBA",
        (pil_img.width + box_w + padding * 2, max(pil_img.height, legend_h)),
        (255, 255, 255, 255),
    )
    composite.paste(pil_img, (0, 0), pil_img)
    draw = ImageDraw.Draw(composite)

    left = pil_img.width + padding
    top = padding
    for (title, key, marker), box_h in zip(sections, heights):
        draw.rectangle([left, top, left + box_w, top + box_h], outline="#999999")
        x, y = left + padding, top + padding
        # Stroked in its own colour: the default font has no bold face.
        draw.text((x, y - 1), title, fill="black", font=font,
                  stroke_width=0.4, stroke_fill="black")
        y += row_h
        if marker == GC_LEGEND:
            _draw_gc_scale(draw, x, y, box_w - 2 * padding, font)
        for index, (label, color) in enumerate(key.items()):
            shape = marker if isinstance(marker, str) else marker[index]
            _draw_marker(draw, x, y, swatch, shape, color, outlined=color is None)
            draw.text((x + swatch + padding, y - 1), str(label), fill="black", font=font)
            y += row_h
        top += box_h + gap

    return composite


def _draw_gc_scale(draw, x, y, width, font, height=12):
    low, high = (np.array(ImageColor.getrgb(color)) for color in GC_GREYS)
    for i in range(width):
        shade = low + (high - low) * i / max(width - 1, 1)
        draw.line([x + i, y, x + i, y + height], fill=tuple(int(round(v)) for v in shade))
    draw.rectangle([x, y, x + width, y + height], outline="#999999")
    middle = sum(GC_RANGE) / 2
    for at, label, anchor in ((x, f"<={GC_RANGE[0]:.0f}", "la"), (x + width / 2, f"{middle:.0f}", "ma"),
                              (x + width, f">={GC_RANGE[1]:.0f}", "ra")):
        draw.text((at, y + height + 3), label, fill="black", font=font, anchor=anchor)


def _add_categorical_legend(img, color_key, **kwargs):
    """Datashader-Image entry point for _draw_legend_onto."""
    return _draw_legend_onto(img.to_pil().convert("RGBA"), color_key, **kwargs)


def _draw_colorbar_onto(pil_img, vmin, vmax, cmap, bar_w=18, padding=8):
    """Return a copy of pil_img with a vertical colorbar (top=vmax, bottom=vmin)
    plus endpoint labels appended to its right edge."""
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    label_w = 60
    legend_w = padding * 3 + bar_w + label_w
    bar_h = max(pil_img.height - 2 * padding, 1)

    composite = Image.new("RGBA", (pil_img.width + legend_w, pil_img.height), (255, 255, 255, 255))
    composite.paste(pil_img, (0, 0), pil_img)

    draw = ImageDraw.Draw(composite)
    bar_x0 = pil_img.width + padding
    bar_y0 = padding
    n = len(cmap)
    for i in range(bar_h):
        frac = 1 - (i / max(bar_h - 1, 1))  # top of bar = vmax, bottom = vmin
        color = cmap[int(round(frac * (n - 1)))]
        draw.line([(bar_x0, bar_y0 + i), (bar_x0 + bar_w, bar_y0 + i)], fill=color)
    draw.rectangle([bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + bar_h], outline="black")

    draw.text((bar_x0 + bar_w + 6, bar_y0 - 2), f"{vmax:.3g}", fill="black", font=font)
    draw.text((bar_x0 + bar_w + 6, bar_y0 + bar_h - 12), f"{vmin:.3g}", fill="black", font=font)

    return composite


def _add_continuous_legend(img, value_range, **kwargs):
    """Datashader-Image entry point for _draw_colorbar_onto."""
    pil_img = img.to_pil().convert("RGBA")
    if value_range is None:
        return pil_img
    vmin, vmax = value_range
    return _draw_colorbar_onto(pil_img, vmin, vmax, CET_L17, **kwargs)


def render_param_screen_density_grid(
    combos: list[tuple[float, float, pd.DataFrame]],
    axis1_name: str,
    axis2_name: str,
    xcol: str,
    ycol: str,
    outdir: Path,
    method: str,
    width: int = 220,
    height: int = 220,
    padding: int = 6,
    border: int = 1,
):
    """
    Render a 2D small-multiple grid of datashader density plots for a
    parameter screen — rows = axis1 values, columns = axis2 values. Each
    panel is scaled to its own data range, deliberately not a shared range:
    hyperparameter settings that collapse structure produce very different
    coordinate spans, and a shared range would shrink a collapsed cluster to
    an unreadable speck instead of showing it fill its own panel.

    No feature/label join needed — this is density-only, so it works on any
    dataset regardless of whether ground-truth or feature columns exist.

    Rendering notes:
    - Each panel gets a real `fire` intensity gradient via `eq_hist`, composited
      onto an explicit BLACK canvas (`tf.set_background(img, "black")`) rather
      than left transparent. `eq_hist` ranks populated cells by their
      *relative* position within that panel's own count histogram, so on a
      transparent/white canvas the majority value can land at either end of
      the colormap depending on incidental point-overlap unique to that
      panel — on one combination the data rendered solid black, on another
      solid (invisible) white, with no single colormap orientation fixing
      both. Forcing a real black background sidesteps the ranking question
      instead of fighting it: `fire`'s darkest in-range color is still never
      pure black, so populated cells stay visible against the background no
      matter which end of the histogram they rank into.
    - Pastes each panel using itself as its own alpha mask
      (`composite.paste(panel, xy, panel)`), not a plain paste. A plain
      `Image.paste()` of an RGBA source copies its alpha channel over the
      destination's too, silently turning most of the opaque white canvas
      background transparent wherever the source panel itself was
      transparent — which, combined with sparse per-panel data, made whole
      panels disappear. Now moot for the panels themselves (they're fully
      opaque after `set_background`) but kept for safety.

    Parameters
    ----------
    combos : list of (axis1_value, axis2_value, df) — df has columns xcol, ycol
    axis1_name, axis2_name : hyperparameter names, used as row/column labels
    xcol, ycol : coordinate column names present in every combo's df
    outdir : directory to save {method}_param_screen_density.png into
    method : DR method name, for the title / filename
    """
    if not combos:
        return

    axis1_vals = sorted({v1 for v1, _, _ in combos})
    axis2_vals = sorted({v2 for _, v2, _ in combos})
    by_pos = {(v1, v2): df for v1, v2, df in combos}

    panels = {}
    for (v1, v2), df in by_pos.items():
        df_local = df[[xcol, ycol]].dropna()
        if df_local.empty:
            continue
        cvs = ds.Canvas(
            plot_width=width, plot_height=height,
            x_range=_padded_data_range(df_local[xcol], width),
            y_range=_padded_data_range(df_local[ycol], height),
        )
        agg = cvs.points(df_local, xcol, ycol)
        img = tf.shade(agg, cmap=fire, how="eq_hist")
        img = tf.dynspread(img, max_px=3)
        img = tf.set_background(img, "black")
        panels[(v1, v2)] = img.to_pil().resize((width, height)).convert("RGBA")

    if not panels:
        info(f"[!] No panels rendered for {method} parameter screen density grid")
        return

    title_h, col_label_h, row_label_w = 22, 20, 95
    n_rows, n_cols = len(axis1_vals), len(axis2_vals)
    # Trailing margin: the last column's and last row's borders sit on the
    # pixel just past the panel, which is outside the PNG when the sheet is flush.
    total_width = row_label_w + n_cols * width + (n_cols - 1) * padding + PARAM_SCREEN_EDGE_PAD
    total_height = title_h + col_label_h + n_rows * height + (n_rows - 1) * padding + PARAM_SCREEN_EDGE_PAD

    composite = Image.new("RGBA", (total_width, total_height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(composite)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    draw.text((row_label_w, 3), f"{method.upper()} parameter screen  —  "
                                  f"rows: {axis1_name}   columns: {axis2_name}",
              fill="black", font=font)

    for c, v2 in enumerate(axis2_vals):
        x = row_label_w + c * (width + padding)
        draw.text((x + 4, title_h + 3), f"{axis2_name}={v2}", fill="black", font=font)

    for r, v1 in enumerate(axis1_vals):
        y = title_h + col_label_h + r * (height + padding)
        draw.text((4, y + height // 2 - 6), f"{axis1_name}={v1}", fill="black", font=font)
        for c, v2 in enumerate(axis2_vals):
            x = row_label_w + c * (width + padding)
            panel = panels.get((v1, v2))
            if panel is None:
                continue
            composite.paste(panel, (x, y), panel)  # mask=panel: alpha-composite, don't overwrite
            draw.rectangle([x, y, x + width, y + height], outline="black", width=border)

    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{method}_param_screen_density.png"
    composite.save(out_path)
    info(f"Saved : {out_path}")


PREFERRED_DR_ORDER = ["pca", "trimap", "pacmap", "localmap", "umap", "tsne"]

def _render_feature_composite_from_cache(per_method_feature, feature_col, outdir, mode, width=400, height=400, padding=10, border=2):
    """
    Combine per-method images into a horizontal composite with borders and DR labels.

    Parameters
    ----------
    per_method_feature : dict
        Dictionary of {method: {"categorical": {}, "continuous": {}}}.
    feature_col : str
        Feature to visualize.
    outdir : Path
        Output directory.
    mode : str
        "categorical" or "continuous".
    width, height : int
        Width/height of each subplot.
    padding : int
        Space between subplots.
    border : int
        Width of the border around each subplot.
    """
    images = []
    shared_legend_info = None
    methods_present = [m for m in PREFERRED_DR_ORDER if m in per_method_feature]

    for method in methods_present:
        cached = per_method_feature[method][mode].get(feature_col)
        if cached is not None:
            img, legend_info = cached
            pil_img = img.to_pil().resize((width, height))
            images.append((method, pil_img))
            if legend_info and shared_legend_info is None:
                shared_legend_info = legend_info

    if not images:
        info(f"[!] No images for feature {feature_col}")
        return

    # Calculate composite size
    total_width = sum(img.width for _, img in images) + padding * (len(images) - 1)
    max_height = max(img.height for _, img in images) + 40  # extra space for labels

    composite = Image.new("RGBA", (total_width, max_height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(composite)

    # Optional: load a font
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()

    x_offset = 0
    for method, img in images:
        # Draw border
        border_box = [x_offset, 30, x_offset + img.width, 30 + img.height]
        draw.rectangle(border_box, outline="black", width=border)

        # Paste image inside border (mask=img: alpha-composite, don't overwrite)
        composite.paste(img, (x_offset, 30), img)

        # Draw method label
        try:
            bbox = draw.textbbox((0, 0), method, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except AttributeError:
            text_w, text_h = font.getsize(method)

        text_x = x_offset + (img.width - text_w) // 2
        draw.text((text_x, 5), method, fill="black", font=font)

        x_offset += img.width + padding

    if shared_legend_info:
        if mode == "categorical":
            composite = _draw_legend_onto(composite, shared_legend_info)
        elif mode == "continuous":
            vmin, vmax = shared_legend_info
            composite = _draw_colorbar_onto(composite, vmin, vmax, CET_L17)

    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"feature_composite_{feature_col}.png"
    composite.save(out_path)
    info(f"Saved : {out_path}")


def _parse_axis_token(token) -> int | float | None:
    """Turn a manifest or filename token back into the number the screen used."""
    text = str(token).strip()
    if text == "" or text.lower() == "nan":
        return None
    if any(ch in text for ch in ".eE"):
        return float(text)
    return int(text)


def _shared_categorical_color_key(series: pd.Series) -> dict:
    """One glasbey map for every panel of a feature.

    Sorted labels, not appearance order, so two hyperparameter settings that
    contain different subsets still paint the same label with the same colour.
    NA is always present: reads without the feature are grey in every panel.
    """
    real = sorted({str(value) for value in series.dropna().unique()})
    if len(real) == 1:
        color_key = {real[0]: "#FF0000"}
    else:
        palette = categorical_hex_colors(len(real), DEFAULT_CATEGORICAL_PALETTE)
        color_key = dict(zip(real, palette))
    color_key[NA_LABEL] = NA_COLOR
    return color_key


def _categorical_feature_within_budget(series: pd.Series, width: int, height: int) -> bool:
    """False when ds.by() for this column would exceed MAX_CATEGORICAL_AGG_BYTES.

    Counted on the whole feature column, before any embedding is read, so a
    high-cardinality column never starts a panel.
    """
    n_categories = int(series.nunique(dropna=True))
    if series.isna().any():
        n_categories += 1
    if n_categories == 0:
        return False
    agg_bytes = width * height * n_categories * 4
    if agg_bytes > MAX_CATEGORICAL_AGG_BYTES:
        warn(
            f"Skipping {series.name}: {n_categories} unique values would "
            f"need {agg_bytes / 2**30:.1f} GiB to aggregate"
        )
        return False
    return True


def write_screen_manifest(directory: Path, rows: list[dict]) -> Path:
    """Write parameter_screen/manifest.tsv. Rows are labels, not embeddings."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / SCREEN_MANIFEST_NAME
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(SCREEN_MANIFEST_COLUMNS),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in SCREEN_MANIFEST_COLUMNS})
    return path


def _panels_from_manifest(screen_dir: Path, manifest_path: Path) -> list[dict]:
    panels = []
    with manifest_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            path = screen_dir / row["filename"]
            if not path.is_file():
                warn(f"Parameter screen manifest lists missing file: {path.name}")
                continue
            panels.append({
                "path": path,
                "axis1_name": row["axis1_name"],
                "axis1_value": _parse_axis_token(row["axis1_value"]),
                "axis2_name": row["axis2_name"],
                "axis2_value": _parse_axis_token(row["axis2_value"]),
            })
    return panels


def _held_axis2_value(method: str):
    """Value the 1D screen held fixed: the method's default preset, else 0.

    Matches _run_parameter_screen, which passes DR_HYPERPARAMS['default']
    into the model and records `default or 0` on the density grid when that
    preset has no entry (t-SNE's default preset has no learning_rate).
    """
    from kmer_ord.dr.methods import DR_HYPERPARAMS
    from kmer_ord.dr.screen_grid import SCREEN_AXES

    _, axis2_name = SCREEN_AXES[method]
    value = DR_HYPERPARAMS.get(method, {}).get("default", {}).get(axis2_name)
    return 0 if value is None else value


def _panels_from_filenames(screen_dir: Path, method: str) -> list[dict]:
    from kmer_ord.dr.screen_grid import SCREEN_AXES

    pattern = _SCREEN_FILENAME_SUFFIX.get(method)
    if pattern is None or method not in SCREEN_AXES:
        return []
    axis1_name, axis2_name = SCREEN_AXES[method]
    held = _held_axis2_value(method)
    panels = []
    for path in sorted(screen_dir.glob("*.tsv")):
        match = pattern.search(path.name)
        if not match:
            warn(f"Skipping unrecognised parameter-screen file: {path.name}")
            continue
        axis2_token = match.group("a2")
        panels.append({
            "path": path,
            "axis1_name": axis1_name,
            "axis1_value": _parse_axis_token(match.group("a1")),
            "axis2_name": axis2_name,
            "axis2_value": held if axis2_token is None else _parse_axis_token(axis2_token),
        })
    return panels


def load_screen_panels(screen_dir: Path, method: str) -> list[dict]:
    """Panels in a parameter_screen directory.

    manifest.tsv is authoritative when it exists, including for screens whose
    filenames would parse to different numbers. Directories written before
    manifests existed fall back to the filename suffix.
    """
    screen_dir = Path(screen_dir)
    manifest_path = screen_dir / SCREEN_MANIFEST_NAME
    if manifest_path.is_file():
        return _panels_from_manifest(screen_dir, manifest_path)
    return _panels_from_filenames(screen_dir, method)


def _draw_hist_scale(composite, span, n_rows, n_cols, width, height, padding):
    """Decade ticks and labels of the panels' shared histogram scale."""
    from kmer_ord.vis.highlight_hist import decade_ticks
    from kmer_ord.vis.highlight_plots import PANEL_HIST_SCALED_PX as strip

    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except Exception:
        font = ImageFont.load_default(10)
    draw = ImageDraw.Draw(composite)
    left = PARAM_SCREEN_ROW_LABEL_W
    top = PARAM_SCREEN_TITLE_H + PARAM_SCREEN_COL_LABEL_H
    bottom = top + n_rows * height + (n_rows - 1) * padding
    for fraction, label in decade_ticks(span):
        length = 5 if label else 2
        for row in range(n_rows):
            y = round(top + row * (height + padding) + strip * (1 - fraction))
            draw.line([left - length, y, left - 1, y], fill="#333333")
            if label:
                draw.text((left - length - 2, y), label, fill="#333333", font=font, anchor="rm")
        for col in range(n_cols):
            x = round(left + col * (width + padding) + width - strip * (1 - fraction))
            draw.line([x, bottom + 1, x, bottom + length], fill="#333333")
            if label:
                # Upright labels would run into each other in a strip this narrow.
                box = draw.textbbox((0, 0), label, font=font)
                tag = Image.new("RGBA", (box[2] + 1, box[3] + 1), (255, 255, 255, 0))
                ImageDraw.Draw(tag).text((0, 0), label, fill="#333333", font=font)
                tag = tag.rotate(90, expand=True)
                composite.paste(tag, (x - (box[1] + box[3]) // 2, bottom + length + 2), tag)


def render_param_screen_feature_grid(
    panels: dict,
    axis1_vals: list,
    axis2_vals: list,
    axis1_name: str,
    axis2_name: str,
    method: str,
    feature_col: str,
    out_path: Path,
    mode: str,
    legend_info,
    width: int = PARAM_SCREEN_PANEL_PX,
    height: int = PARAM_SCREEN_PANEL_PX,
    padding: int = PARAM_SCREEN_PADDING,
    border: int = 1,
    hist_span: tuple[float, float] | None = None,
) -> Path | None:
    """Composite one feature's panels. Rows are axis1, columns are axis2.

    Each panel is already scaled to its own coordinate range. legend_info is
    a category colour key, a list of (title, colour key, markers) sections for
    separate legends, or a (vmin, vmax) pair for a continuous feature.
    hist_span is the log scale the panels' histograms were drawn on, when they
    share one: its labels go left of each row, for the strips above the maps,
    and under each column, for the strips beside them.
    """
    if not panels:
        return None

    n_rows, n_cols = len(axis1_vals), len(axis2_vals)
    # Same trailing margin as the density grid: the last border is inside the PNG.
    total_width = (
        PARAM_SCREEN_ROW_LABEL_W + n_cols * width + (n_cols - 1) * padding
        + PARAM_SCREEN_EDGE_PAD
    )
    total_height = (
        PARAM_SCREEN_TITLE_H
        + PARAM_SCREEN_COL_LABEL_H
        + n_rows * height
        + (n_rows - 1) * padding
        + (PARAM_SCREEN_HIST_LABEL_H if hist_span else PARAM_SCREEN_EDGE_PAD)
    )

    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    # Plain hyphens: PIL's fallback font has no dash glyph.
    title = (
        f"{method.upper()} parameter screen  -  {feature_col}  -  "
        f"rows: {axis1_name}   columns: {axis2_name}"
    )
    # A one-column screen is narrower than this title. Grow the canvas so the
    # feature name is not clipped; panel origins are unchanged.
    measurer = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    title_w = measurer.textbbox((0, 0), title, font=font)[2]
    total_width = max(total_width, PARAM_SCREEN_ROW_LABEL_W + title_w + 8)

    composite = Image.new("RGBA", (total_width, total_height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(composite)
    draw.text((PARAM_SCREEN_ROW_LABEL_W, 3), title, fill="black", font=font)

    for col_index, axis2_value in enumerate(axis2_vals):
        x = PARAM_SCREEN_ROW_LABEL_W + col_index * (width + padding)
        draw.text(
            (x + 4, PARAM_SCREEN_TITLE_H + 3),
            f"{axis2_name}={axis2_value}",
            fill="black",
            font=font,
        )

    for row_index, axis1_value in enumerate(axis1_vals):
        y = PARAM_SCREEN_TITLE_H + PARAM_SCREEN_COL_LABEL_H + row_index * (height + padding)
        draw.text((4, y + height // 2 - 6), f"{axis1_name}={axis1_value}", fill="black", font=font)
        for col_index, axis2_value in enumerate(axis2_vals):
            x = PARAM_SCREEN_ROW_LABEL_W + col_index * (width + padding)
            panel = panels.get((axis1_value, axis2_value))
            if panel is None:
                continue
            panel = panel.resize((width, height)).convert("RGBA")
            composite.paste(panel, (x, y), panel)
            draw.rectangle([x, y, x + width, y + height], outline="black", width=border)

    if hist_span:
        _draw_hist_scale(composite, hist_span, n_rows, n_cols, width, height, padding)

    if mode == "categorical" and legend_info:
        if isinstance(legend_info, list):
            composite = _draw_legend_sections_onto(composite, legend_info)
        else:
            composite = _draw_legend_onto(composite, legend_info)
    elif mode == "continuous" and legend_info is not None:
        vmin, vmax = legend_info
        composite = _draw_colorbar_onto(composite, vmin, vmax, CET_L17)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composite.save(out_path)
    info(f"Saved : {out_path}")
    return out_path


def _discover_param_screen_dirs(db_path: Path, screen_root: Path | None = None) -> list[Path]:
    dr_root = (Path(screen_root) if screen_root else Path(db_path).parent) / "dr"
    if not dr_root.is_dir():
        return []
    return sorted(path for path in dr_root.glob("*/*/parameter_screen") if path.is_dir())


def _copy_param_screen_density(screen_dir: Path, output_root: Path) -> Path | None:
    """Copy {method}_param_screen_density.png into plots/param_screen/<norm>/<method>/.

    The grid is rendered during dimensionality reduction, under dr/. Visualise
    keeps that file in place and also puts a copy next to the feature grids.
    """
    method = screen_dir.parent.name
    normalisation = screen_dir.parent.parent.name
    source = screen_dir / f"{method}_param_screen_density.png"
    if not source.is_file():
        return None
    dest = Path(output_root) / normalisation / method / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    info(f"Saved : {dest}")
    return dest


def plot_param_screen_features(db_path: Path, output_root: Path, mode: str = "all",
                               screen_root: Path | None = None) -> None:
    """Colour each parameter-screen panel by the features table.

    One small-multiple grid per feature per method. The density grid already
    written under dr/<normalisation>/<method>/parameter_screen/ is copied into
    the same plots folder. Density-only mode copies that grid and does not
    colour panels. A project with no parameter_screen directory returns
    without creating plot files.

    Embeddings are read one TSV at a time and dropped before the next file.
    Only the small panel images are kept, so a large read set does not hold
    every combination's sequence_id column at once.
    """
    if mode not in ("density", "categorical", "continuous", "all"):
        return

    screen_dirs = _discover_param_screen_dirs(db_path, screen_root)
    if not screen_dirs:
        return

    for screen_dir in screen_dirs:
        _copy_param_screen_density(screen_dir, output_root)

    if mode == "density":
        return

    conn = sqlite3.connect(str(db_path))
    try:
        features_df = _load_features(conn)
    finally:
        conn.close()

    categorical_cols, continuous_cols = _plottable_feature_columns(features_df)
    if mode == "categorical":
        continuous_cols = []
    elif mode == "continuous":
        categorical_cols = []

    if features_df is not None:
        categorical_cols = [
            col for col in categorical_cols
            if _categorical_feature_within_budget(
                features_df[col], PARAM_SCREEN_PANEL_PX, PARAM_SCREEN_PANEL_PX
            )
        ]

    continuous_ranges = {}
    if features_df is not None:
        for col in continuous_cols:
            values = features_df[col].dropna()
            if not values.empty:
                continuous_ranges[col] = (float(values.min()), float(values.max()))
    continuous_cols = [col for col in continuous_cols if col in continuous_ranges]

    if not categorical_cols and not continuous_cols:
        return

    color_keys = {
        col: _shared_categorical_color_key(features_df[col]) for col in categorical_cols
    }
    # Readable rDNA variant: same groups, counts and colours as the
    # single-embedding highlight plots, so the two can be read together.
    # Computed from the whole features table, so every panel and every method
    # shares them. A column with no labels gives None and is skipped.
    highlight_by_col = {}
    if mode in ("categorical", "all"):
        for col in rdna_columns(features_df.columns):
            groups = highlight_groups(features_df, col)
            if groups is not None:
                highlight_by_col[col] = groups
    # The sum-length variants need the read length in the panel's frame.
    hist_variants = (("all", "_hist"), ("rdna", "_hist_rdna")) \
        if highlight_by_col and LENGTH_COLUMN in features_df.columns else ()
    feature_columns = ["sequence_id", *categorical_cols, *continuous_cols]
    for col in highlight_by_col:
        if col not in feature_columns:
            feature_columns.append(col)
    if hist_variants and LENGTH_COLUMN not in feature_columns:
        feature_columns.append(LENGTH_COLUMN)
    # The Tiara grid puts every panel's histograms on one scale, so it needs
    # the length as well as the classes.
    tiara_cols = [col for col in highlight_by_col if col != SOURCE_COLUMN] \
        if hist_variants and _has_labels(features_df, TIARA_COLUMN) else []
    if tiara_cols and TIARA_COLUMN not in feature_columns:
        feature_columns.append(TIARA_COLUMN)
    if tiara_cols and GC_COLUMN in features_df.columns and GC_COLUMN not in feature_columns:
        feature_columns.append(GC_COLUMN)
    features_view = features_df[feature_columns].copy()
    features_view["sequence_id"] = features_view["sequence_id"].astype(str)

    width = height = PARAM_SCREEN_PANEL_PX
    for screen_dir in screen_dirs:
        method = screen_dir.parent.name
        normalisation = screen_dir.parent.parent.name
        panels_meta = load_screen_panels(screen_dir, method)
        if not panels_meta:
            continue

        info(
            f"parameter screen features  ·  {normalisation}/{method}"
            f"  ({len(panels_meta)} panels)"
        )
        axis1_vals = sorted({panel["axis1_value"] for panel in panels_meta})
        axis2_vals = sorted({panel["axis2_value"] for panel in panels_meta})
        axis1_name = panels_meta[0]["axis1_name"]
        axis2_name = panels_meta[0]["axis2_name"]
        xcol, ycol = f"{method}_1", f"{method}_2"
        per_feature = {col: {} for col in (*categorical_cols, *continuous_cols)}
        per_highlight = {col: {} for col in highlight_by_col}
        per_hist = {(col, variant): {} for col in highlight_by_col
                    for variant, _ in hist_variants}
        seen_positions = set()
        tiara_spans = {col: [] for col in tiara_cols}
        tiara_paths = {}

        for meta in panels_meta:
            position = (meta["axis1_value"], meta["axis2_value"])
            if position in seen_positions:
                warn(
                    f"Duplicate parameter-screen axes {axis1_name}={position[0]}, "
                    f"{axis2_name}={position[1]}; keeping the first file"
                )
                continue
            embedding = pd.read_csv(meta["path"], sep="\t")
            if "sequence_id" not in embedding.columns:
                warn(f"Skipping {meta['path'].name}: no sequence_id column")
                continue
            if xcol not in embedding.columns or ycol not in embedding.columns:
                warn(f"Skipping {meta['path'].name}: expected columns {xcol}, {ycol}")
                continue
            seen_positions.add(position)
            embedding["sequence_id"] = embedding["sequence_id"].astype(str)
            merged = embedding.merge(features_view, on="sequence_id", how="left")
            try:
                for col in categorical_cols:
                    img, _ = _render_feature_to_image(
                        merged, xcol, ycol, col, mode="categorical",
                        width=width, height=height, color_key=color_keys[col],
                        background="black", range_pad_px=PARAM_SCREEN_RANGE_PAD_PX,
                    )
                    if img is not None:
                        per_feature[col][position] = (
                            img.to_pil().resize((width, height)).convert("RGBA")
                        )
                for col in continuous_cols:
                    img, _ = _render_feature_to_image(
                        merged, xcol, ycol, col, mode="continuous",
                        width=width, height=height, value_range=continuous_ranges[col],
                        background="black", range_pad_px=PARAM_SCREEN_RANGE_PAD_PX,
                    )
                    if img is not None:
                        per_feature[col][position] = (
                            img.to_pil().resize((width, height)).convert("RGBA")
                        )
                for col, groups in highlight_by_col.items():
                    per_highlight[col][position] = render_highlight_panel(
                        merged, method, groups, width
                    )
                    for variant, _ in hist_variants:
                        per_hist[(col, variant)][position] = render_highlight_panel(
                            merged, method, groups, width, histograms=variant
                        )
                for col in tiara_cols:
                    tiara_spans[col].append(panel_hist_span(
                        merged, method, highlight_by_col[col], width, tiara=True))
                if tiara_cols:
                    tiara_paths[position] = meta["path"]
            finally:
                # Drop this combination's sequence_id frame before the next file.
                del embedding, merged

        out_dir = Path(output_root) / normalisation / method
        for col in categorical_cols:
            render_param_screen_feature_grid(
                panels=per_feature[col],
                axis1_vals=axis1_vals,
                axis2_vals=axis2_vals,
                axis1_name=axis1_name,
                axis2_name=axis2_name,
                method=method,
                feature_col=col,
                out_path=out_dir / f"{method}_by_{col}.png",
                mode="categorical",
                legend_info=color_keys[col],
            )
        for col in continuous_cols:
            render_param_screen_feature_grid(
                panels=per_feature[col],
                axis1_vals=axis1_vals,
                axis2_vals=axis2_vals,
                axis1_name=axis1_name,
                axis2_name=axis2_name,
                method=method,
                feature_col=col,
                out_path=out_dir / f"{method}_by_{col}.png",
                mode="continuous",
                legend_info=continuous_ranges[col],
            )
        for col, groups in highlight_by_col.items():
            render_param_screen_feature_grid(
                panels=per_highlight[col],
                axis1_vals=axis1_vals,
                axis2_vals=axis2_vals,
                axis1_name=axis1_name,
                axis2_name=axis2_name,
                method=method,
                feature_col=f"{col} (rDNA reads highlighted)",
                out_path=out_dir / f"{method}_by_{col}_highlight.png",
                mode="categorical",
                legend_info=panel_legend_key(groups),
            )
            for variant, suffix in hist_variants:
                reads = "all reads" if variant == "all" else "rDNA reads only"
                render_param_screen_feature_grid(
                    panels=per_hist[(col, variant)],
                    axis1_vals=axis1_vals,
                    axis2_vals=axis2_vals,
                    axis1_name=axis1_name,
                    axis2_name=axis2_name,
                    method=method,
                    feature_col=f"{col} (rDNA highlighted, sum length, {reads})",
                    out_path=out_dir / f"{method}_by_{col}_highlight{suffix}.png",
                    mode="categorical",
                    legend_info=panel_legend_key(groups),
                )

        if tiara_paths:
            _render_tiara_screen_grids(
                features_view, tiara_paths, tiara_spans, highlight_by_col, method,
                (axis1_name, axis1_vals), (axis2_name, axis2_vals), out_dir)


def _render_tiara_screen_grids(features_view, paths, spans, highlight_by_col, method,
                               axis1, axis2, out_dir):
    """The highlight grids on Tiara's map, every histogram on one log scale,
    plain and, when the reads carry a GC content, with the GC field.

    The scale is only known once every panel has been measured, so this reads
    the embeddings a second time, again one file at a time."""
    scale = {}
    for col, ends in spans.items():
        low, high = min(end[0] for end in ends), max(end[1] for end in ends)
        if np.isfinite(low) and high > 0:
            scale[col] = (low * 0.8, high * 1.2)
    variants = [False]
    if GC_COLUMN in features_view.columns and features_view[GC_COLUMN].notna().any():
        variants.append(True)
    panels = {(col, gc): {} for col in scale for gc in variants}
    for position, path in paths.items():
        embedding = pd.read_csv(path, sep="\t")
        embedding["sequence_id"] = embedding["sequence_id"].astype(str)
        merged = embedding.merge(features_view, on="sequence_id", how="left")
        for (col, gc), done in panels.items():
            done[position] = render_highlight_panel(
                merged, method, highlight_by_col[col], PARAM_SCREEN_PANEL_PX,
                histograms="all", tiara=True, hist_span=scale[col], gc_field=gc)
        del embedding, merged

    regions = {f"{label} ({int(mask.sum()):,})": color
               for label, mask, color in tiara_region_masks(features_view)}
    for (col, gc), done in panels.items():
        groups = highlight_by_col[col]
        rdna = features_view[features_view["sequence_id"].isin(groups.key.index)]
        legend = [
            (f"rDNA-miner: {rank_name(col)} (reads)", panel_legend_key(groups),
             group_markers(groups, rdna)),
            ("Tiara: class_combined (reads)", regions, "s"),
        ]
        if SOURCE_COLUMN in rdna.columns:
            sources = source_markers(rdna)
            legend.insert(0, ("rDNA classified with:",
                              {f"{name} ({int(mask.sum()):,})": None
                               for name, _marker, _area, mask in sources},
                              [marker for _name, marker, _area, _mask in sources]))
        if gc:
            legend.append(("Shading: mean GC (%) nearby", {}, GC_LEGEND))
        render_param_screen_feature_grid(
            panels=done, axis1_vals=axis1[1], axis2_vals=axis2[1],
            axis1_name=axis1[0], axis2_name=axis2[0], method=method,
            feature_col=f"{col} on Tiara class_combined "
                        "(histograms: summed read length per bin, log scale)",
            out_path=out_dir / f"{method}_by_{col}_highlight_tiara{'_gc' if gc else ''}_hist.png",
            mode="categorical", legend_info=legend, hist_span=scale[col])
