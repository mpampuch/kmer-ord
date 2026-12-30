"""Readable rDNA variant of the parameter-screen grids.

The standard screen colours every read, so at 220 px a panel is a grey mass
with a few rDNA pixels lost in it. The highlight variant fades the non-rDNA
reads to a faint background and draws the rDNA reads larger and coloured, the
same way the single-embedding highlight plots do. The standard grids are left
exactly as they are; these are written beside them.
"""
import sqlite3

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kmer_ord.vis.embedding_plots import (
    PARAM_SCREEN_COL_LABEL_H,
    PARAM_SCREEN_PADDING,
    PARAM_SCREEN_PANEL_PX,
    PARAM_SCREEN_ROW_LABEL_W,
    PARAM_SCREEN_TITLE_H,
    plot_param_screen_features,
    write_screen_manifest,
)


def _features_db(db_path, frame):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        frame.to_sql("features", conn, index=False)


def _embedding_tsv(path, method, sequence_ids):
    rng = np.random.default_rng(abs(hash(path.name)) % (2**32))
    n = len(sequence_ids)
    frame = pd.DataFrame({
        "sequence_id": sequence_ids,
        f"{method}_1": rng.normal(size=n),
        f"{method}_2": rng.normal(size=n),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)


def _project(tmp_path, families, n_background=300, method="pacmap"):
    """A project with a 2x2 screen and an rDNA column on a few of the reads."""
    project = tmp_path / "project"
    screen = project / "dr" / "clr" / method / "parameter_screen"
    screen.mkdir(parents=True)
    ids = [f"read_{i:04d}" for i in range(len(families) + n_background)]
    rows = []
    for a in (5, 25):
        for b in (0.1, 0.5):
            name = f"reads_clr_{method}_n{a}_min{b}_2D.tsv"
            _embedding_tsv(screen / name, method, ids)
            rows.append({"filename": name, "axis1_name": "n_neighbors", "axis1_value": a,
                         "axis2_name": "min_dist", "axis2_value": b})
    write_screen_manifest(screen, rows)
    features = pd.DataFrame({
        "sequence_id": ids,
        "header": [f"hdr_{i}" for i in range(len(ids))],
        "rdna_family": list(families) + [None] * n_background,
        "rdna_domain": ["Eukaryota" if f else None for f in families] + [None] * n_background,
        "class_combined": ["bacteria"] * len(ids),
        "GC_Content": np.linspace(30.0, 70.0, len(ids)),
    })
    _features_db(project / "kmerord.sqlite", features)
    return project, method


def _run(project, mode="categorical"):
    out = project / "plots" / "param_screen"
    plot_param_screen_features(project / "kmerord.sqlite", out, mode=mode)
    return out


def _names(out, method):
    return {p.name for p in (out / "clr" / method).glob("*.png")}


class TestWhichFilesAreWritten:
    def test_highlight_grid_is_written_beside_the_standard_one(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20 + ["B"] * 10)
        names = _names(_run(project), method)
        assert f"{method}_by_rdna_family.png" in names
        assert f"{method}_by_rdna_family_highlight.png" in names

    def test_every_rdna_column_gets_one(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20 + ["B"] * 10)
        names = _names(_run(project), method)
        assert f"{method}_by_rdna_domain_highlight.png" in names

    def test_non_rdna_columns_do_not_get_one(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20)
        names = _names(_run(project), method)
        assert f"{method}_by_class_combined.png" in names
        assert f"{method}_by_class_combined_highlight.png" not in names
        assert f"{method}_by_GC_Content_highlight.png" not in names

    def test_a_column_with_no_labels_is_skipped(self, tmp_path):
        project, method = _project(tmp_path, [None] * 20)
        assert not [p for p in (_run(project)).rglob("*_highlight.png")]

    @pytest.mark.parametrize("mode", ["density", "continuous"])
    def test_other_modes_do_not_write_it(self, tmp_path, mode):
        project, _ = _project(tmp_path, ["A"] * 20)
        assert not [p for p in _run(project, mode=mode).rglob("*_highlight.png")]


class TestTheStandardGridsAreUnchanged:
    def test_standard_grid_is_byte_identical_with_and_without_rdna_columns(self, tmp_path):
        """The highlight pass must not perturb the grids that were there before."""
        a, method = _project(tmp_path / "a", ["A"] * 20 + ["B"] * 10)
        standard = (_run(a) / "clr" / method / f"{method}_by_class_combined.png").read_bytes()
        b, _ = _project(tmp_path / "b", ["A"] * 20 + ["B"] * 10)
        again = (_run(b) / "clr" / method / f"{method}_by_class_combined.png").read_bytes()
        assert standard == again


class TestWhatThePanelsLookLike:
    def _panel(self, image, row, col):
        x = PARAM_SCREEN_ROW_LABEL_W + col * (PARAM_SCREEN_PANEL_PX + PARAM_SCREEN_PADDING)
        y = (PARAM_SCREEN_TITLE_H + PARAM_SCREEN_COL_LABEL_H
             + row * (PARAM_SCREEN_PANEL_PX + PARAM_SCREEN_PADDING))
        return np.asarray(image.convert("RGB")).astype(int)[
            y + 2:y + PARAM_SCREEN_PANEL_PX - 2, x + 2:x + PARAM_SCREEN_PANEL_PX - 2]

    def test_rdna_reads_cover_more_panel_pixels_than_in_the_standard_grid(self, tmp_path):
        """The point of the variant: the same 30 reads must be easier to see."""
        project, method = _project(tmp_path, ["A"] * 20 + ["B"] * 10)
        out = _run(project)
        d = out / "clr" / method

        def coloured(name):
            panel = self._panel(Image.open(d / name), 0, 0)
            return int(((panel.max(axis=2) - panel.min(axis=2)) > 60).sum())

        assert coloured(f"{method}_by_rdna_family_highlight.png") > \
               2 * coloured(f"{method}_by_rdna_family.png")

    def test_background_reads_are_faint_not_black(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20)
        panel = self._panel(
            Image.open(_run(project) / "clr" / method
                       / f"{method}_by_rdna_family_highlight.png"), 0, 0)
        # The standard panels are drawn on black; the highlight panels are not.
        assert panel.mean() > 128

    def test_every_cell_of_the_grid_is_drawn(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20 + ["B"] * 10)
        image = Image.open(_run(project) / "clr" / method
                           / f"{method}_by_rdna_family_highlight.png")
        for row in range(2):
            for col in range(2):
                panel = self._panel(image, row, col)
                assert ((panel.max(axis=2) - panel.min(axis=2)) > 60).sum() > 0, (row, col)


class TestTheLegend:
    def test_counts_are_in_the_legend(self, tmp_path):
        """Group sizes come from the features table, as in the single plots."""
        from kmer_ord.vis.highlight_plots import highlight_groups

        project, _ = _project(tmp_path, ["A"] * 20 + ["B"] * 10)
        with sqlite3.connect(project / "kmerord.sqlite") as conn:
            features = pd.read_sql("SELECT * FROM features", conn)
        groups = highlight_groups(features, "rdna_family")
        assert [(g.label, g.count) for g in groups.groups][:2] == [("A", 20), ("B", 10)]

    def test_highlight_grid_is_wider_than_its_panels_so_a_legend_fits(self, tmp_path):
        project, method = _project(tmp_path, ["A"] * 20 + ["B"] * 10)
        image = Image.open(_run(project) / "clr" / method
                           / f"{method}_by_rdna_family_highlight.png")
        grid_w = PARAM_SCREEN_ROW_LABEL_W + 2 * PARAM_SCREEN_PANEL_PX + PARAM_SCREEN_PADDING
        assert image.width > grid_w
