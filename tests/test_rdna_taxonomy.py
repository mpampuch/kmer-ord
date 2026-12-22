"""Read-level rDNA taxonomy built from rDNA-miner's raw DECIPHER and mapping tables.

Each test covers one defect of the table rDNA-miner compiles itself:
the SILVA genus column, the missing confidence threshold, organellar rRNA
reported as Bacteria, and the text sort that picks a contig's SSU fragment.
"""

import pandas as pd
import pytest

from kmer_ord.io.run_rdna import (
    FEATURE_COLUMNS,
    compile_read_taxonomy,
    run_rdna_miner,
)

PR2_RANKS = ["root", "domain", "supergroup", "division", "subdivision",
             "class", "order", "family", "genus", "species"]
SILVA_RANKS = ["root", "domain", "phylum", "class", "order", "family", "genus", "species"]


def _row(query, taxa, conf, ranks):
    """One decipher_*.tsv row, laid out as run-decipher.R writes it."""
    if not isinstance(conf, (list, tuple)):
        conf = [conf] * len(taxa)
    assert len(conf) == len(taxa)
    row = {"query": query}
    for index, rank in enumerate(ranks):
        row[f"{rank}_confidence"] = conf[index] if index < len(conf) else None
    for index, rank in enumerate(ranks):
        row[rank] = taxa[index] if index < len(taxa) else None
    row["taxon_long"] = ";".join(taxa)
    row["confidence_long"] = ";".join(str(value) for value in conf)
    return row


def pr2(query, taxa, conf):
    return _row(query, ["Root"] + taxa, conf, PR2_RANKS)


def silva(query, taxa, conf):
    return _row(query, ["Root"] + taxa, conf, SILVA_RANKS)


BACT_SILVA = ["Bacteria", "Bacteroidota", "Bacteroidia", "Flavobacteriales", "Crocinitomicaceae", "Fluviicola"]
BACT_PR2 = ["Bacteria", "FCB", "Bacteroidetes", "Bacteroidetes_X", "Bacteroidia",
            "Flavobacteriales", "Crocinitomicaceae", "Fluviicola", "Fluviicola_sp."]
ALGA_PR2 = ["Eukaryota", "Archaeplastida", "Chlorophyta", "Chlorophyta_X", "Chlorophyceae",
            "Sphaeropleales", "Sphaeropleales_X", "Nephrochlamys", "Nephrochlamys_subsolitaria"]
ALGA_SILVA = ["Eukaryota", "Archaeplastida", "Chloroplastida", "Chlorophyta", "Chlorophyceae",
              "Sphaeropleales", "Monoraphidium"]
FUNGUS_PR2 = ["Eukaryota", "Obazoa", "Opisthokonta", "Fungi", "Chytridiomycota",
              "Rhizophydiales", "Rhizophydiales_X", "Rhizophydiales_XX", "Rhizophydiales_XX_sp."]


def _mapping(rows):
    return pd.DataFrame(rows, columns=["QNAME", "FLAG", "RNAME", "POS", "MAPQ"])


def _compile(pr2_rows, silva_rows, mapping_rows, **kwargs):
    table = compile_read_taxonomy(
        pd.DataFrame(pr2_rows), pd.DataFrame(silva_rows), _mapping(mapping_rows), **kwargs)
    return table.set_index("sequence_id")


def _blank(value):
    return pd.isna(value) or value == ""


def test_silva_genus_is_the_genus_not_the_family():
    query = "contig_1_SSU_rRNA_bacteria TopHit_100_1624"
    table = _compile(
        [pr2(query, BACT_PR2, 57.0)],
        [silva(query, BACT_SILVA, 88.7)],
        [("read_1", 0, "contig_1", 1, 60)],
    )
    row = table.loc["read_1"]
    assert row["rdna_taxonomy_source"] == "silva"
    assert row["rdna_family"] == "Crocinitomicaceae"
    assert row["rdna_genus"] == "Fluviicola"
    assert row["rdna_phylum"] == "Bacteroidota"
    assert row["rdna_origin"] == "cellular"


def test_ranks_below_the_confidence_threshold_are_blank():
    query = "contig_21_SSU_rRNA_eukarya TopHit_1_1800"
    conf = [98.3, 98.3, 98.3, 98.3, 98.3, 98.3, 98.3, 92.2, 40.7, 28.7]
    table = _compile(
        [pr2(query, ALGA_PR2, conf)],
        [silva(query, ALGA_SILVA, 94.0)],
        [("read_1", 0, "contig_21", 1, 60)],
    )
    row = table.loc["read_1"]
    assert row["rdna_taxonomy_source"] == "pr2"
    assert row["rdna_domain"] == "Eukaryota"
    assert row["rdna_phylum"] == "Chlorophyta"
    assert row["rdna_family"] == "Sphaeropleales_X"
    assert _blank(row["rdna_genus"])
    assert row["rdna_origin"] == "nuclear"


def test_threshold_is_adjustable():
    query = "contig_21_SSU_rRNA_eukarya TopHit_1_1800"
    conf = [98.3, 98.3, 98.3, 98.3, 98.3, 98.3, 98.3, 92.2, 40.7, 28.7]
    table = _compile(
        [pr2(query, ALGA_PR2, conf)],
        [silva(query, ALGA_SILVA, 94.0)],
        [("read_1", 0, "contig_21", 1, 60)],
        min_confidence=40,
    )
    assert table.loc["read_1", "rdna_genus"] == "Nephrochlamys"


def test_read_without_a_supported_domain_is_not_labelled():
    query = "contig_4_SSU_rRNA_eukarya TopHit_1_1733"
    table = _compile(
        [pr2(query, FUNGUS_PR2, [46.9, 46.9, 46.9, 46.9, 46.9, 24.4, 21.1, 21.1, 21.1, 21.1])],
        [silva(query, ALGA_SILVA, 52.2)],
        [("read_1", 0, "contig_4", 1, 60)],
    )
    assert "read_1" not in table.index
    assert list(table.reset_index().columns) == FEATURE_COLUMNS


def test_silva_mitochondria_is_a_eukaryotic_organelle_not_bacteria():
    query = "contig_24_SSU_rRNA_bacteria TopHit_1_1470"
    mito = ["Bacteria", "Pseudomonadota", "Alphaproteobacteria", "Rickettsiales",
            "Mitochondria", "Incertae Sedis_817"]
    bact = ["Bacteria", "PANNAM", "Proteobacteria", "Proteobacteria_X", "Deltaproteobacteria",
            "Myxococcales", "Sandaracinaceae", "Sandaracinaceae_X", "Sandaracinaceae_X_sp."]
    table = _compile(
        [pr2(query, bact, 10.7)],
        [silva(query, mito, 94.6)],
        [("read_1", 0, "contig_24", 1, 60)],
    )
    row = table.loc["read_1"]
    assert row["rdna_domain"] == "Eukaryota"
    assert row["rdna_origin"] == "mitochondrion"
    assert row["rdna_taxonomy_source"] == "silva"
    for rank in ("rdna_phylum", "rdna_class", "rdna_order", "rdna_family", "rdna_genus"):
        assert _blank(row[rank]), rank


def test_unsupported_silva_mitochondria_is_not_labelled_bacteria():
    query = "contig_8_SSU_rRNA_bacteria TopHit_1_1768"
    mito = ["Bacteria", "Pseudomonadota", "Alphaproteobacteria", "Rickettsiales",
            "Mitochondria", "Incertae Sedis_817"]
    pr2_mito = [f"{name}:mito" for name in
                ["Eukaryota", "Archaeplastida", "Streptophyta", "Streptophyta_X", "Embryophyceae",
                 "Embryophyceae_X", "Embryophyceae_XX", "Marchantia", "Marchantia_polymorpha"]]
    table = _compile(
        [pr2(query, pr2_mito, 2.7)],
        [silva(query, mito, 14.7)],
        [("read_1", 0, "contig_8", 1, 60)],
    )
    assert "read_1" not in table.index


def test_pr2_plastid_suffix_moves_to_the_origin_column():
    query = "contig_9_SSU_rRNA_bacteria TopHit_1_1493"
    plastid = [f"{name}:plas" for name in
               ["Eukaryota", "Archaeplastida", "Chlorophyta", "Chlorophyta_X", "Trebouxiophyceae",
                "Chlorellales", "Chlorellales_X", "Micractinium", "Micractinium_sp."]]
    chloroplast = ["Bacteria", "Cyanobacteriota", "Cyanobacteriia", "Chloroplast",
                   "Incertae Sedis_227", "Incertae Sedis_497"]
    conf = [91.4, 91.4, 91.4, 91.4, 91.4, 91.4, 91.4, 91.4, 58.6, 58.6]
    table = _compile(
        [pr2(query, plastid, conf)],
        [silva(query, chloroplast, 35.9)],
        [("read_1", 0, "contig_9", 1, 60)],
    )
    row = table.loc["read_1"]
    assert row["rdna_domain"] == "Eukaryota"
    assert row["rdna_origin"] == "plastid"
    assert row["rdna_phylum"] == "Chlorophyta"
    assert row["rdna_order"] == "Chlorellales"
    assert row["rdna_family"] == "Chlorellales_X"
    assert _blank(row["rdna_genus"])
    assert row["rdna_taxonomy_source"] == "pr2"


def test_supported_silva_chloroplast_backs_up_an_unsupported_pr2_call():
    query = "contig_9_SSU_rRNA_bacteria TopHit_1_1493"
    plastid = [f"{name}:plas" for name in ALGA_PR2]
    chloroplast = ["Bacteria", "Cyanobacteriota", "Cyanobacteriia", "Chloroplast",
                   "Incertae Sedis_227", "Incertae Sedis_497"]
    table = _compile(
        [pr2(query, plastid, 33.0)],
        [silva(query, chloroplast, [90, 90, 90, 90, 85.0, 20, 20])],
        [("read_1", 0, "contig_9", 1, 60)],
    )
    row = table.loc["read_1"]
    assert row["rdna_domain"] == "Eukaryota"
    assert row["rdna_origin"] == "plastid"
    assert row["rdna_taxonomy_source"] == "silva"
    assert _blank(row["rdna_phylum"])


def test_silva_eukaryote_call_keeps_the_domain_only():
    """SILVA eukaryote lineages are not rank-aligned, so only the domain is usable."""
    query = "contig_4_SSU_rRNA_eukarya TopHit_1_1733"
    table = _compile(
        [pr2(query, FUNGUS_PR2, 46.9)],
        [silva(query, ALGA_SILVA, 80.0)],
        [("read_1", 0, "contig_4", 1, 60)],
    )
    row = table.loc["read_1"]
    assert row["rdna_domain"] == "Eukaryota"
    assert row["rdna_taxonomy_source"] == "silva"
    for rank in ("rdna_phylum", "rdna_class", "rdna_order", "rdna_family", "rdna_genus"):
        assert _blank(row[rank]), rank


def test_contig_is_labelled_from_its_longest_ssu_fragment():
    """A text sort ranks '83.6…' above '100;…' and ignores fragment length."""
    short = "contig_4_SSU_rRNA_eukarya TopHit_7939_8001"
    long_ = "contig_4_SSU_rRNA_eukarya TopHit_1_1733"
    table = _compile(
        [pr2(short, FUNGUS_PR2, 83.6), pr2(long_, ALGA_PR2, 100)],
        [silva(short, ALGA_SILVA, 84.2), silva(long_, ALGA_SILVA, 100)],
        [("read_1", 0, "contig_4", 1, 60)],
    )
    assert table.loc["read_1", "rdna_class"] == "Chlorophyceae"


def test_equal_length_fragments_are_ranked_by_numeric_confidence():
    first = "contig_7_SSU_rRNA_bacteria TopHit_1_1500"
    second = "contig_7_SSU_rRNA_eukarya TopHit_2001_3500"
    table = _compile(
        [pr2(first, FUNGUS_PR2, 83.6), pr2(second, ALGA_PR2, 100)],
        [silva(first, ALGA_SILVA, 84.2), silva(second, ALGA_SILVA, 100)],
        [("read_1", 0, "contig_7", 1, 60)],
    )
    assert table.loc["read_1", "rdna_class"] == "Chlorophyceae"


def test_read_takes_the_contig_of_its_primary_alignment():
    bact = "contig_1_SSU_rRNA_bacteria TopHit_100_1624"
    alga = "contig_21_SSU_rRNA_eukarya TopHit_1_1800"
    table = _compile(
        [pr2(bact, BACT_PR2, 57.0), pr2(alga, ALGA_PR2, 98.0)],
        [silva(bact, BACT_SILVA, 88.7), silva(alga, ALGA_SILVA, 94.0)],
        [
            ("read_1 extra", 2048, "contig_21", 1, 60),
            ("read_1 extra", 0, "contig_1", 1, 60),
            ("read_2", 16, "contig_21", 1, 60),
            ("read_3", 256, "contig_21", 1, 0),
        ],
    )
    assert table.loc["read_1", "rdna_domain"] == "Bacteria"
    assert table.loc["read_2", "rdna_domain"] == "Eukaryota"
    assert "read_3" not in table.index
    assert table.index.is_unique


def test_one_database_alone_is_enough():
    query = "contig_1_SSU_rRNA_bacteria TopHit_100_1624"
    table = _compile(
        [],
        [silva(query, BACT_SILVA, 88.7)],
        [("read_1", 0, "contig_1", 1, 60)],
    )
    assert table.loc["read_1", "rdna_genus"] == "Fluviicola"


def _write_raw(raw, stem="reads"):
    bact = "contig_1_SSU_rRNA_bacteria TopHit_100_1624"
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([pr2(bact, BACT_PR2, 57.0)]).to_csv(raw / "decipher_pr2.tsv", sep="\t", index=False)
    pd.DataFrame([silva(bact, BACT_SILVA, 88.7)]).to_csv(raw / "decipher_silva.tsv", sep="\t", index=False)
    (raw / "mapping").mkdir()
    mapping = _mapping([("read_1", 0, "contig_1", 1, 60)])
    mapping["CIGAR"] = "10M"
    mapping.to_csv(raw / "mapping" / f"{stem}_mapping.tsv", sep="\t", index=False)
    # rDNA-miner's own table carries the family in the genus column.
    (raw / "taxonomy").mkdir()
    (raw / "taxonomy" / f"{stem}_taxa_ssu_reads.tsv").write_text(
        "QNAME\tgenus_confidence\tdomain_clean\tphylum\tclass\torder\tfamily\tgenus\ttaxonomy_source\n"
        "read_1\t88.7\tBacteria\tBacteroidota\tBacteroidia\tFlavobacteriales\t"
        "Crocinitomicaceae\tCrocinitomicaceae\tsilva\n",
        encoding="utf-8",
    )


def test_run_rdna_miner_builds_features_from_the_raw_tables(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "kmer_ord.io.run_rdna.run_logged_command",
        lambda cmd, check=False, verbose=False, keep=None: 0,
    )
    raw = tmp_path / "raw"
    _write_raw(raw)
    result = run_rdna_miner(
        input_file=tmp_path / "reads.fasta",
        output_dir=raw,
        feature_file=tmp_path / "features.tsv",
    )
    features = pd.read_csv(result, sep="\t", dtype=str, keep_default_na=False)
    assert list(features.columns) == FEATURE_COLUMNS
    assert "rdna_origin" in FEATURE_COLUMNS
    row = features.iloc[0]
    assert row["sequence_id"] == "read_1"
    assert row["rdna_genus"] == "Fluviicola"
    assert row["rdna_origin"] == "cellular"


def test_run_rdna_miner_passes_the_threshold(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "kmer_ord.io.run_rdna.run_logged_command",
        lambda cmd, check=False, verbose=False, keep=None: 0,
    )
    raw = tmp_path / "raw"
    _write_raw(raw)
    result = run_rdna_miner(
        input_file=tmp_path / "reads.fasta",
        output_dir=raw,
        feature_file=tmp_path / "features.tsv",
        min_confidence=95,
    )
    assert result is None
    assert not (tmp_path / "features.tsv").exists()


@pytest.mark.parametrize("bad", [-1, 101])
def test_threshold_outside_0_to_100_is_rejected(bad):
    with pytest.raises(ValueError, match="min_confidence"):
        compile_read_taxonomy(pd.DataFrame(), pd.DataFrame(), _mapping([]), min_confidence=bad)
