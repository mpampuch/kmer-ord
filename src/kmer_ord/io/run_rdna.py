#src/kmer_ord/io/run_rdna.py
import re
from pathlib import Path
import pandas as pd
from kmer_ord.system.env_manager import RDNA_ENV
from kmer_ord.utils.logging_utils import run_logged_command, section, warn, info

# Stage rules look like "[1/7] Run Barrnap". The other child lines are
# command invocations, path checks, and the artifact dump.
_STAGE_RULE = re.compile(r"\[\d+/\d+\]")
_RDNA_ALERT = ("terminat", "no rdna", "warn", "error", "traceback")


def _rdna_summary_line(line: str) -> bool:
    if _STAGE_RULE.search(line):
        return True
    lowered = line.lower()
    return any(token in lowered for token in _RDNA_ALERT)

# One chosen row comes from either SILVA or PR2. Class through genus already
# share names. PR2 division is the phylum equivalent, so it fills rdna_phylum.
# Supergroup and subdivision exist only in PR2. rdna_origin says which genome
# the rRNA gene is on, so organelle and nuclear reads share rank names.
FEATURE_COLUMNS = [
    "sequence_id",
    "rdna_domain",
    "rdna_supergroup",
    "rdna_phylum",
    "rdna_subdivision",
    "rdna_class",
    "rdna_order",
    "rdna_family",
    "rdna_genus",
    "rdna_origin",
    "rdna_taxonomy_source",
]

# DECIPHER IdTaxa confidence below which a rank is left blank. rDNA-miner runs
# IdTaxa with threshold=0 and filters nothing, so it reports every rank of
# every call. 60 is the IdTaxa default.
DEFAULT_MIN_CONFIDENCE = 60.0

# Rank order after "Root" in each training set's lineage string. SILVA has no
# species level, so its last element is the genus.
PR2_RANKS = ["domain", "supergroup", "division", "subdivision",
             "class", "order", "family", "genus", "species"]
SILVA_RANKS = ["domain", "phylum", "class", "order", "family", "genus"]

# PR2 marks organellar rRNA with a suffix on every rank (Chlorophyta:plas).
PR2_ORGANELLE_SUFFIXES = {
    "nucl": "nucleomorph",
    "plas": "plastid",
    "apic": "apicoplast",
    "chrom": "chromatophore",
    "mito": "mitochondrion",
}
# SILVA files organellar 16S inside Bacteria: Rickettsiales;Mitochondria and
# Cyanobacteriia;Chloroplast. Such a call is a eukaryotic organelle.
SILVA_ORGANELLE_TAXA = {
    "Mitochondria": "mitochondrion",
    "Chloroplast": "plastid",
}

_TOP_HIT_SPAN = re.compile(r"TopHit_(\d+)_(\d+)")
_COORD_SPAN = re.compile(r":(\d+)-(\d+)\(")


def _series_or_na(df: pd.DataFrame, column: str) -> pd.Series:
    """A source rank, or all-missing when that database did not emit the column."""
    if column in df.columns:
        return df[column]
    return pd.Series(pd.NA, index=df.index, dtype="object")


def _blank(series: pd.Series) -> pd.Series:
    text = series.astype("string")
    return text.isna() | text.str.strip().eq("")


def unify_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Map SILVA and PR2 rows onto one rank list.

    Use SILVA phylum. Use PR2 division when that database was chosen, or when
    phylum is empty (older PR2-only tables have division and no taxonomy_source).
    """
    phylum = _series_or_na(df, "phylum")
    division = _series_or_na(df, "division")
    source = _series_or_na(df, "taxonomy_source")
    use_division = source.astype("string").str.strip().eq("pr2").fillna(False) | _blank(phylum)
    rdna_phylum = division.where(use_division, phylum)

    unified = pd.DataFrame({
        "sequence_id": df["sequence_id"],
        "rdna_domain": _series_or_na(df, "domain_clean"),
        "rdna_supergroup": _series_or_na(df, "supergroup"),
        "rdna_phylum": rdna_phylum,
        "rdna_subdivision": _series_or_na(df, "subdivision"),
        "rdna_class": _series_or_na(df, "class"),
        "rdna_order": _series_or_na(df, "order"),
        "rdna_family": _series_or_na(df, "family"),
        "rdna_genus": _series_or_na(df, "genus"),
        "rdna_origin": _series_or_na(df, "origin_type").replace(PR2_ORGANELLE_SUFFIXES),
        "rdna_taxonomy_source": source,
    })
    return unified.loc[:, FEATURE_COLUMNS]


def _split_call(row):
    """Lineage and confidences of one DECIPHER row, without the Root element."""
    taxon_long = row.get("taxon_long")
    confidence_long = row.get("confidence_long")
    if not isinstance(taxon_long, str) or not isinstance(confidence_long, str):
        return [], []
    taxa = [name.strip() for name in taxon_long.split(";")][1:]
    conf = []
    for value in confidence_long.split(";")[1:]:
        try:
            conf.append(float(value))
        except ValueError:
            conf.append(float("nan"))
    n = min(len(taxa), len(conf))
    return taxa[:n], conf[:n]


def _supported(taxa, conf, min_confidence):
    """Leading ranks whose confidence reaches the threshold."""
    kept = []
    for name, value in zip(taxa, conf):
        if not value >= min_confidence:  # NaN fails too
            break
        kept.append(name)
    return kept


def _pr2_call(row, min_confidence):
    taxa, conf = _split_call(row)
    if not taxa:
        return None
    domain, _, suffix = taxa[0].partition(":")
    origin = PR2_ORGANELLE_SUFFIXES.get(suffix)
    if origin is None:
        origin = "nuclear" if domain == "Eukaryota" else "cellular"
    names = [name.partition(":")[0] for name in _supported(taxa, conf, min_confidence)]
    return {
        "source": "pr2",
        "domain": domain,
        "domain_confidence": conf[0],
        "origin": origin,
        "ranks": dict(zip(PR2_RANKS, names)),
    }


def _silva_call(row, min_confidence):
    taxa, conf = _split_call(row)
    if not taxa:
        return None
    kept = _supported(taxa, conf, min_confidence)
    for index, name in enumerate(taxa):
        if name in SILVA_ORGANELLE_TAXA:
            # The evidence for "organelle" is the confidence at this element.
            # SILVA has no host lineage below it, so only the domain is kept.
            return {
                "source": "silva",
                "domain": "Eukaryota",
                "domain_confidence": conf[index],
                "origin": SILVA_ORGANELLE_TAXA[name],
                "ranks": {"domain": "Eukaryota"} if len(kept) > index else {},
            }
    if taxa[0] == "Eukaryota":
        # SILVA eukaryote lineages are clade lists of varying depth, not the
        # phylum-to-genus ranks the columns name. Only the domain is usable.
        ranks = {"domain": "Eukaryota"} if kept else {}
        origin = "nuclear"
    else:
        ranks = dict(zip(SILVA_RANKS, kept))
        origin = "cellular"
    return {
        "source": "silva",
        "domain": taxa[0],
        "domain_confidence": conf[0],
        "origin": origin,
        "ranks": ranks,
    }


def _confidence_key(call):
    value = call["domain_confidence"]
    return value if value == value else float("-inf")


def _ordered_calls(pr2_call, silva_call):
    """Both databases' calls, preferred first.

    SILVA owns Bacteria and Archaea, PR2 owns Eukaryota. When the two disagree
    on the domain, the higher domain confidence goes first.
    """
    calls = [call for call in (pr2_call, silva_call) if call is not None]
    if len(calls) < 2:
        return calls
    if pr2_call["domain"] == silva_call["domain"]:
        if pr2_call["domain"] in {"Bacteria", "Archaea"}:
            return [silva_call, pr2_call]
        if pr2_call["domain"] == "Eukaryota":
            return [pr2_call, silva_call]
    pr2_conf, silva_conf = _confidence_key(pr2_call), _confidence_key(silva_call)
    if silva_conf > pr2_conf:
        return [silva_call, pr2_call]
    if pr2_conf > silva_conf:
        return [pr2_call, silva_call]
    if pr2_call["domain"] == "Eukaryota":
        return [pr2_call, silva_call]
    return [silva_call, pr2_call]


def _contig_of(query: str) -> str:
    """Contig name from an SSU fragment header (rDNA-miner writes two forms)."""
    name = re.sub(r"_SSU.*", "", query).split()[0] if query.split() else query
    return re.sub(r":\d+-\d+\([+-]\)\|.*$", "", name)


def _fragment_length(query: str) -> int:
    match = _TOP_HIT_SPAN.search(query) or _COORD_SPAN.search(query)
    if not match:
        return 0
    start, end = int(match.group(1)), int(match.group(2))
    return abs(end - start) + 1


def _calls_by_query(df, parse, min_confidence):
    calls = {}
    if df is None or df.empty or "query" not in df.columns:
        return calls
    for row in df.to_dict("records"):
        query = row.get("query")
        if not isinstance(query, str):
            continue
        call = parse(row, min_confidence)
        if call is None:
            continue
        current = calls.get(query)
        # A repeated query keeps the stronger domain call.
        if current is None or _confidence_key(call) > _confidence_key(current):
            calls[query] = call
    return calls


def contig_taxonomy(pr2_df, silva_df, min_confidence=DEFAULT_MIN_CONFIDENCE):
    """One taxonomy call per contig, or None when no rank is supported.

    A contig can carry several SSU fragments (split genes, partial copies,
    hits of more than one Rfam model). The longest fragment labels the contig,
    because a short fragment can score a high confidence on little sequence.
    Equal lengths are ranked by domain confidence, compared as numbers.
    """
    pr2_calls = _calls_by_query(pr2_df, _pr2_call, min_confidence)
    silva_calls = _calls_by_query(silva_df, _silva_call, min_confidence)
    best = {}
    for query in sorted(set(pr2_calls) | set(silva_calls)):
        ordered = _ordered_calls(pr2_calls.get(query), silva_calls.get(query))
        key = (_fragment_length(query), _confidence_key(ordered[0]))
        contig = _contig_of(query)
        if contig not in best or key > best[contig][0]:
            best[contig] = (key, ordered)
    return {
        contig: next((call for call in ordered if call["ranks"]), None)
        for contig, (_key, ordered) in best.items()
    }


def compile_read_taxonomy(pr2_df, silva_df, mapping, min_confidence=DEFAULT_MIN_CONFIDENCE):
    """Read-level taxonomy from rDNA-miner's DECIPHER tables and read mapping.

    Replaces the table rDNA-miner compiles itself, which has four defects:
    the genus of a SILVA call is its family, ranks are reported at any
    confidence, mitochondrial and plastid rRNA classified by SILVA is called
    Bacteria, and a contig's SSU fragment is chosen by a text sort of the
    confidence string.

    A read takes the call of the contig its primary alignment is on. Reads on
    a contig without a supported domain are left out, as are reads on contigs
    without an SSU hit. Ranks below `min_confidence` are blank.
    """
    if not 0 <= min_confidence <= 100:
        raise ValueError(f"min_confidence must be between 0 and 100, got {min_confidence}")

    contigs = contig_taxonomy(pr2_df, silva_df, min_confidence)

    flags = pd.to_numeric(mapping["FLAG"], errors="coerce").fillna(4).astype(int)
    # 0x4 unmapped, 0x100 secondary, 0x800 supplementary.
    primary = mapping.loc[(flags & 0x904) == 0, ["QNAME", "RNAME"]].copy()
    primary["sequence_id"] = primary["QNAME"].astype(str).str.split().str[0]
    primary = primary.drop_duplicates(subset="sequence_id", keep="first")

    records = []
    for sequence_id, contig in zip(primary["sequence_id"], primary["RNAME"]):
        call = contigs.get(contig)
        if call is None:
            continue
        ranks = call["ranks"]
        records.append({
            "sequence_id": sequence_id,
            "rdna_domain": ranks.get("domain"),
            "rdna_supergroup": ranks.get("supergroup"),
            "rdna_phylum": ranks.get("phylum", ranks.get("division")),
            "rdna_subdivision": ranks.get("subdivision"),
            "rdna_class": ranks.get("class"),
            "rdna_order": ranks.get("order"),
            "rdna_family": ranks.get("family"),
            "rdna_genus": ranks.get("genus"),
            "rdna_origin": call["origin"],
            "rdna_taxonomy_source": call["source"],
        })
    table = pd.DataFrame.from_records(records, columns=FEATURE_COLUMNS)
    table.attrs["primary_reads"] = len(primary)
    table.attrs["contigs_with_ssu"] = len(contigs)
    table.attrs["contigs_unsupported"] = sum(call is None for call in contigs.values())
    return table


def _read_table(path):
    if path is None or not Path(path).exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, sep="\t")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _raw_tables(output_dir: Path, stem: str):
    """rDNA-miner's DECIPHER tables and mapping, or None when they are absent."""
    pr2_file = output_dir / "decipher_pr2.tsv"
    silva_file = output_dir / "decipher_silva.tsv"
    mapping_file = output_dir / "mapping" / f"{stem}_mapping.tsv"
    if not mapping_file.exists():
        found = sorted((output_dir / "mapping").glob("*_mapping.tsv"))
        mapping_file = found[0] if len(found) == 1 else None
    if mapping_file is None or not (pr2_file.exists() or silva_file.exists()):
        return None
    return pr2_file, silva_file, mapping_file


def run_rdna_miner(
    input_file,
    output_dir,
    feature_file,
    threads=1,
    platform="auto",
    db_dir=None,
    rfam_db=None,
    pr2_db=None,
    silva_db=None,
    force=False,
    verbose=False,
    min_confidence=DEFAULT_MIN_CONFIDENCE,
):
    """
    Run rDNA-miner (barrnap -> Flye assembly -> Rfam/cmscan -> DECIPHER ->
    minimap2 back-mapping) inside its dedicated conda environment, then
    condense its per-read taxonomy table into a clean sequence_id-keyed
    feature TSV at `feature_file`.

    rDNA-miner is a multi-tool external pipeline (barrnap, Flye, Infernal,
    R/DECIPHER) with more failure surface than Tiara's single classifier, so
    unlike Tiara this does not raise on failure: a broken run logs a warning
    and returns None, letting the rest of the kmer-ord pipeline continue
    without rDNA features rather than aborting the whole project run.

    Database paths are forwarded only when set. rDNA-miner otherwise uses
    RDNA_MINER_DB, then ~/.rdna-miner/db. `force` is rdna-miner's own
    --force, so a rerun also rebuilds cached steps under the raw directory.

    The feature table is built here from rDNA-miner's DECIPHER tables and
    read mapping (see compile_read_taxonomy), not from the read table
    rDNA-miner compiles. Ranks with an IdTaxa confidence below
    `min_confidence` are blank.
    """
    section("Running rDNA-miner on reads...")
    input_file = Path(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = ["conda", "run", "--no-capture-output", "-n", RDNA_ENV, "rdna-miner", "long-read",
           "-i", str(input_file),
           "-o", str(output_dir),
           "-t", str(threads),
           "-p", platform]
    # Omit unset paths so rDNA-miner keeps its own default resolution.
    if db_dir is not None:
        cmd += ["--db-dir", str(db_dir)]
    if rfam_db is not None:
        cmd += ["--rfam-db", str(rfam_db)]
    if pr2_db is not None:
        cmd += ["--pr2-db", str(pr2_db)]
    if silva_db is not None:
        cmd += ["--silva-db", str(silva_db)]
    if force:
        cmd.append("--force")

    # The summary filter hides command lines. Remember the last child line so
    # a failure that did not match an alert still names what went wrong.
    tail = {"last": None, "showed_alert": False}

    def keep(line: str) -> bool:
        stripped = line.strip()
        if stripped:
            tail["last"] = stripped
        showed = _rdna_summary_line(line)
        if showed and any(token in line.lower() for token in _RDNA_ALERT):
            tail["showed_alert"] = True
        return showed

    code = run_logged_command(cmd, verbose=verbose, keep=keep)
    if code != 0:
        message = "rDNA-miner failed; continuing without rDNA features."
        if not verbose and not tail["showed_alert"] and tail["last"]:
            message = f"{message} {tail['last']}"
        warn(message)
        return None

    raw = _raw_tables(output_dir, input_file.stem)
    if raw is not None:
        pr2_file, silva_file, mapping_file = raw
        mapping = _read_table(mapping_file)
        if mapping.empty:
            warn("rDNA-miner found no rDNA reads; continuing without rDNA features.")
            return None
        df = compile_read_taxonomy(
            _read_table(pr2_file), _read_table(silva_file), mapping, min_confidence=min_confidence)
        info(f"rDNA-miner: {df.attrs['contigs_unsupported']} of {df.attrs['contigs_with_ssu']} "
             f"contigs with an SSU hit have no rank at confidence >= {min_confidence:g}; "
             f"{df.attrs['primary_reads'] - len(df)} of {df.attrs['primary_reads']} mapped rDNA reads "
             "are left unlabelled.")
        if df.empty:
            warn("rDNA-miner assigned no taxonomy at confidence >= "
                 f"{min_confidence:g}; continuing without rDNA features.")
            return None
    else:
        # Older rDNA-miner layouts without the DECIPHER tables or the mapping.
        # Its own read table is all there is, and it cannot be corrected.
        taxonomy_file = output_dir / "taxonomy" / f"{input_file.stem}_taxa_ssu_reads.tsv"
        if not taxonomy_file.exists():
            warn(f"rDNA-miner produced no read-level taxonomy table ({taxonomy_file} missing); "
                 "continuing without rDNA features.")
            return None

        df = pd.read_csv(taxonomy_file, sep="\t")
        if df.empty:
            warn("rDNA-miner found no rDNA reads; continuing without rDNA features.")
            return None

        warn("rDNA-miner's DECIPHER tables or read mapping are missing, so its own read table is "
             "used as is: no confidence threshold, SILVA genus and organelle calls uncorrected.")
        df["sequence_id"] = df["QNAME"].astype(str).str.split().str[0]
        # That table keeps supplementary alignments, so a read can carry two
        # rows. Keep the higher-confidence one so sequence_id stays unique.
        df = df.sort_values("genus_confidence", ascending=False).drop_duplicates(
            subset="sequence_id", keep="first")
        df = unify_taxonomy(df)

    feature_file = Path(feature_file)
    feature_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(feature_file, sep="\t", index=False)

    info(f"rDNA-miner: {len(df)} reads assigned taxonomy -> {feature_file}")
    return feature_file
