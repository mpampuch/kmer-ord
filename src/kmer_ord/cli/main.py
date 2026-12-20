# src/kmer_ord/cli/main.py
import typer
import click
from pathlib import Path
from typing import List, Optional
import platform
import datetime

from kmer_ord.workflow.context import Context
from kmer_ord.workflow.runner import Runner
from kmer_ord.utils.logging_utils import section, info, warn, console
from kmer_ord.utils.run_session import available_cpus, logged_run
from kmer_ord.cli.setup import setup_app
from kmer_ord.cli.rdna_db import rdna_db_app
from kmer_ord.utils.threading import set_global_threads

def _existing_db_dir(kw):
    """Folder of the database a command reads, or None when it is missing.

    The run log lives beside the database. A mistyped --db must not create
    that folder just to hold the log of a command that is about to fail.
    """
    db_path = Path(kw["db_path"])
    return db_path.parent if db_path.exists() else None


app = typer.Typer(add_completion=False,
                  context_settings={"help_option_names": ["-h", "--help"]})

app.add_typer(setup_app)
app.add_typer(rdna_db_app, name="rdna-db", rich_help_panel="Installation")

# click.Choice treats the whole argv token as one value, so --dr umap,tsne
# never reaches the .split(",") in the commands. Validate each token instead.
_DR_METHOD_NAMES = ("umap", "tsne", "pca", "trimap", "pacmap", "localmap", "all")


class CommaSeparatedDrMethods(click.ParamType):
    """One DR method, a comma-separated list, or 'all'."""

    name = "dr_methods"

    def __init__(self, choices):
        self._choice = click.Choice(list(choices), case_sensitive=False)

    def convert(self, value, param, ctx):
        if value is None:
            return value
        text = str(value)
        parts = [part.strip() for part in text.split(",")]
        if not parts or any(part == "" for part in parts):
            allowed = ", ".join(repr(name) for name in self._choice.choices)
            self.fail(
                f"'{value}' must be one or more of {allowed}, separated by commas",
                param,
                ctx,
            )
        for part in parts:
            self._choice.convert(part, param, ctx)
        # Callers still split this string themselves.
        return text

    def get_metavar(self, param, ctx=None):
        return "METHOD[,METHOD,...]"


_DR_METHODS = CommaSeparatedDrMethods(_DR_METHOD_NAMES)
_DR_METHOD_HELP = (
    "Dimensionality reduction method, a comma-separated list, or 'all': "
    "'umap', 'tsne', 'pca', 'trimap', 'pacmap', 'localmap'"
)
_PCA_PRE_METHODS = click.Choice(["pca", "ipca"])
_PCA_PRE_METHOD_HELP = (
    "PCA algorithm for --pca-pre: 'pca' (exact, more RAM) or "
    "'ipca' (incremental/batched, low RAM)"
)
_PCA_PRE_BATCH_SIZE_HELP = (
    "IncrementalPCA batch size (used only with --pca-pre-method ipca). "
    "Default: max(2048, 5 * n_components)."
)
_DR_ON_FAILURE = click.Choice(["continue", "abort"], case_sensitive=False)
_DR_ON_FAILURE_HELP = (
    "What to do when a DR method fails. "
    "'continue' (default) skips that method and runs the rest; "
    "the run still fails if every method fails. "
    "'abort' stops the pipeline immediately and exits non-zero."
)
_SCREEN_VALUES1_HELP = (
    "Explicit axis-1 values per method: 'method=v1,v2,...' or 'all=v1,v2,...'. "
    "Repeat the flag, or join several with ';' "
    "('localmap=10,25,50;pacmap=10,50,100'). A named list overrides 'all'."
)
_SCREEN_VALUES2_HELP = (
    "Explicit axis-2 values per method: 'method=v1,v2,...' or 'all=v1,v2,...'. "
    "Repeat the flag, or join several with ';' "
    "('localmap=0.1,0.5,1.0;pacmap=0.5,1.0,2.0'). A named list overrides 'all'."
)
_SCREEN_RANGE1_HELP = (
    "Axis-1 range for auto-generated grids: 'method=min,max' or 'all=min,max'. "
    "Repeat the flag, or join several with ';' "
    "('localmap=10,100;pacmap=20,80'). A named range overrides 'all'."
)
_SCREEN_RANGE2_HELP = (
    "Axis-2 range for auto-generated grids: 'method=min,max' or 'all=min,max'. "
    "Repeat the flag, or join several with ';' "
    "('localmap=0.1,1.0;pacmap=0.5,2.0'). A named range overrides 'all'."
)
_SCREEN_GRID_HELP = (
    "Grid size for auto-generated screens. 'N' or 'NxM' applies to every method. "
    "'method=NxM;method=NxM' sets only those methods; others keep their default grid. "
    "'all=5x4;localmap=3x3' overrides that default per method."
)
# A bool Typer option would also create --no-preserve-fastq. This choice
# accepts only the words true and false.
_PRESERVE_FASTQ = click.Choice(["true", "false"], case_sensitive=False)
_PRESERVE_FASTQ_HELP = (
    "Store FASTQ quality scores in the SQLite database so bins can be exported as FASTQ. "
    "'true' (default) keeps the scores. 'false' leaves them empty and the database smaller. "
    "FASTA inputs have no quality scores either way."
)


def _preserve_fastq_option():
    return typer.Option(
        "true",
        "--preserve-fastq",
        click_type=_PRESERVE_FASTQ,
        help=_PRESERVE_FASTQ_HELP,
    )


def _preserve_fastq_enabled(value: str) -> bool:
    return str(value).lower() == "true"


def _existing_rdna_dir(flag: str, help_text: str):
    """Directory option that must already exist. Checked before conda runs."""
    return typer.Option(
        None,
        flag,
        exists=True,
        file_okay=False,
        dir_okay=True,
        help=help_text,
    )


def _validate_pca_pre_flags(pca_pre: bool, keep_pcs, keep_variance) -> None:
    """Fail fast at the CLI. Without this check a missing PCA setting only
    surfaces hours into the pipeline, when MatrixPreprocessing reaches the
    PCA step."""
    if pca_pre and keep_pcs is None and keep_variance is None:
        raise typer.BadParameter(
            "--pca-pre requires either --keep-pcs or --keep-variance"
        )


_SCREEN_TO_DB_HELP = (
    "Also write the parameter-screen embeddings into the database (indexed, about 115 bytes per read per version). Without it the binner reads them from the screen TSV files."
)


def _screen_flag_is_set(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return any(str(item).strip() for item in value)


def _validate_screen_flags(
    values1,
    values2,
    range1,
    range2,
    grid=None,
    *,
    screen_params: bool = False,
    dr_methods: str = "",
    method_flag: str = "--dr",
) -> None:
    """Fail fast at the CLI. A spec without method= is accepted by Typer
    and then ignored when the grid is built, so the screen runs on the
    default range. Grid strings are checked here for the same reason.

    Screen settings do nothing unless --screen_params is set. A setting that
    names a method outside the methods actually run is reported, not dropped
    silently.
    """
    from kmer_ord.dr.screen_grid import named_screen_methods, validate_screen_specs

    try:
        validate_screen_specs(
            values1=values1,
            values2=values2,
            range1=range1,
            range2=range2,
            grid=grid,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    given = [
        flag
        for flag, value in (
            ("--screen_values1", values1),
            ("--screen_values2", values2),
            ("--screen_range1", range1),
            ("--screen_range2", range2),
            ("--screen_grid", grid),
        )
        if _screen_flag_is_set(value)
    ]
    if not given:
        return
    if not screen_params:
        raise typer.BadParameter(f"{', '.join(given)} require --screen_params")

    requested = [part.strip().lower() for part in dr_methods.split(",") if part.strip()]
    # --dr all runs every method, including every one a screen spec can name.
    if "all" in requested:
        return
    running = set(requested)
    unused = [
        method
        for method in named_screen_methods(
            values1=values1,
            values2=values2,
            range1=range1,
            range2=range2,
            grid=grid,
        )
        if method not in running
    ]
    if unused:
        shown = ", ".join(unused)
        running_shown = ", ".join(requested)
        warn(
            f"Screen settings for {shown} will not be used; "
            f"{method_flag} is {running_shown}."
        )


#----- header util

def print_header(start_time):
    from importlib.metadata import version
    v = version("kmer-ord")
    console.print()
    console.rule(style='none')
    console.print(f"  kmer-ord  v{v}", style="bold", highlight=False)
    console.print("  Pipeline for projecting kmer profiles in lower dimensional space",highlight=False)
    console.rule(style='none')
    console.print(
        f"  Started  {start_time.isoformat(timespec='seconds')}    "
        f"Python {platform.python_version()}",
        style="dim", highlight=False,
    )
    console.print()


def _print_artifacts(context):
    base = context.output_dir.parent

    def rel(p):
        try:
            return Path(p).relative_to(base)
        except ValueError:
            return Path(p)

    console.rule("output", style="none")

    for name, path in context.artifacts.items():

        # -------------------------
        # list artifacts
        # -------------------------
        if isinstance(path, list):

            # single item -> inline
            if len(path) == 1:
                console.print(
                    f"  {name:<28}  {rel(path[0])}",
                    style="none",
                    markup=False,
                    highlight=False,)

            # multiple items -> multiline
            else:
                console.print(
                    f"  {name}",
                    style="none",
                    markup=False,
                    highlight=False,)

                for p in path:
                    console.print(
                        f"      {rel(p)}",
                        style="none",
                        markup=False,
                        highlight=False,)

 
        # scalar artifacts
        # -------------------------
        else:
            console.print(
                f"  {name:<28}  {rel(path)}",
                style="none",
                markup=False,
                highlight=False,
            )

    console.rule(style="none")


def _print_footer(start_time):
    end_time = datetime.datetime.now()
    duration = end_time - start_time
    total = duration.total_seconds()
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    runtime = f"{int(h):02d}:{int(m):02d}:{int(s):02d}"
    console.print(
        f"  Finished  {end_time.isoformat(timespec='seconds')}    Runtime  {runtime}",
        style="none", highlight=False,
    )
    console.print()


def format_timedelta(td: "datetime.timedelta") -> str:
    total_seconds = td.total_seconds()
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = int((seconds - int(seconds)) * 1000)
    return f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}.{milliseconds:03d}"


# -----------------------------
# Pipeline
# -----------------------------
#@app.command("ordinate", rich_help_panel="Pipeline")
@app.command("project", rich_help_panel="Pipeline")
@logged_run("project", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def run_pipeline(
    input: Path = typer.Option(..., "-i","--input", help="Input fasta/fastq file (can be gzipped)"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory"),
    force: bool = typer.Option(False, "-f","--force", help="Force recomputation even if outputs exist"),
    preserve_fastq: str = _preserve_fastq_option(),
    kmer_length: int = typer.Option(6,"-k", "--kmer", help="K-mer length"),
    threads: int = typer.Option(4, "-t","--threads", help="Number of threads"),

    # --- DR options ---
    dr_methods: str = typer.Option(
        "umap", "--dr", click_type=_DR_METHODS, metavar="METHOD[,METHOD,...]", help=_DR_METHOD_HELP
    ),
    scale: str = typer.Option("auto", "-s","--scale", help="Dataset scale presets for DR hyperparameters (auto, small, medium, large, default)"),
    normalisation: str = typer.Option("clr", "--norm", help="Normalization method (raw, relative, log, clr, zscore)"),
    dims: int = typer.Option(2, "-d","--dims", help="Embedding dimensions"),
    pca_pre: bool = typer.Option(False, "--pca-pre", help="Apply PCA before DR"),
    keep_pcs: int = typer.Option(None,"--keep-pcs", help="Number of principal components to retain"),
    keep_variance: float = typer.Option(None,"--keep-variance",help="Variance threshold for PCA (e.g. 0.9)"),
    pca_pre_method: str = typer.Option("pca", "--pca-pre-method", click_type=_PCA_PRE_METHODS, help=_PCA_PRE_METHOD_HELP),
    pca_pre_batch_size: Optional[int] = typer.Option(None, "--pca-pre-batch-size", help=_PCA_PRE_BATCH_SIZE_HELP),
    screen_params: bool = typer.Option(False, "--screen_params", help="Run parameter screening for supported DR methods"),
    screen_values1: List[str] = typer.Option([], "--screen_values1", help=_SCREEN_VALUES1_HELP),
    screen_values2: List[str] = typer.Option([], "--screen_values2", help=_SCREEN_VALUES2_HELP),
    screen_range1: List[str] = typer.Option([], "--screen_range1", help=_SCREEN_RANGE1_HELP),
    screen_range2: List[str] = typer.Option([], "--screen_range2", help=_SCREEN_RANGE2_HELP),
    screen_grid: Optional[str] = typer.Option(None, "--screen_grid", help=_SCREEN_GRID_HELP),
    screen_to_db: bool = typer.Option(False, "--screen-to-db", help=_SCREEN_TO_DB_HELP),
    dr_on_failure: str = typer.Option(
        "continue", "--dr-on-failure", click_type=_DR_ON_FAILURE, help=_DR_ON_FAILURE_HELP
    ),

    # --- Tiara ---
    run_tiara: bool = typer.Option(False, "--tiara/--no-tiara", help="Run Tiara taxonomic classification and include results in the feature table (requires Tiara environment from kmer-ord setup)."),

    # --- rDNA-miner ---
    run_rdna: bool = typer.Option(False, "--rDNA/--no-rDNA", help="Run rDNA-miner (extract, assemble and classify rDNA reads) and include per-read taxonomy in the feature table (requires rDNA-miner environment from kmer-ord setup)."),
    rdna_platform: str = typer.Option("auto", "--rdna-platform", help="Sequencing platform for rDNA-miner (auto, ont, pacbio)"),
    rdna_db_dir: Optional[Path] = _existing_rdna_dir(
        "--rdna-db-dir",
        "rDNA-miner database directory (contains rfam/, pr2/, and silva/). Passed as rdna-miner --db-dir.",
    ),
    rdna_rfam_db: Optional[Path] = _existing_rdna_dir(
        "--rdna-rfam-db",
        "Override path to the Rfam database directory.",
    ),
    rdna_pr2_db: Optional[Path] = _existing_rdna_dir(
        "--rdna-pr2-db",
        "Override path to the PR2 database directory.",
    ),
    rdna_silva_db: Optional[Path] = _existing_rdna_dir(
        "--rdna-silva-db",
        "Override path to the SILVA database directory.",
    ),
    verbose: bool = typer.Option(
        False, "-v", "--verbose",
        help="Show full rDNA-miner and Tiara logs, and library progress from dimensionality reduction. The default is a short summary.",
    ),
):
    """
    [+] Projection pipeline:
    Convert sequences (FASTQ/FASTA) into k-mer feature space,
    compute sequence-level metrics, and generate a low-dimensional
    (2D/3D) embedding that captures geometric relationships in k-mer space.
    Results are stored in the database for dowstream exploration and annotation.
    | fastq -> fasta -> sequence stats -> kmer-counting -> [tiara] -> [rDNA] -> DR -> database |
    """
    _validate_pca_pre_flags(pca_pre, keep_pcs, keep_variance)
    _validate_screen_flags(
        screen_values1, screen_values2, screen_range1, screen_range2, screen_grid,
        screen_params=screen_params,
        dr_methods=dr_methods,
    )
    if screen_to_db and not screen_params:
        raise typer.BadParameter("--screen-to-db requires --screen_params")
    start_time = datetime.datetime.now()
    print_header(start_time)
    set_global_threads(threads)

    import numba
    info(f"Using {threads} threads / {numba.get_num_threads()} numba threads")

    info("loading packages")

    from kmer_ord.io.summary import calculate_stats
    from kmer_ord.workflow.operations import (
        FastqToFasta, FastaStats, KmerCount, KmerMetrics, Tiara, RDNAMiner, MatrixPreprocessing,
        DimensionalityReduction, FeatureMerge, SpatialiteDatabase)

    # script_name labels every row this run writes to benchmark_log.tsv,
    # so per-command results can be grouped/compared.
    context = Context(input, output_dir, force=force, threads=threads, script_name="project")

    method_list = [m.strip().lower() for m in dr_methods.split(",")]
    norm_list = [n.strip().lower() for n in normalisation.split(",")]

    operations = [
        FastqToFasta(),
        FastaStats(),
        KmerCount(kmer_length=kmer_length, threads=threads),
        KmerMetrics(chunksize=25000, cpus=threads),
    ]

    if run_tiara:
        info("Tiara classification enabled.")
        operations.append(Tiara(threads=threads, verbose=verbose))
    else:
        info("Tiara classification skipped (pass --tiara to enable).")

    if run_rdna:
        info("rDNA-miner classification enabled.")
        operations.append(RDNAMiner(
            threads=threads,
            platform=rdna_platform,
            db_dir=rdna_db_dir,
            rfam_db=rdna_rfam_db,
            pr2_db=rdna_pr2_db,
            silva_db=rdna_silva_db,
            verbose=verbose,
        ))
    else:
        info("rDNA-miner classification skipped (pass --rDNA to enable).")
        unused_rdna_flags = [
            name for name, value in (
                ("--rdna-db-dir", rdna_db_dir),
                ("--rdna-rfam-db", rdna_rfam_db),
                ("--rdna-pr2-db", rdna_pr2_db),
                ("--rdna-silva-db", rdna_silva_db),
            ) if value is not None
        ]
        if unused_rdna_flags:
            warn(
                "rDNA database options "
                f"({', '.join(unused_rdna_flags)}) apply only when --rDNA is enabled. "
                "rDNA-miner will not run."
            )

    operations += [
        MatrixPreprocessing(
            normalisations=norm_list,
            pca_dim_red=pca_pre,
            keep_pcs=keep_pcs,
            keep_variance=keep_variance,
            pca_method=pca_pre_method,
            pca_batch_size=pca_pre_batch_size,
            scale=scale),
        DimensionalityReduction(
            methods=method_list,
            dims=dims,
            scale=scale,
            screen_params=screen_params,
            screen_values1=screen_values1,
            screen_values2=screen_values2,
            screen_range1=screen_range1,
            screen_range2=screen_range2,
            screen_grid=screen_grid,
            threads=threads,
            on_failure=dr_on_failure,
            verbose=verbose,),
        FeatureMerge(),
        SpatialiteDatabase(preserve_fastq=_preserve_fastq_enabled(preserve_fastq),
                           screen_to_db=screen_to_db)]

    runner = Runner(operations)
    runner.run(context)

    _print_artifacts(context)
    _print_footer(start_time)


@app.command("cluster", rich_help_panel="Pipeline")
@logged_run("cluster", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def discover_pipeline(
    input: Path = typer.Option(..., "-i", "--input", help="Input fasta/fastq file"),
    output_dir: Path = typer.Option(..., "-o", "--output", help="Output directory"),
    kmer_length: int = typer.Option(6, "-k", "--kmer"),
    dims: int = typer.Option(15, "-d", "--dims", help="High-dimensional embedding size"),
    dr_method: str = typer.Option(
        "umap", "--dr", click_type=_DR_METHODS, metavar="METHOD[,METHOD,...]", help=_DR_METHOD_HELP
    ),
    scale: str = typer.Option("auto", "-s","--scale", help="Dataset scale presets for DR hyperparameters (auto, small, medium, large, default)"),
    normalisation: str = typer.Option("clr", "--norm", help="Normalization method (raw, relative, log, clr, zscore)"),
    pca_pre: bool = typer.Option(False, "--pca-pre", help="Apply PCA before DR"),
    keep_pcs: int = typer.Option(None,"--keep-pcs", help="Number of principal components to retain"),
    keep_variance: float = typer.Option(None,"--keep-variance",help="Variance threshold for PCA (e.g. 0.9)"),
    pca_pre_method: str = typer.Option("pca", "--pca-pre-method", click_type=_PCA_PRE_METHODS, help=_PCA_PRE_METHOD_HELP),
    pca_pre_batch_size: Optional[int] = typer.Option(None, "--pca-pre-batch-size", help=_PCA_PRE_BATCH_SIZE_HELP),
    screen_params: bool = typer.Option(False, "--screen_params", help="Run parameter screening for supported DR methods"),
    screen_values1: List[str] = typer.Option([], "--screen_values1", help=_SCREEN_VALUES1_HELP),
    screen_values2: List[str] = typer.Option([], "--screen_values2", help=_SCREEN_VALUES2_HELP),
    screen_range1: List[str] = typer.Option([], "--screen_range1", help=_SCREEN_RANGE1_HELP),
    screen_range2: List[str] = typer.Option([], "--screen_range2", help=_SCREEN_RANGE2_HELP),
    screen_grid: Optional[str] = typer.Option(None, "--screen_grid", help=_SCREEN_GRID_HELP),
    dr_on_failure: str = typer.Option(
        "continue", "--dr-on-failure", click_type=_DR_ON_FAILURE, help=_DR_ON_FAILURE_HELP
    ),

    cluster_methods: str = typer.Option("hdbscan", "--cluster", help="Comma-separated clustering methods (leiden,hdbscan,dbscan)"),
    leiden_sweep: bool = typer.Option(False, "--leiden-sweep", help="Run Leiden resolution sweep"),
    hdbscan_sweep: bool = typer.Option(False, "--hdbscan-sweep", help="Run HDBSCAN min_cluster_size sweep"),
    dbscan_sweep: bool = typer.Option(False, "--dbscan-sweep", help="Run DBSCAN eps sweep"),
    threads: int = typer.Option(4, "-t", "--threads"),
    force: bool = typer.Option(False, "-f", "--force"),
    db_path: Path = typer.Option(None, "--db", help="Optional path to existing SQLite/SpatiaLite DB"),
    verbose: bool = typer.Option(
        False, "-v", "--verbose",
        help="Show library progress from dimensionality reduction. The default is a short summary.",
    ),):
    """
    [+] Cluster inference pipeline :
    Construct a high-dimensional embedding of k-mer feature space
    and perform unsupervised clustering to infer intrinsic structure 
    among sequences. Embeddings and cluster assignments are 
    integrated into the database for downstream analysis.
    | kmer-profiles -> High-D embedding -> clustering -> database |
    """
    _validate_pca_pre_flags(pca_pre, keep_pcs, keep_variance)
    _validate_screen_flags(
        screen_values1, screen_values2, screen_range1, screen_range2, screen_grid,
        screen_params=screen_params,
        dr_methods=dr_method,
    )
    start_time = datetime.datetime.now()
    print_header(start_time)

    section("Starting kmer-ord clustering pipeline...")
    set_global_threads(threads)
    info(f"Using {threads} threads")
    import numba
    info(f"Using {numba.get_num_threads()} Numba threads")
    

    info("loading packages")
    from kmer_ord.workflow.operations import (
        FastqToFasta,
        FastaStats,
        KmerCount,
        KmerMetrics,
        MatrixPreprocessing,
        DimensionalityReduction,
        Clustering,
        AddClusteringToDB)

    context = Context(input, output_dir, force=force, threads=threads, script_name="cluster")

    cluster_list = [c.strip().lower() for c in cluster_methods.split(",")]
    norm_list = [n.strip().lower() for n in normalisation.split(",")]
    method_list = [m.strip().lower() for m in dr_method.split(",")]

    # -----------------------------
    # Core operations
    # -----------------------------
    operations = [
        FastqToFasta(),
        FastaStats(),
        KmerCount(kmer_length=kmer_length, threads=threads),
        KmerMetrics(),
        MatrixPreprocessing(
            normalisations=norm_list,
            pca_dim_red=pca_pre,
            keep_pcs=keep_pcs,
            keep_variance=keep_variance,
            pca_method=pca_pre_method,
            pca_batch_size=pca_pre_batch_size,
            scale=scale),
        DimensionalityReduction(
            methods=method_list,
            dims=dims,
            scale=scale,
            screen_params=screen_params,
            screen_values1=screen_values1,
            screen_values2=screen_values2,
            screen_range1=screen_range1,
            screen_range2=screen_range2,
            screen_grid=screen_grid,
            threads=threads,
            on_failure=dr_on_failure,
            verbose=verbose,)]

    # -----------------------------
    # Clustering operations
    # -----------------------------
    for method in cluster_list:
        if method == "leiden":
            operations.append(Clustering(method="leiden",sweep=leiden_sweep))
        elif method == "hdbscan":
            operations.append(Clustering(method="hdbscan",sweep=hdbscan_sweep))
        elif method == "dbscan":
            operations.append(Clustering(method="dbscan",sweep=dbscan_sweep))
        else:
            raise ValueError(f"Unknown clustering method: {method}")

    runner = Runner(operations)
    runner.run(context)

    # Database integration
    if db_path is None:
        db_path = output_dir / "discovery.sqlite"

    add_db_op = AddClusteringToDB(db_path=db_path, force=force)
    add_db_op.run(context)

    info(f"Database saved at: {db_path}")

    _print_artifacts(context)
    _print_footer(start_time)


# American spelling is a hidden alias; benchmark rows stay under script_name "visualise".
@app.command("visualize", rich_help_panel="Analysis", hidden=True)
@app.command("visualise", rich_help_panel="Analysis")
@logged_run("visualise", lambda kw: kw.get("output_dir") or _existing_db_dir(kw), input_file=lambda kw: kw["db_path"])
def visualise_db(
    db_path: Path = typer.Option(..., "-d", "--db", help="Path to the SQLite/SpatiaLite database"),
    max_categories: int = typer.Option(10, "--max-categories", help="Max number of categories for categorical feature plots"),
    embeddings: bool = typer.Option(True, "--embeddings/--no-embeddings", help="Generate embedding plots"),
    embedding_mode: str = typer.Option("all", "--embedding-mode", help="Embedding plot mode: density, categorical, continuous, all"),
    features: bool = typer.Option(True, "--features/--no-features", help="Generate feature plots"),
    output_dir: Optional[Path] = typer.Option(
        None, "-o", "--output",
        help="Folder for plots/, kmer-ord.log and benchmarking/. Default: the folder of the database. "
             "Lets a workflow read the database in place instead of copying it.",
    ),
    screen_root: Optional[Path] = typer.Option(
        None, "--screen-root",
        help="Folder containing dr/<normalisation>/<method>/parameter_screen. Default: the folder of the database.",
    )):
    """
    Visualise database tables. `visualize` is an accepted alias.
    - Feature distributions and categorical comparisons
    - Embedding visualisations (UMAP, t-SNE, etc.)
    - Parameter-screen feature grids, when dr/<normalisation>/<method>/parameter_screen/ exists beside the database
    """
    if not Path(db_path).is_file():
        # Checked here because DBContext would create the folder for the
        # benchmark log before the missing file was noticed.
        warn(f"Database not found: {db_path}")
        raise typer.Exit(1)
    start_time = datetime.datetime.now()
    print_header(start_time)

    section("Starting kmer-ord visualisation...")
    #set_global_threads(threads)
    #info(f"Using {threads} threads")
    info("loading packages")

    from kmer_ord.workflow.operations import PlotFeatures, PlotEmbeddings
    from kmer_ord.workflow.context import DBContext

    ctx = DBContext(db_path, script_name="visualise", output_dir=output_dir, screen_root=screen_root)

    if features:
        section("Generating feature plots")
        plot_features = PlotFeatures(max_categories=max_categories)
        plot_features.run(ctx)

    if embeddings:
        section("Generating embedding plots")
        plot_embeddings = PlotEmbeddings(mode=embedding_mode)
        plot_embeddings.run(ctx)

    info(f"All plots saved to: {ctx.output_dir / 'plots'}")
    _print_footer(start_time)


@app.command("inject", rich_help_panel="Analysis")
@logged_run("inject", _existing_db_dir, input_file=lambda kw: kw["db_path"])
def inject_features_cmd(
    db_path: Path = typer.Option(..., "-d", "--db", help="Path to the SQLite/SpatiaLite database"),
    input_file: Path = typer.Option(..., "-i", "--input", help="Tab-separated file (.tsv/.txt) with sequence_id column and new feature columns to add"),
):
    """
    Inject new feature columns from a TSV file into the database features table.

    \b
    Rules:
    - First column must be named 'sequence_id' (matches the pipeline convention)
    - All sequence_ids in the database are preserved (left join)
    - Sequences in the input with no DB match are ignored
    - Sequences in the DB with no input row get NULL for the new columns
    - Columns whose name already exists in the features table are skipped
    - Duplicate sequence_ids in the input file are rejected
    """
    import pandas as pd
    from kmer_ord.io.database import inject_features

    section("Starting feature injection...")

    # ------------------------------------------------------------------
    # Input file checks
    # ------------------------------------------------------------------
    if not input_file.exists():
        warn(f"Input file not found: {input_file}")
        raise typer.Exit(1)

    try:
        input_df = pd.read_csv(input_file, sep="\t")
    except Exception as e:
        warn(f"Could not read input file as tab-separated: {e}")
        raise typer.Exit(1)

    if input_df.empty:
        warn("Input file is empty.")
        raise typer.Exit(1)

    if "sequence_id" not in input_df.columns:
        warn(
            f"Input file must contain a 'sequence_id' column. "
            f"Columns found: {list(input_df.columns)}"
        )
        raise typer.Exit(1)

    if input_df.columns[0] != "sequence_id":
        warn(
            f"Expected 'sequence_id' as the first column but found '{input_df.columns[0]}'. "
            "Proceeding — the join will still work."
        )

    dupes = input_df["sequence_id"][input_df["sequence_id"].duplicated(keep=False)].unique()
    if len(dupes):
        warn(
            f"Duplicate sequence_id values detected in the input file ({len(dupes)} affected IDs). "
            "Resolve duplicates before injecting."
        )
        warn(f"  Examples: {list(dupes[:5])}")
        raise typer.Exit(1)

    data_cols = [c for c in input_df.columns if c != "sequence_id"]
    if not data_cols:
        warn("Input file has no columns beyond 'sequence_id'. Nothing to inject.")
        raise typer.Exit(1)

    info(f"Input: {len(input_df)} rows, {len(data_cols)} data column(s): {data_cols}")

    # ------------------------------------------------------------------
    # Database checks
    # ------------------------------------------------------------------
    if not db_path.exists():
        warn(f"Database file not found: {db_path}")
        raise typer.Exit(1)

    # ------------------------------------------------------------------
    # Inject
    # ------------------------------------------------------------------
    try:
        report = inject_features(db_path, input_df)
    except (RuntimeError, ValueError) as e:
        warn(str(e))
        raise typer.Exit(1)
    except Exception as e:
        warn(f"Unexpected error during injection: {e}")
        raise typer.Exit(1)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    info(
        f"Sequence ID coverage: {report['matched']} / {report['total_db']} "
        "database sequences matched."
    )

    if report["unmatched_input"]:
        warn(
            f"{report['unmatched_input']} sequence_id(s) in the input file had no "
            "match in the database and were ignored."
        )

    if report["unmatched_db"]:
        info(
            f"{report['unmatched_db']} database sequence(s) had no entry in the input file "
            "— new columns will be NULL for these."
        )

    if report["skipped_cols"]:
        warn(
            f"Skipped {len(report['skipped_cols'])} column(s) already present "
            "in the features table (existing values kept):"
        )
        for col in report["skipped_cols"]:
            warn(f"    - {col}")

    if report["injected_cols"]:
        section(
            f"Injected {len(report['injected_cols'])} new column(s) into the features table:"
        )
        for col in report["injected_cols"]:
            info(f"  {col}")
    else:
        warn("No new columns were injected (all columns already existed in the features table).")


@app.command("bin", rich_help_panel="Analysis")
@logged_run("bin", lambda kw: kw["output_dir"], input_file=lambda kw: kw["db_path"])
def run_binner(
    db_path: Path = typer.Option(..., "-d", "--db", help="Path to SQLite DB"),
    output_dir: Path = typer.Option("bins", "-o", "--output", help="Output dir for bins"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8050, "--port"),
    threads: Optional[int] = typer.Option(
        None, "-t", "--threads",
        help="Reader threads used when exporting bins. Default: the CPUs available to this job, at most 4.",
    ),
    export_chunk_size: int = typer.Option(
        900, "--export-chunk-size",
        help="Reads fetched per database query during export. Memory per reader thread grows with this value.",
    ),
    cache: bool = typer.Option(
        True, "--cache/--no-cache",
        help="Keep embedding coordinates and used feature columns in memory so plot updates do not re-query the database.",
    ),
    screen_root: Optional[Path] = typer.Option(
        None, "--screen-root",
        help="Folder containing dr/<normalisation>/<method>/parameter_screen. Default: the folder of the database.",
    ),
    import_screen: bool = typer.Option(
        False, "--import-screen",
        help="Before starting, write the parameter-screen embeddings that are not in the database yet into it (indexed, about 115 bytes per read per version). Done once per database. Without it they are read from the screen TSV files.",
    ),
):
    """
    Launch interactive Dash app for binning sequences.

    When the project was run with --screen_params, each embedding gets a
    Hyperparameters picker listing its screened versions. Versions stored in
    the database are used from there; the others are read from
    dr/<normalisation>/<method>/parameter_screen/ beside the database.

    The session log is written to <output>/kmer-ord.log and timings and peak
    memory for start-up, plot updates and every exported bin to
    <output>/benchmarking/.
    """
    if not Path(db_path).is_file():
        warn(f"Database not found: {db_path}")
        raise typer.Exit(1)
    if threads is None:
        threads = min(4, available_cpus())
    if threads < 1:
        warn("--threads must be at least 1.")
        raise typer.Exit(1)

    from kmer_ord.dash.b2w import run_dash_app

    run_dash_app(
        db_path=str(db_path),
        output_dir=str(output_dir),
        host=host,
        port=port,
        threads=threads,
        export_chunk_size=export_chunk_size,
        cache=cache,
        screen_root=str(screen_root) if screen_root else None,
        import_screen=import_screen,
    )


# -----------------------------
# fastq to fasta
@app.command("fastq-to-fasta", rich_help_panel="Modules")
@logged_run("fastq-to-fasta", lambda kw: Path(kw["output"]).parent, input_file=lambda kw: kw["input"])
def fastq_to_fasta_cmd(
    input: Path = typer.Option(..., "-i","--input", help="Input fastq file (can be gzipped)"),
    output: Path = typer.Option(..., "-o","--output", help="Output fasta file"),
    threads: int = typer.Option(1, "-t", "--threads", help="Threads for seqkit"),
    biopython: bool = typer.Option(False, "--biopython", help="Use BioPython instead of seqkit (legacy)"),
    force: bool = typer.Option(False, "-f","--force", help="Overwrite output if it exists")):
    """
    Convert fastq (or fastq.gz) to fasta. Uses seqkit by default; --biopython for legacy fallback.
    """
    if output.exists() and not force:
        info(f"Skipping conversion, FASTA already exists: {output}")
        return
    if biopython:
        from kmer_ord.io.sequence import fastq_to_fasta
        fastq_to_fasta(input, output)
    else:
        from kmer_ord.io.sequence import fastq_to_fasta_seqkit
        fastq_to_fasta_seqkit(input, output, threads=threads)
    info(f"fastq -> fasta conversion done: {output}")


# -----------------------------
# FASTA stats
@app.command("fasta-stats", rich_help_panel="Modules")
@logged_run("fasta-stats", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def fasta_stats_cmd(
    input: Path = typer.Option(..., "-i","--input", help="Input fasta file"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory"),
    force: bool = typer.Option(False, "-f","--force", help="Recalculate stats even if outputs exist")):
    """
    Calculate per-sequence and overall statistics from a fasta file.
    """
    from kmer_ord.io.summary import calculate_stats

    context = Context(input, output_dir, force=force)
    overall_file, tsv_file = calculate_stats(context)
    info(f"Stats calculated. Sequence-level tsv: {tsv_file}, Overall: {overall_file}")

# -----------------------------
# K-mer counting
@app.command("kmer-count", rich_help_panel="Modules")
@logged_run("kmer-count", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def kmer_count_cmd(
    input: Path = typer.Option(..., "-i","--input", help="Input fasta file"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory"),
    kmer_length: int = typer.Option(6, "-k", "--kmer", help="K-mer length"),
    threads: int = typer.Option(1, "-t", "--threads", help="Number of threads for counting"),
    force: bool = typer.Option(False, "-f","--force", help="Recalculate even if output exists")):
    """
    Count k-mers for a fasta file and save tsv matrix.
    """
    context = Context(input, output_dir, force=force, threads=threads)
    from kmer_ord.workflow.operations import KmerCount

    operation = KmerCount(kmer_length=kmer_length, threads=threads)
    operation.run(context)

    info(f"K-mer counting complete. Matrix saved at: {context.get('kmer_matrix')}")

if __name__ == "__main__":
    app()


# -----------------------------
# kmer-metrics
@app.command("kmer-metrics", rich_help_panel="Modules")
@logged_run("kmer-metrics", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def kmer_metrics_cmd(
    input: Path = typer.Option(..., "-i", "--input",help="Input k-mer matrix TSV"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory"),
    chunksize: int = typer.Option(25000, "--chunksize", help="Rows per chunk"),
    cpus: int = typer.Option(1, "--cpus", help="Number of worker processes"),
    force: bool = typer.Option(False, "-f","--force", help="Recompute even if output exists"),):
    """
    Compute per-sequence k-mer metrics (Shannon diversity, unique k-mers, etc.).
    """
    from kmer_ord.workflow.operations import KmerMetrics

    context = Context(input, output_dir, force=force)
    operation = KmerMetrics(chunksize=chunksize, cpus=cpus)
    operation.run(context)
    info(f"K-mer metrics saved at: {context.get('kmer_metrics')}")


# -----------------------------
# DR
@app.command("dr", rich_help_panel="Modules")
@logged_run("dr", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def dr_cmd(
    input: Path = typer.Option(..., "-i","--input", help="Input k-mer matrix tsv"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory"),
    methods: str = typer.Option(
        ..., "-m", "--methods", click_type=_DR_METHODS, metavar="METHOD[,METHOD,...]", help=_DR_METHOD_HELP
    ),
    scale: str = typer.Option("auto", "-s","--scale", help="Dataset scale presets for DR hyperparameters (auto, small, medium, large, default)"),
    normalisation: str = typer.Option("clr", "--norm", help="Normalization method"),
    dims: int = typer.Option(2,"-d", "--dims", help="Embedding dimensions"),
    force: bool = typer.Option(False, "-f","--force", help="Recompute even if output exists"),
    pca_pre: bool = typer.Option(False, "--pca-pre", help="Apply PCA before DR"),
    keep_pcs: int = typer.Option(None, "--keep-pcs"),
    keep_variance: float = typer.Option(None, "--keep-variance"),
    pca_pre_method: str = typer.Option("pca", "--pca-pre-method", click_type=_PCA_PRE_METHODS, help=_PCA_PRE_METHOD_HELP),
    pca_pre_batch_size: Optional[int] = typer.Option(None, "--pca-pre-batch-size", help=_PCA_PRE_BATCH_SIZE_HELP),
    screen_params: bool = typer.Option(False, "--screen_params", help="Run parameter screening for supported DR methods"),
    screen_values1: List[str] = typer.Option([], "--screen_values1", help=_SCREEN_VALUES1_HELP),
    screen_values2: List[str] = typer.Option([], "--screen_values2", help=_SCREEN_VALUES2_HELP),
    screen_range1: List[str] = typer.Option([], "--screen_range1", help=_SCREEN_RANGE1_HELP),
    screen_range2: List[str] = typer.Option([], "--screen_range2", help=_SCREEN_RANGE2_HELP),
    screen_grid: Optional[str] = typer.Option(None, "--screen_grid", help=_SCREEN_GRID_HELP),
    dr_on_failure: str = typer.Option(
        "continue", "--dr-on-failure", click_type=_DR_ON_FAILURE, help=_DR_ON_FAILURE_HELP
    ),
    threads: int = typer.Option(4, "-t","--threads", help="Number of threads"),
    verbose: bool = typer.Option(
        False, "-v", "--verbose",
        help="Show library progress from dimensionality reduction. The default is a short summary.",
    ),
):
    """
    Run dimensionality reduction on an existing k-mer matrix.
    """
    _validate_pca_pre_flags(pca_pre, keep_pcs, keep_variance)
    _validate_screen_flags(
        screen_values1, screen_values2, screen_range1, screen_range2, screen_grid,
        screen_params=screen_params,
        dr_methods=methods,
        method_flag="--methods",
    )
    set_global_threads(threads)
    info(f"Using {threads} threads")

    from kmer_ord.workflow.context import MatrixContext
    from kmer_ord.workflow.operations import MatrixPreprocessing, DimensionalityReduction

    context = MatrixContext(input, output_dir, force=force, script_name="dr")

    method_list = [m.strip().lower() for m in methods.split(",")]
    norm_list = [n.strip().lower() for n in normalisation.split(",")]

    operations = [
        MatrixPreprocessing(
            normalisations=norm_list,
            pca_dim_red=pca_pre,
            keep_pcs=keep_pcs,
            keep_variance=keep_variance,
            pca_method=pca_pre_method,
            pca_batch_size=pca_pre_batch_size,
            scale=scale,
        ),
        DimensionalityReduction(
            methods=method_list,
            dims=dims,
            scale=scale,
            screen_params=screen_params,
            screen_values1=screen_values1,
            screen_values2=screen_values2,
            screen_range1=screen_range1,
            screen_range2=screen_range2,
            screen_grid=screen_grid,
            threads=threads,
            on_failure=dr_on_failure,
            verbose=verbose,
        ),
    ]

    runner = Runner(operations)
    runner.run(context)

    info(f"DR embeddings saved at: {context.get('dr_embeddings')}")


@app.command("clustering", rich_help_panel="Modules")
@logged_run("clustering", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def cluster_pipeline(
    input: Path = typer.Option(..., "-i", "--input", help="Input directory containing artifacts"),
    output_dir: Path = typer.Option(..., "-o", "--output"),
    method: str = typer.Option("hdbscan", "--method"),
    force: bool = typer.Option(False, "-f", "--force"),
    preserve_fastq: str = _preserve_fastq_option(),
    screen_to_db: bool = typer.Option(False, "--screen-to-db", help=_SCREEN_TO_DB_HELP),
):
    """
    Cluster sequences using existing embedding.
    """

    from kmer_ord.workflow.operations import (Clustering, SpatialiteDatabase)

    context = Context(input, output_dir, force=force)

    operations = [Clustering(method=method),
                  SpatialiteDatabase(preserve_fastq=_preserve_fastq_enabled(preserve_fastq),
                                     screen_to_db=screen_to_db)]

    runner = Runner(operations)
    runner.run(context)

    info("Clustering complete.")
 

@app.command("run-tiara", rich_help_panel="Modules")
@logged_run("run-tiara", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def run_tiara_cmd(
    input: Path = typer.Option(..., "-i","--input", help="Input fasta file"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory"),
    threads: int = typer.Option(1, "-t", "--threads", help="Number of threads"),
    force: bool = typer.Option(False, "-f", "--force", help="Recompute even if output exists"),
    verbose: bool = typer.Option(
        False, "-v", "--verbose",
        help="Show the full Tiara log. The default is a short classification summary.",
    ),):
    """
    Run Tiara classification on a fasta file.
    """
    from kmer_ord.workflow.operations import Tiara

    context = Context(input, output_dir, force=force, threads=threads)

    operation = Tiara(threads=threads, verbose=verbose)
    operation.run(context)

    info(f"Tiara output saved at: {context.get('tiara')}")


@app.command("run-rdna", rich_help_panel="Modules")
@logged_run("run-rdna", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def run_rdna_cmd(
    input: Path = typer.Option(..., "-i","--input", help="Input fasta file"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory"),
    threads: int = typer.Option(1, "-t", "--threads", help="Number of threads"),
    platform: str = typer.Option("auto", "-p", "--platform", help="Sequencing platform (auto, ont, pacbio)"),
    force: bool = typer.Option(False, "-f", "--force", help="Recompute even if output exists"),
    rdna_db_dir: Optional[Path] = _existing_rdna_dir(
        "--rdna-db-dir",
        "rDNA-miner database directory (contains rfam/, pr2/, and silva/). Passed as rdna-miner --db-dir.",
    ),
    rdna_rfam_db: Optional[Path] = _existing_rdna_dir(
        "--rdna-rfam-db",
        "Override path to the Rfam database directory.",
    ),
    rdna_pr2_db: Optional[Path] = _existing_rdna_dir(
        "--rdna-pr2-db",
        "Override path to the PR2 database directory.",
    ),
    rdna_silva_db: Optional[Path] = _existing_rdna_dir(
        "--rdna-silva-db",
        "Override path to the SILVA database directory.",
    ),
    verbose: bool = typer.Option(
        False, "-v", "--verbose",
        help="Show the full rDNA-miner log. The default is the stage summary.",
    ),):
    """
    Run rDNA-miner (extract, assemble and classify rDNA reads) on a fasta file.
    """
    from kmer_ord.workflow.operations import RDNAMiner

    context = Context(input, output_dir, force=force, threads=threads)

    operation = RDNAMiner(
        threads=threads,
        platform=platform,
        db_dir=rdna_db_dir,
        rfam_db=rdna_rfam_db,
        pr2_db=rdna_pr2_db,
        silva_db=rdna_silva_db,
        verbose=verbose,
    )
    operation.run(context)

    if context.exists("rdna"):
        info(f"rDNA-miner output saved at: {context.get('rdna')}")
    else:
        info("rDNA-miner produced no output.")


@app.command("build-db", rich_help_panel="Modules")
@logged_run("build-db", lambda kw: kw["output_dir"], input_file=lambda kw: kw["input"])
def build_database(
    input: Path = typer.Option(..., "-i", "--input", help="Input directory containing artifacts"),
    output_dir: Path = typer.Option(..., "-o","--output", help="Output directory for database"),
    force: bool = typer.Option(False, "-f", "--force", help="Recompute even if output exists"),
    preserve_fastq: str = _preserve_fastq_option(),
    screen_to_db: bool = typer.Option(False, "--screen-to-db", help=_SCREEN_TO_DB_HELP),
):
    """
    Build Spatialite database from available artifacts.
    """
    from kmer_ord.workflow.operations import (FeatureMerge, SpatialiteDatabase)

    context = Context(input, output_dir, force=force)

    operation = SpatialiteDatabase(preserve_fastq=_preserve_fastq_enabled(preserve_fastq),
                                   screen_to_db=screen_to_db)
    operation.run(context)

    info(f"Database created at: {context.get('database')}")