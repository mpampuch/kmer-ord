# src/kmer_ord/dr/methods.py
import numpy as np
import pandas as pd
from pathlib import Path
from kmer_ord.utils.logging_utils import section, info, warn, divider, console
from kmer_ord.utils.benchmark import BenchmarkTimer
from kmer_ord.dr.params_record import (
    effective_params,
    library_of,
    screened_axes_label,
    write_params_record,
)


def _dr_timer(label, log_dir, script_name=None, **kwargs):
    """BenchmarkTimer that writes to the per-run log when log_dir is set."""
    if log_dir is not None:
        kwargs["log_dir"] = log_dir
    if script_name:
        kwargs["script_name"] = script_name
    return BenchmarkTimer(label=label, **kwargs)


def _fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{seconds / 60:.1f}min"


def _resolve_scale(scale: str, n_seq: int) -> str:
    """Map 'auto' to a named scale tier based on dataset size."""
    if scale != "auto":
        return scale
    if n_seq < 5_000:
        return "small"
    if n_seq < 50_000:
        return "medium"
    return "large"

# methods supporting parameter screening
SCREENABLE_METHODS = {"umap", "tsne", "trimap", "pacmap", "localmap"}

#current hyperparameters depending on dataset size (scale)
DR_HYPERPARAMS = {
    'umap': {
        'default': {'n_neighbors': 15, 'min_dist': 0.1},
        'small':   {'n_neighbors': 50, 'min_dist': 0.05},
        'medium':  {'n_neighbors': 150, 'min_dist': 0.1},
        'large':   {'n_neighbors': 200, 'min_dist': 0.1}
    },
    'tsne': {
        'default': {'init': 'pca'},
        'small':   {'perplexity': 30,  'init': 'pca', 'learning_rate': 10},
        'medium':  {'perplexity': 100, 'init': 'pca', 'learning_rate': 10},
        'large':   {'perplexity': 200, 'init': 'pca', 'learning_rate': 10}
    },
    'trimap': {
        'default': {'n_inliers': 10, 'weight_temp': 0.5},
        'small':   {'n_inliers': 50, 'weight_temp': 0.3},
        'medium':  {'n_inliers': 100, 'weight_temp': 0.4},
        'large':   {'n_inliers': 150, 'weight_temp': 0.5}
    },
    'pacmap': {
        'default': {'MN_ratio': 0.5, 'FP_ratio': 2},
        'small':   {'n_neighbors': 15, 'MN_ratio': 0.5, 'FP_ratio': 2},
        'medium':  {'n_neighbors': 100, 'MN_ratio': 0.5, 'FP_ratio': 3},
        'large':   {'n_neighbors': 200, 'MN_ratio': 0.5, 'FP_ratio': 5}
    },
    'localmap': {
        'default': {'MN_ratio': 0.5, 'FP_ratio': 0.5},
        'small':   {'n_neighbors': 15, 'MN_ratio': 0.3, 'FP_ratio': 0.5},
        'medium':  {'n_neighbors': 100, 'MN_ratio': 0.5, 'FP_ratio': 1.0},
        'large':   {'n_neighbors': 200, 'MN_ratio': 0.7, 'FP_ratio': 1.0}
    },
    'pca': {'default': {}, 'small': {}, 'medium': {}, 'large': {}},
    'sparse_pca': {'default': {}, 'small': {}, 'medium': {}, 'large': {}},
    'kernel_pca': {'default': {}, 'small': {}, 'medium': {}, 'large': {}},
    'lle': {'default': {}, 'small': {}, 'medium': {}, 'large': {}},
}

ALL_METHODS = ["umap", "tsne", "trimap", "pacmap", "localmap", "pca"]


def estimate_peak_memory_gb(n_seq: int, n_feat: int, method: str, scale: str) -> float:
    """
    Estimate the peak RAM usage, in GB, for running one dimensionality-reduction method 
    on an n_seq × n_feat float32 matrix at the given scale preset. 

    The estimate includes the input matrix and method-specific temporary data structures 
    that can significantly increase memory usage, such as sparse neighbor graphs, pair tables, 
    triplet arrays, and some float64 working copies that may be created by some sklearn implementations. 

    The per-entry memory estimates are intentionally conservative. This function is intended 
    as a safety guard for deciding whether a job is likely to exceed available memory.
    """
    method = method.lower()
    params = DR_HYPERPARAMS.get(method, {}).get(scale, {})
    x_bytes = n_seq * n_feat * 4  # the float32 matrix held for the whole stage

    if method == "pca":
        # This assumes sklearn PCA copies float32 input to a float64 workspace. Might not be true anymore. Could be halved to 4 if need be.
        extra = n_seq * n_feat * 8
    elif method == "tsne":
        # This assumes sklearn t-SNE copies float32 input to a float64 workspace. Might not be true anymore. Could be halved to 4 if need be as well.
        # float64 copy + sparse P-matrix over ~3*perplexity neighbors/point
        # (~16 bytes per stored entry: value + index + sparse overhead)
        perplexity = params.get("perplexity", 30)
        extra = n_seq * n_feat * 8 + n_seq * 3 * perplexity * 16
    elif method == "umap":
        # symmetrised fuzzy graph is O(n x k); factor 2 covers NN-descent
        # scratch structures alongside the final graph
        n_neighbors = params.get("n_neighbors", 15)
        extra = n_seq * n_neighbors * 16 * 2
    elif method in ("pacmap", "localmap"):
        # pairs ~= n x k x (1 + MN_ratio + FP_ratio); ~12 bytes per pair
        # (two int32 endpoints + optimizer state)
        n_neighbors = params.get("n_neighbors", 10)
        mn_ratio = params.get("MN_ratio", 0.5)
        fp_ratio = params.get("FP_ratio", 2)
        extra = n_seq * n_neighbors * (1 + mn_ratio + fp_ratio) * 12
    elif method == "trimap":
        # triplets ~= n x (n_inliers x n_outliers + n_random); library
        # defaults n_outliers=5, n_random=5; ~16 bytes per triplet
        n_inliers = params.get("n_inliers", 10)
        extra = n_seq * (n_inliers * 5 + 5) * 16
    else:
        # unknown method (kernel_pca, sparse_pca, lle, ...): keep the old
        # conservative multiplier so the guard never weakens
        extra = x_bytes * 3

    return (x_bytes + extra) / (1024 ** 3)


# Here using 8 GiB as the threshold for warning about large matrices.
_HUGE_X_BYTES = 8 * 1024 ** 3


def _warn_if_huge_matrix(n_seq: int, n_feat: int, nbytes: int) -> None:
    if nbytes >= _HUGE_X_BYTES:
        gb = nbytes / (1024 ** 3)
        warn(
            f"input matrix is {gb:.1f} GB ({n_seq:,} × {n_feat:,}); "
            "consider --pca-pre --keep-pcs 100 to shrink it before DR"
        )


# Disables TriMAP/PaCMAP/LocalMAP's internal PCA-to-100 when input is already. Maybe worth keeping or removing.
def _maybe_disable_internal_pca(params: dict, n_feat: int) -> dict:
    """Skip TriMAP/PaCMAP/LocalMAP's internal PCA-to-100 when input is already
    ≤100-d (e.g. after --pca-pre --keep-pcs 100).
    """
    kwargs = dict(params)
    if n_feat <= 100:
        kwargs["apply_pca"] = False
    return kwargs


def default_set_params(method: str, scale: str, n_feat: int) -> dict:
    """Hyperparameters kmer-ord passes for a default embedding at a scale preset.

    The preset from DR_HYPERPARAMS, plus apply_pca=False for TriMAP, PaCMAP
    and LocalMAP when the input already has 100 features or fewer. Anything
    not listed here is left to the library's own default.
    """
    method = method.lower()
    params = DR_HYPERPARAMS.get(method, {}).get(scale, {})
    if method in {"trimap", "pacmap", "localmap"}:
        return _maybe_disable_internal_pca(params, n_feat)
    return dict(params)


def _params_line(params: dict) -> str:
    return "  ".join(f"{k}={v}" for k, v in params.items())


def _default_args_text(method: str, scale: str, n_feat: int) -> str:
    """A default embedding's preset and set hyperparameters, for the benchmark log."""
    set_params = default_set_params(method, scale, n_feat)
    return "  ".join(part for part in (f"scale={scale}", _params_line(set_params)) if part)


def _library_verbose_kwargs(method: str, verbose: bool) -> dict:
    """Constructor kwargs that turn on a library's own progress log.

    t-SNE's verbose is an integer; UMAP, TriMAP, PaCMAP, and LocalMAP take
    a bool. PCA and LLE have no useful progress flag.
    """
    if not verbose:
        return {}
    method = method.lower()
    if method == "tsne":
        return {"verbose": 1}
    if method in {"umap", "trimap", "pacmap", "localmap"}:
        return {"verbose": True}
    return {}


def _with_library_verbose(method: str, verbose: bool, params: dict) -> dict:
    """Copy params, then set the library verbose flag.

    Python 3.11 rejects the same keyword from two ** unpackings in one
    call, so the flag is merged into a single dict. update() runs after
    the copy so a preset verbose=False cannot turn the flag back off.
    """
    merged = dict(params)
    merged.update(_library_verbose_kwargs(method, verbose))
    return merged


def merge_embedding_tsvs(tsv_paths: list[Path], merged_file: Path) -> Path:
    """Join per-method embedding TSVs on row order, keeping one sequence_id.

    Reads one file at a time so the parent never holds every method's
    object-dtype ID column simultaneously.
    """
    if not tsv_paths:
        raise RuntimeError("No embeddings to merge")
    merged_file = Path(merged_file)
    merged_file.parent.mkdir(parents=True, exist_ok=True)
    merged = pd.read_csv(tsv_paths[0], sep="\t")
    for path in tsv_paths[1:]:
        df = pd.read_csv(path, sep="\t")
        coords = df.drop(columns=["sequence_id"])
        merged = pd.concat([merged, coords], axis=1)
        del df, coords
    merged.to_csv(merged_file, sep="\t", index=False)
    return merged_file


def _run_single_method(
    X: np.ndarray,
    method: str,
    dims: int,
    seed: int,
    scale: str = "default",
    n_jobs: int = 1,
    verbose: bool = False,
):
    import pandas as pd
    import scipy.sparse as sparse
    from sklearn.decomposition import PCA, KernelPCA, SparsePCA
    from sklearn.manifold import TSNE, LocallyLinearEmbedding

    try:
        import umap
    except ImportError:
        umap = None

    method = method.lower()
    params = DR_HYPERPARAMS.get(method, {}).get(scale, {})
    n_feat = X.shape[1]
    graph = None

    if method == "pca":
        from sklearn.decomposition import PCA
        model = PCA(n_components=dims, **params)
        embedding = model.fit_transform(X)

    elif method == "tsne":
        from sklearn.manifold import TSNE
        model = TSNE(
            n_components=dims,
            random_state=seed,
            n_jobs=n_jobs,
            **_with_library_verbose(method, verbose, params),
        )
        embedding = model.fit_transform(X)

    elif method == "umap":
        import umap
        warn("UMAP random seed is disabled to allow parallel execution.")
        model = umap.UMAP(
            n_components=dims,
            random_state=None,
            n_jobs=n_jobs,
            **_with_library_verbose(method, verbose, params),
        )
        embedding = model.fit_transform(X)
        graph = getattr(model, "graph_", None)

    elif method == "trimap":
        from trimap import TRIMAP
        model = TRIMAP(
            n_dims=dims,
            **_with_library_verbose(method, verbose, _maybe_disable_internal_pca(params, n_feat)),
        )
        embedding = model.fit_transform(X)

    elif method == "pacmap":
        from pacmap import PaCMAP
        model = PaCMAP(
            n_components=dims,
            **_with_library_verbose(method, verbose, _maybe_disable_internal_pca(params, n_feat)),
        )
        embedding = model.fit_transform(X)
        graph = getattr(model, "graph_", None)

    elif method == "localmap":
        from pacmap.pacmap import LocalMAP
        model = LocalMAP(
            n_components=dims,
            **_with_library_verbose(method, verbose, _maybe_disable_internal_pca(params, n_feat)),
        )
        embedding = model.fit_transform(X)
        graph = getattr(model, "graph_", None)

    elif method == "lle":
        from sklearn.manifold import LocallyLinearEmbedding
        n_neighbors = params.get("n_neighbors", 10)
        model = LocallyLinearEmbedding(
            n_neighbors=n_neighbors,
            n_components=dims,
            n_jobs=n_jobs,
        )
        embedding = model.fit_transform(X)

    elif method == "sparse_pca":
        from sklearn.decomposition import SparsePCA
        model = SparsePCA(n_components=dims, random_state=seed, n_jobs=n_jobs, **params)
        embedding = model.fit_transform(X)

    elif method == "kernel_pca":
        from sklearn.decomposition import KernelPCA
        model = KernelPCA(n_components=dims, n_jobs=n_jobs, **params)
        embedding = model.fit_transform(X)

    else:
        raise ValueError(f"Unsupported DR method: {method}")

    # ensure graph is sparse if present
    if graph is not None and not sparse.issparse(graph):
        graph = sparse.csr_matrix(graph)

    # What the fitted model says it used, for the embedding's parameter record.
    fitted = {"effective": effective_params(model), "library": library_of(model)}
    return embedding, graph, fitted


def _write_embedding_tsv(embedding, sequence_ids, columns, out_file: Path) -> Path:
    df_embed = pd.DataFrame(embedding, columns=columns)
    df_embed.insert(0, "sequence_id", sequence_ids)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_embed.to_csv(out_file, sep="\t", index=False)
    return out_file


def _run_one_method_and_save(
    X,
    sequence_ids,
    method: str,
    dims: int,
    seed: int,
    resolved_scale: str,
    n_jobs: int,
    output_dir: Path,
    normalisation: str,
    input_name: str,
    screen_params: bool,
    screen_values1,
    screen_values2,
    screen_range1,
    screen_range2,
    screen_grid,
    log_dir,
    script_name,
    record_benchmark: bool = True,
    verbose: bool = False,
    requested_scale: str | None = None,
) -> tuple[Path, Path | None]:
    """Fit one method, write its TSV (and graph if any). Used in-process and in the child.

    Also writes the embedding's parameter record beside the TSV.
    requested_scale is the scale the user asked for (for example "auto");
    resolved_scale is the preset that was used.
    """
    import scipy.sparse as sparse
    import time

    method = method.lower()
    method_dir = output_dir / normalisation / method
    method_dir.mkdir(parents=True, exist_ok=True)

    if screen_params and method in SCREENABLE_METHODS:
        screen_dir = method_dir / "parameter_screen"
        screen_dir.mkdir(parents=True, exist_ok=True)
        _run_parameter_screen(
            X=X,
            method=method,
            dims=dims,
            seed=seed,
            scale=resolved_scale,
            output_dir=screen_dir,
            normalisation=normalisation,
            input_name=input_name,
            sequence_ids=sequence_ids,
            n_jobs=n_jobs,
            values1=screen_values1,
            values2=screen_values2,
            range1=screen_range1,
            range2=screen_range2,
            grid=screen_grid,
            log_dir=log_dir,
            script_name=script_name,
            verbose=verbose,
        )

    m = 14
    n_seq, n_feat = X.shape[0], X.shape[1]
    set_params = default_set_params(method, resolved_scale, n_feat)
    if requested_scale and requested_scale != resolved_scale:
        preset = f"preset {resolved_scale} (scale {requested_scale}, {n_seq:,} sequences)"
    else:
        preset = f"preset {resolved_scale}"
    info(f"{method:<{m}}  running")
    info(f"{'':>{m}}  {preset}")
    if set_params:
        info(f"{'':>{m}}  {_params_line(set_params)}")
    else:
        info(f"{'':>{m}}  no hyperparameters set; library defaults")
    args_text = _default_args_text(method, resolved_scale, n_feat)
    t0 = time.perf_counter()

    def _fit():
        return _run_single_method(
            X=X,
            method=method,
            dims=dims,
            seed=seed,
            scale=resolved_scale,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    # Isolated runs time the method in the parent, around the worker. The
    # worker can be SIGKILL'd (OOM), and a timer inside it would never flush.
    if record_benchmark:
        with _dr_timer(
            label=f"dr_{normalisation}_{method}",
            log_dir=log_dir,
            script_name=script_name,
            input_args=args_text,
        ):
            embedding, graph, fitted = _fit()
    else:
        embedding, graph, fitted = _fit()

    elapsed = time.perf_counter() - t0

    columns = [f"{method}_{i+1}" for i in range(dims)]
    out_file = method_dir / f"{input_name}_{normalisation}_{method}_{dims}D.tsv"
    _write_embedding_tsv(embedding, sequence_ids, columns, out_file)
    record_file = write_params_record(
        out_file,
        method=method,
        normalisation=normalisation,
        dims=dims,
        kind="default",
        set_params=set_params,
        effective=fitted["effective"],
        library=fitted["library"],
        requested_scale=requested_scale or resolved_scale,
        resolved_scale=resolved_scale,
        n_sequences=n_seq,
        n_features=n_feat,
        seed=seed,
    )
    if fitted["effective"]:
        info(f"{'':>{m}}  all settings  {_params_line(fitted['effective'])}")
    info(f"{'':>{m}}  parameters  →  {record_file.name}")

    graph_file = None
    graph_note = ""
    if graph is not None:
        graph_file = method_dir / f"{input_name}_{normalisation}_{method}_graph.npz"
        if not sparse.issparse(graph):
            graph = sparse.csr_matrix(graph)
        sparse.save_npz(graph_file, graph)
        graph_note = "  (+ graph)"

    info(f"{'':>{m}}  done  {_fmt_time(elapsed)}{graph_note}")
    divider()
    return out_file, graph_file


def _fit_one_method_worker(payload: dict) -> dict:
    """Child process: load matrix from disk, fit one method, write TSV, exit.

    Loading from a path keeps the parent from holding the entire matrix X
    in RAM during the fit. A fresh process per method actually returns RSS to the OS.

    KMER_ORD_DR_FAIL_METHOD is a test hook used to intentionally fail a selected
    DR method. This is done because now the DR methods run in a fresh Python sessions,
    so this is a way to control it from the parent.
    """
    import os

    method = payload["method"]
    fail = os.environ.get("KMER_ORD_DR_FAIL_METHOD")
    if fail and fail == method:
        # os._exit skips exception handling, simulating a native crash
        # (segfault / OOM kill) rather than a catchable Python error.
        os._exit(1)

    # np.load without mmap: the worker owns a real in-RAM array for the fit,
    # so page faults during iteration can't stall the DR library.
    X = np.load(payload["matrix_path"])
    sequence_ids = np.load(payload["seqid_path"])
    tsv, graph = _run_one_method_and_save(
        X=X,
        sequence_ids=sequence_ids,
        method=method,
        dims=payload["dims"],
        seed=payload["seed"],
        resolved_scale=payload["resolved_scale"],
        n_jobs=payload["n_jobs"],
        output_dir=Path(payload["output_dir"]),
        normalisation=payload["normalisation"],
        input_name=payload["input_name"],
        screen_params=payload["screen_params"],
        screen_values1=payload["screen_values1"],
        screen_values2=payload["screen_values2"],
        screen_range1=payload["screen_range1"],
        screen_range2=payload["screen_range2"],
        screen_grid=payload["screen_grid"],
        log_dir=payload["log_dir"],
        script_name=payload["script_name"],
        record_benchmark=payload.get("record_benchmark", True),
        verbose=payload.get("verbose", False),
        requested_scale=payload.get("requested_scale"),
    )
    return {"tsv": str(tsv), "graph": str(graph) if graph is not None else None}


def run_dr_methods(
    X: np.ndarray | pd.DataFrame | None,
    methods: list[str],
    dims: int,
    seed: int,
    scale: str,
    screen_params: bool,
    output_dir: Path,
    normalisation: str,
    input_name: str,
    sequence_ids: list | pd.Index | None = None,
    n_jobs: int = 1,
    screen_values1: list[str] | None = None,
    screen_values2: list[str] | None = None,
    screen_range1: list[str] | None = None,
    screen_range2: list[str] | None = None,
    screen_grid: str | None = None,
    log_dir: str | None = None,
    script_name: str | None = None,
    matrix_path: Path | str | None = None,
    seqid_path: Path | str | None = None,
    isolate: bool = False,
    on_failure: str = "continue",
    verbose: bool = False,
) -> tuple[Path, list[Path]]:
    """
    Run selected DR methods for a single normalisation.

    Adds sequence_id column to all embeddings for downstream merging.
    Saves graph objects if produced by a method.

    When isolate=True the parent must not hold X: each method runs in a fresh
    process that np.loads matrix_path. A child death (e.g. a UMAP segfault)
    is caught here. on_failure="continue" (default) skips that method so later
    ones still write. on_failure="abort" re-raises and stops the run.

    Returns
    -------
    merged_file : Path
        Path to merged embeddings file
    graph_paths : list[Path]
        List of graph files saved (may be empty)
    """
    from concurrent.futures import ProcessPoolExecutor

    on_failure = str(on_failure).lower()
    if on_failure not in {"continue", "abort"}:
        raise ValueError(
            f"on_failure must be 'continue' or 'abort', got {on_failure!r}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "all" in methods:
        methods = list(ALL_METHODS)
    else:
        methods = [m.lower() for m in methods]

    if isolate:
        if matrix_path is None or seqid_path is None:
            raise ValueError("isolate=True requires matrix_path and seqid_path")
        X_mmap = np.load(matrix_path, mmap_mode="r")
        n_seq, n_feat = X_mmap.shape
        nbytes = int(X_mmap.nbytes)
        del X_mmap
    else:
        if X is None:
            raise ValueError("X is required when isolate=False")
        n_seq, n_feat = X.shape
        nbytes = int(getattr(X, "nbytes", n_seq * n_feat * 4))
        if sequence_ids is None:
            if isinstance(X, pd.DataFrame):
                sequence_ids = X.index
            else:
                sequence_ids = np.arange(n_seq)

    _warn_if_huge_matrix(n_seq, n_feat, nbytes)
    resolved_scale = _resolve_scale(scale, n_seq)
    w = 16
    section(f"dimensionality reduction  ·  {normalisation}")
    info(f"{'input':<{w}}  {n_seq:,} sequences  ×  {n_feat:,} features")
    info(f"{'methods':<{w}}  {', '.join(methods)}")
    scale_label = f"{resolved_scale}  (auto)" if scale == "auto" else resolved_scale
    info(f"{'scale / dims':<{w}}  {scale_label}  /  {dims}D")
    if n_jobs > 1:
        info(f"{'threads':<{w}}  {n_jobs}")
    if isolate:
        info(f"{'isolate':<{w}}  per-method subprocess")
    info(f"{'on failure':<{w}}  {on_failure}")

    divider()

    embedding_paths: list[Path] = []
    graph_paths: list[Path] = []

    common_payload = {
        "dims": dims,
        "seed": seed,
        "resolved_scale": resolved_scale,
        "requested_scale": scale,
        "n_jobs": n_jobs,
        "output_dir": str(output_dir),
        "normalisation": normalisation,
        "input_name": input_name,
        "screen_params": screen_params,
        "screen_values1": screen_values1,
        "screen_values2": screen_values2,
        "screen_range1": screen_range1,
        "screen_range2": screen_range2,
        "screen_grid": screen_grid,
        "log_dir": log_dir,
        "script_name": script_name,
        "matrix_path": str(matrix_path) if matrix_path is not None else None,
        "seqid_path": str(seqid_path) if seqid_path is not None else None,
        "verbose": verbose,
    }

    for method in methods:
        try:
            if isolate:
                payload = {**common_payload, "method": method, "record_benchmark": False}
                # A new executor per method so the worker process actually exits
                # and returns RSS; a long-lived pool would keep numba heaps.
                # The timer lives in this process: a SIGKILL'd worker never
                # runs its own finally block, so a failed method would
                # otherwise leave no benchmark row.
                with _dr_timer(
                    label=f"dr_{normalisation}_{method}",
                    log_dir=log_dir,
                    script_name=script_name,
                    input_args=_default_args_text(method, resolved_scale, n_feat),
                ):
                    with ProcessPoolExecutor(max_workers=1) as executor:
                        result = executor.submit(_fit_one_method_worker, payload).result()
                embedding_paths.append(Path(result["tsv"]))
                if result.get("graph"):
                    graph_paths.append(Path(result["graph"]))
            else:
                tsv, graph_file = _run_one_method_and_save(
                    X=X,
                    sequence_ids=sequence_ids,
                    method=method,
                    dims=dims,
                    seed=seed,
                    resolved_scale=resolved_scale,
                    n_jobs=n_jobs,
                    output_dir=output_dir,
                    normalisation=normalisation,
                    input_name=input_name,
                    screen_params=screen_params,
                    screen_values1=screen_values1,
                    screen_values2=screen_values2,
                    screen_range1=screen_range1,
                    screen_range2=screen_range2,
                    screen_grid=screen_grid,
                    log_dir=log_dir,
                    script_name=script_name,
                    verbose=verbose,
                    requested_scale=scale,
                )
                embedding_paths.append(tsv)
                if graph_file is not None:
                    graph_paths.append(graph_file)
        except Exception as exc:
            if on_failure == "abort":
                warn(
                    f"{method} failed ({type(exc).__name__}: {exc}); "
                    "stopping the run"
                )
                raise
            warn(f"{method} failed ({type(exc).__name__}: {exc}); skipping")
            divider()
            continue

    if not embedding_paths:
        raise RuntimeError(
            f"All DR methods failed for normalisation={normalisation}: {methods}"
        )

    merged_file = (
        output_dir / normalisation / f"{input_name}_{normalisation}_{dims}D_merged_embeddings.tsv"
    )
    merge_embedding_tsvs(embedding_paths, merged_file)
    info(f"merged  →  {normalisation}/{merged_file.name}")

    return merged_file, graph_paths


def _run_parameter_screen(
    X: pd.DataFrame,
    method: str,
    dims: int,
    seed: int,
    scale: str,
    output_dir: Path,
    normalisation: str,
    input_name: str,
    sequence_ids: list | pd.Index,
    n_jobs: int = 1,
    values1: list[str] | None = None,
    values2: list[str] | None = None,
    range1: list[str] | None = None,
    range2: list[str] | None = None,
    grid: str | None = None,
    log_dir: str | None = None,
    script_name: str | None = None,
    verbose: bool = False,
) -> list[Path]:
    """
    Perform parameter screening for a given DR method.
    Saves individual files for each parameter combination with sequence_id column.
    Returns list of saved paths.

    Grid resolution (values1/values2/range1/range2/grid) is handled by
    dr/screen_grid.py::resolve_method_grid() — see its docstring. No overrides
    given at all reproduces the original hardcoded 2D grid exactly. A 1D grid
    (axis2_vals is None) holds the second parameter fixed at this method's own
    scale-preset default from DR_HYPERPARAMS.
    """

    import pandas as pd
    import numpy as np
    import scipy.sparse as sparse
    from sklearn.decomposition import PCA, KernelPCA, SparsePCA
    from sklearn.manifold import TSNE, LocallyLinearEmbedding

    try:
        import umap
    except ImportError:
        umap = None

    from trimap import TRIMAP
    from pacmap import PaCMAP
    from pacmap.pacmap import LocalMAP

    from kmer_ord.vis.embedding_plots import (
        render_param_screen_density_grid,
        write_screen_manifest,
    )
    from kmer_ord.dr.screen_grid import resolve_method_grid, SCREEN_AXES

    output_paths = []
    # Labels only (filename + axis values). Kept separate from density_combos
    # so the screen still drops each combination's sequence_id column.
    manifest_rows: list[dict] = []
    # (axis1_value, axis2_value, coords_df) per combination — collected so a
    # single density grid can be rendered once per method after its loop,
    # without re-reading anything back from disk.
    density_combos: list[tuple[float, float, pd.DataFrame]] = []

    # single source of truth for embedding column names: save_embedding,
    # track_density and the render call below must all agree on these
    coord_cols = [f"{method}_{i+1}" for i in range(dims)]

    def save_embedding(embedding: np.ndarray, param_str: str):
        """Helper to save a DataFrame with sequence_id."""
        df = pd.DataFrame(embedding, columns=coord_cols)
        df.insert(0, "sequence_id", sequence_ids)
        out_file = output_dir / f"{input_name}_{normalisation}_{method}_{param_str}_{dims}D.tsv"
        df.to_csv(out_file, sep="\t", index=False)
        output_paths.append(out_file)
        return df

    def track_density(axis1_value: float, axis2_value: float, df: pd.DataFrame):
        if dims >= 2:
            # keep only the two coordinate columns the density renderer reads.
            # Retaining the full frame would hold one duplicated object-dtype
            # sequence_id column (~95 bytes/row) per grid combination for the
            # entire screen — a multi-GB accumulation on large read sets. The
            # .copy() detaches the slice from the full frame so the original
            # (and its sequence_id strings) is freed at end of iteration.
            coords = df[coord_cols[:2]].copy()
            density_combos.append((axis1_value, axis2_value, coords))

    # The model of the combination being fitted, so its record can be written
    # with what the model reports and not only the two screened values.
    current = {"model": None}

    def save_and_track(embedding, param_str, axis1_value, axis2_value):
        df = save_embedding(embedding, param_str)
        track_density(axis1_value, axis2_value, df)
        model = current["model"]
        effective = effective_params(model)
        screened = {axis1_name: axis1_value}
        if axis2_name is not None and axis2_name in effective:
            screened[axis2_name] = effective[axis2_name]
        write_params_record(
            output_paths[-1],
            method=method,
            normalisation=normalisation,
            dims=dims,
            kind="screen",
            set_params=screened,
            effective=effective,
            library=library_of(model),
            requested_scale=None,
            resolved_scale=scale,
            n_sequences=X.shape[0],
            n_features=X.shape[1],
            seed=seed,
            screened=screened,
        )
        manifest_rows.append({
            "filename": output_paths[-1].name,
            "axis1_name": axis1_name,
            "axis1_value": axis1_value,
            "axis2_name": axis2_name,
            "axis2_value": axis2_value,
        })

    def timed_fit(param_str, model):
        current["model"] = model
        with _dr_timer(
            label=f"dr_screen_{normalisation}_{method}_{param_str}",
            log_dir=log_dir,
            script_name=script_name,
            input_args=screened_axes_label(method, effective_params(model)).replace(" · ", "  "),
        ):
            return model.fit_transform(X)

    import time as _time

    pw = 36  # fixed width for params column so elapsed times align

    axis1_name, axis2_name = SCREEN_AXES[method] if method in SCREEN_AXES else (None, None)
    axis1_vals, axis2_vals = (
        resolve_method_grid(method, values1, values2, range1, range2, grid)
        if method in SCREEN_AXES else (None, None)
    )
    default_axis2 = DR_HYPERPARAMS.get(method, {}).get("default", {}).get(axis2_name)
    progress = _library_verbose_kwargs(method, verbose)

    if method == "umap":
        if axis2_vals is None:
            section(f"parameter screen  ·  umap  ({len(axis1_vals)} values, 1D)")
            for n in axis1_vals:
                t0 = _time.perf_counter()
                kwargs = {"n_neighbors": n}
                if default_axis2 is not None:
                    kwargs["min_dist"] = default_axis2
                model = umap.UMAP(
                    n_components=dims,
                    n_jobs=n_jobs,
                    **_with_library_verbose(method, verbose, kwargs),
                )
                embedding = timed_fit(f"n{n}", model)
                save_and_track(embedding, f"n{n}", n, default_axis2 or 0)
                info(f"{'n_neighbors=' + str(n):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")
        else:
            section(f"parameter screen  ·  umap  ({len(axis1_vals) * len(axis2_vals)} combinations)")
            for n in axis1_vals:
                for m in axis2_vals:
                    t0 = _time.perf_counter()
                    model = umap.UMAP(n_components=dims, n_neighbors=n, min_dist=m, n_jobs=n_jobs, **progress)
                    embedding = timed_fit(f"n{n}_min{m}", model)
                    save_and_track(embedding, f"n{n}_min{m}", n, m)
                    info(f"{'n_neighbors=' + str(n) + '  min_dist=' + str(m):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")

    elif method == "tsne":
        if axis2_vals is None:
            section(f"parameter screen  ·  tsne  ({len(axis1_vals)} values, 1D)")
            for p in axis1_vals:
                t0 = _time.perf_counter()
                kwargs = {"perplexity": p}
                if default_axis2 is not None:
                    kwargs["learning_rate"] = default_axis2
                model = TSNE(
                    n_components=dims,
                    max_iter=1000,
                    random_state=seed,
                    n_jobs=n_jobs,
                    **_with_library_verbose(method, verbose, kwargs),
                )
                embedding = timed_fit(f"p{p}", model)
                save_and_track(embedding, f"p{p}", p, default_axis2 or 0)
                info(f"{'perplexity=' + str(p):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")
        else:
            section(f"parameter screen  ·  tsne  ({len(axis1_vals) * len(axis2_vals)} combinations)")
            for p in axis1_vals:
                for lr in axis2_vals:
                    t0 = _time.perf_counter()
                    model = TSNE(n_components=dims, perplexity=p, learning_rate=lr,
                                 max_iter=1000, random_state=seed, n_jobs=n_jobs, **progress)
                    embedding = timed_fit(f"p{p}_lr{lr}", model)
                    save_and_track(embedding, f"p{p}_lr{lr}", p, lr)
                    info(f"{'perplexity=' + str(p) + '  learning_rate=' + str(lr):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")

    elif method == "trimap":
        if axis2_vals is None:
            section(f"parameter screen  ·  trimap  ({len(axis1_vals)} values, 1D)")
            for n in axis1_vals:
                t0 = _time.perf_counter()
                kwargs = {"n_inliers": n}
                if default_axis2 is not None:
                    kwargs["weight_temp"] = default_axis2
                model = TRIMAP(n_dims=dims, **_with_library_verbose(method, verbose, kwargs))
                embedding = timed_fit(f"inliers{n}", model)
                save_and_track(embedding, f"inliers{n}", n, default_axis2 or 0)
                info(f"{'n_inliers=' + str(n):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")
        else:
            section(f"parameter screen  ·  trimap  ({len(axis1_vals) * len(axis2_vals)} combinations)")
            for n in axis1_vals:
                for w in axis2_vals:
                    t0 = _time.perf_counter()
                    model = TRIMAP(n_dims=dims, n_inliers=n, weight_temp=w, **progress)
                    embedding = timed_fit(f"inliers{n}_weighttemp{w}", model)
                    save_and_track(embedding, f"inliers{n}_weighttemp{w}", n, w)
                    info(f"{'n_inliers=' + str(n) + '  weight_temp=' + str(w):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")

    elif method == "pacmap":
        if axis2_vals is None:
            section(f"parameter screen  ·  pacmap  ({len(axis1_vals)} values, 1D)")
            for n in axis1_vals:
                t0 = _time.perf_counter()
                kwargs = {"n_neighbors": n}
                if default_axis2 is not None:
                    kwargs["FP_ratio"] = default_axis2
                model = PaCMAP(n_components=dims, **_with_library_verbose(method, verbose, kwargs))
                embedding = timed_fit(f"n{n}", model)
                save_and_track(embedding, f"n{n}", n, default_axis2 or 0)
                info(f"{'n_neighbors=' + str(n):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")
        else:
            section(f"parameter screen  ·  pacmap  ({len(axis1_vals) * len(axis2_vals)} combinations)")
            for n in axis1_vals:
                for fp in axis2_vals:
                    t0 = _time.perf_counter()
                    model = PaCMAP(n_components=dims, n_neighbors=n, FP_ratio=fp, **progress)
                    embedding = timed_fit(f"n{n}_FPratio{fp}", model)
                    save_and_track(embedding, f"n{n}_FPratio{fp}", n, fp)
                    info(f"{'n_neighbors=' + str(n) + '  FP_ratio=' + str(fp):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")

    elif method == "localmap":
        if axis2_vals is None:
            section(f"parameter screen  ·  localmap  ({len(axis1_vals)} values, 1D)")
            for n in axis1_vals:
                t0 = _time.perf_counter()
                kwargs = {"n_neighbors": n}
                if default_axis2 is not None:
                    kwargs["FP_ratio"] = default_axis2
                model = LocalMAP(n_components=dims, **_with_library_verbose(method, verbose, kwargs))
                embedding = timed_fit(f"n{n}", model)
                save_and_track(embedding, f"n{n}", n, default_axis2 or 0)
                info(f"{'n_neighbors=' + str(n):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")
        else:
            section(f"parameter screen  ·  localmap  ({len(axis1_vals) * len(axis2_vals)} combinations)")
            for n in axis1_vals:
                for fp in axis2_vals:
                    t0 = _time.perf_counter()
                    model = LocalMAP(n_components=dims, n_neighbors=n, FP_ratio=fp, **progress)
                    embedding = timed_fit(f"n{n}_FPratio{fp}", model)
                    save_and_track(embedding, f"n{n}_FPratio{fp}", n, fp)
                    info(f"{'n_neighbors=' + str(n) + '  FP_ratio=' + str(fp):<{pw}}  {_fmt_time(_time.perf_counter() - t0)}")

    else:
        raise ValueError(f"Parameter screening not implemented for method: {method}")

    if manifest_rows:
        write_screen_manifest(output_dir, manifest_rows)

    # Default output: a per-panel density grid, rendered once per method,
    # requiring no feature/label join — see vis/embedding_plots.py's
    # render_param_screen_density_grid() docstring for why panels are scaled
    # independently rather than to a shared axis range.
    if density_combos:
        render_param_screen_density_grid(
            combos=density_combos,
            axis1_name=axis1_name,
            axis2_name=axis2_name,
            xcol=coord_cols[0],
            ycol=coord_cols[1],
            outdir=output_dir,
            method=method,
        )

    return output_paths