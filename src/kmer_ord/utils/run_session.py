# src/kmer_ord/utils/run_session.py
"""One logging and benchmarking setup shared by every kmer-ord command.

Each command used to open the run log itself, and several did not: visualise
and inject wrote no kmer-ord.log, and the binner opened one that stayed empty.
``logged_run`` gives every command the same three things in its output folder:

- kmer-ord.log, with a header that says what was run and where, and a footer
  with the runtime, peak memory and exit status (also when the command fails);
- benchmarking/benchmark_log.tsv and benchmark_hr_log.tsv, with one row for
  the whole command in addition to any stage rows the command writes;
- a stage summary table in the log and on the terminal.
"""
import datetime
import functools
import os
import platform
import resource
import shlex
import signal
import socket
import sys
import threading
from pathlib import Path

from kmer_ord.utils.benchmark import (
    BenchmarkTimer,
    _get_git_commit,
    add_row_listener,
    format_bytes,
    remove_row_listener,
)
from kmer_ord.utils.logging_utils import (
    close_run_log,
    console,
    enable_run_log,
    format_duration,
    info,
    section,
    warn,
)


def available_cpus() -> int:
    """CPUs this process may use. A Slurm job sees its allocation, not the node."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def memory_limit_bytes():
    """Memory limit of the enclosing cgroup, or None when there is none.

    Walks up from this process's cgroup because Slurm sets the limit on the
    job or step cgroup, not always on the leaf the process sits in.
    """
    try:
        with open("/proc/self/cgroup") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    best = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        controllers, path = parts[1], parts[2]
        if controllers == "":
            root, leaf = "/sys/fs/cgroup", "memory.max"
        elif "memory" in controllers.split(","):
            root, leaf = "/sys/fs/cgroup/memory", "memory.limit_in_bytes"
        else:
            continue
        current = path
        while True:
            candidate = f"{root}{current}/{leaf}" if current not in ("", "/") else f"{root}/{leaf}"
            try:
                with open(candidate) as handle:
                    raw = handle.read().strip()
                if raw != "max":
                    value = int(raw)
                    # cgroup v1 reports "no limit" as a number near 2**63.
                    if value < 1 << 60:
                        best = value if best is None else min(best, value)
            except (OSError, ValueError):
                pass
            if current in ("", "/"):
                break
            current = current.rsplit("/", 1)[0]
    return best


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("kmer-ord")
    except Exception:
        return "unknown"


def _peak_memory_bytes() -> int:
    """Lifetime peak RSS of this process plus its largest finished child."""
    scale = 1 if sys.platform == "darwin" else 1024
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    return max(own, children)


class RunSession:
    """Header, footer, stage summary and one whole-command benchmark row."""

    def __init__(self, command: str, output_dir, params: dict | None = None):
        self.command = command
        self.output_dir = Path(output_dir).absolute()
        self.params = params or {}
        self.start_time = None
        self.rows = []
        self._rows_lock = threading.Lock()
        self._timer = None
        self._old_sigterm = None

    # -- stage rows ------------------------------------------------------
    def _on_row(self, row):
        with self._rows_lock:
            self.rows.append(row)

    # -- header ----------------------------------------------------------
    def _print_header(self):
        section(f"kmer-ord {self.command}: run information")
        argv = " ".join(shlex.quote(arg) for arg in sys.argv)
        limit = memory_limit_bytes()
        job = os.environ.get("SLURM_JOB_ID")
        rows = [
            ("command", argv),
            ("version", f"kmer-ord {_version()} (commit {_get_git_commit()}), Python {platform.python_version()}"),
            ("host", socket.gethostname() + (f" (Slurm job {job})" if job else "")),
            ("resources", f"{available_cpus()} CPUs available, memory limit "
                          f"{format_bytes(limit) if limit else 'none detected'}"),
            ("started", self.start_time.isoformat(timespec="seconds")),
            ("working dir", os.getcwd()),
            ("log", str(self.output_dir / "kmer-ord.log")),
            ("benchmarks", str(self.output_dir / "benchmarking")),
        ]
        for key, value in rows:
            info(f"{key:<12} {value}")

    # -- footer ----------------------------------------------------------
    def _print_summary(self, status: str, error: str | None):
        end_time = datetime.datetime.now()
        with self._rows_lock:
            rows = [row for row in self.rows if row["stage_label"] != self._total_label]
        section(f"kmer-ord {self.command}: summary")
        if rows:
            info(f"{'stage':<34} {'wall':>11} {'cpu':>11} {'peak memory':>12}  status")
            for row in rows:
                label = str(row["stage_label"])
                if row.get("parent_label"):
                    label = "  " + label
                peak = max(row.get("peak_rss_self_bytes") or 0, row.get("peak_rss_children_bytes") or 0)
                info(
                    f"{label[:34]:<34} {format_duration(row['wall_time_s']):>11} "
                    f"{format_duration(row['cpu_time_s']):>11} {format_bytes(peak):>12}  {row['status']}"
                )
        runtime = (end_time - self.start_time).total_seconds()
        info(f"finished     {end_time.isoformat(timespec='seconds')}")
        info(f"runtime      {format_duration(runtime)}")
        info(f"peak memory  {format_bytes(_peak_memory_bytes())}")
        if error:
            warn(f"status       {status}: {error}")
        else:
            info(f"status       {status}")

    @property
    def _total_label(self):
        return f"{self.command}_total"

    # -- context manager -------------------------------------------------
    def __enter__(self):
        self.start_time = datetime.datetime.now()
        self._created_dir = not self.output_dir.exists()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        enable_run_log(self.output_dir / "kmer-ord.log")
        self._print_header()
        add_row_listener(self._on_row)
        self._timer = BenchmarkTimer(
            label=self._total_label,
            log_dir=str(self.output_dir / "benchmarking"),
            script_name=self.command,
            input_file=self.params.get("input_file"),
            input_args=self.params.get("input_args"),
            as_parent=False,
        )
        self._timer.__enter__()
        # scancel and a plain kill send SIGTERM. Turn it into an exception so
        # the footer and the benchmark row are still written.
        if threading.current_thread() is threading.main_thread():
            try:
                self._old_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
            except (ValueError, OSError):
                self._old_sigterm = None
        return self

    @staticmethod
    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt("terminated by signal")

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._old_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, self._old_sigterm)
            except (ValueError, OSError):
                pass
        status, error = "ok", None
        timer_exc = (exc_type, exc_val, exc_tb)
        if exc_type is not None:
            code = getattr(exc_val, "exit_code", getattr(exc_val, "code", None))
            if issubclass(exc_type, KeyboardInterrupt):
                # Ctrl+C is how an interactive session such as the binner ends.
                status = "stopped by user"
                timer_exc = (None, None, None)
            elif issubclass(exc_type, SystemExit) or exc_type.__name__ == "Exit":
                if code in (0, None):
                    timer_exc = (None, None, None)
                else:
                    status, error = "failed", f"exit code {code}"
            else:
                status, error = "failed", f"{exc_type.__name__}: {exc_val}"
        try:
            self._timer.__exit__(*timer_exc)
        finally:
            remove_row_listener(self._on_row)
        try:
            self._print_summary(status, error)
            console.print()
        finally:
            close_run_log()
        if exc_type is not None and _is_usage_error(exc_val):
            self._discard_if_only_ours()
        return False

    def _discard_if_only_ours(self):
        """Remove the folder this run created when the options were rejected.

        Option checks that run inside a command (a flag combination, a method
        name) fail after the log is open. A mistyped command line must not
        leave an output folder behind, so the folder is removed again, but
        only if this run created it and it holds nothing except this run's
        own log and benchmark files.
        """
        if not self._created_dir:
            return
        ours = {
            self.output_dir / "kmer-ord.log",
            self.output_dir / "benchmarking",
            self.output_dir / "benchmarking" / "benchmark_log.tsv",
            self.output_dir / "benchmarking" / "benchmark_hr_log.tsv",
        }
        try:
            present = set(self.output_dir.rglob("*"))
            if not present <= ours:
                return
            for path in sorted(present, key=lambda item: len(item.parts), reverse=True):
                path.rmdir() if path.is_dir() else path.unlink()
            self.output_dir.rmdir()
        except OSError:
            pass


def _is_usage_error(exc) -> bool:
    """True for a rejected command line (click's UsageError and BadParameter).

    Matched by class name because Typer may raise these from its own bundled
    copy of click, which is not the importable ``click`` package.
    """
    return any(cls.__name__ == "UsageError" for cls in type(exc).__mro__)


def logged_run(command: str, output_dir, input_file=None):
    """Decorator for a CLI command: open the log, time the run, print a summary.

    ``output_dir`` and ``input_file`` are callables that take the command's
    keyword arguments, because each command derives its output folder
    differently (an option, the database's folder, the output file's folder).
    """
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            params = {}
            if input_file is not None:
                try:
                    params["input_file"] = input_file(kwargs)
                except Exception:
                    params["input_file"] = None
            target = output_dir(kwargs)
            if target is None:
                # Nowhere sensible to write a log; let the command report it.
                return func(*args, **kwargs)
            with RunSession(command, target, params):
                return func(*args, **kwargs)
        return wrapper
    return decorate
