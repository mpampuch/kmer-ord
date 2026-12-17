import logging
import os
import re
import subprocess
import threading
from datetime import datetime
from pathlib import Path

from rich.console import Console

console = Console(highlight=False)

# Bound before the instance overrides below. Console.rule renders by calling
# self.print, so the print wrapper must not mirror again while rule() is
# already copying that line onto the file console.
_terminal_print = console.print
_terminal_rule = console.rule
_log_file = None
_log_console: Console | None = None
_inside_rule = False


# Flask worker threads and the bin-export thread print at the same time as
# the main thread. Rich consoles are not safe for interleaved writers, and a
# half-written line would also split its timestamp prefix.
_print_lock = threading.RLock()


class _TimestampedLog:
    """File wrapper that starts every log line with a wall-clock timestamp.

    Only the file copy is stamped. The terminal keeps its plain layout, and
    blank lines stay blank so section spacing survives in the log.
    """

    def __init__(self, handle):
        self._handle = handle
        self._at_line_start = True

    def write(self, text):
        if not text:
            return 0
        out = []
        for piece in text.splitlines(keepends=True):
            if self._at_line_start and piece.strip():
                out.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S  "))
            out.append(piece)
            self._at_line_start = piece.endswith("\n")
        self._handle.write("".join(out))
        return len(text)

    def flush(self):
        self._handle.flush()

    def close(self):
        self._handle.close()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return self._handle.encoding


def _print(*args, **kwargs):
    with _print_lock:
        _terminal_print(*args, **kwargs)
        if _log_console is None or _log_file is None or _inside_rule:
            return
        # A file has no right margin. Wrapping a long path at the terminal
        # width split it across lines and made the log hard to search.
        log_kwargs = dict(kwargs)
        log_kwargs.setdefault("soft_wrap", True)
        _log_console.print(*args, **log_kwargs)
        _log_file.flush()


def _rule(*args, **kwargs):
    global _inside_rule
    with _print_lock:
        _inside_rule = True
        try:
            _terminal_rule(*args, **kwargs)
        finally:
            _inside_rule = False
        if _log_console is None or _log_file is None:
            return
        _log_console.rule(*args, **kwargs)
        _log_file.flush()


console.print = _print
console.rule = _rule


def close_run_log() -> None:
    """Stop mirroring and close the log file. Safe when no log is open."""
    global _log_file, _log_console
    with _print_lock:
        _log_console = None
        if _log_file is not None:
            _log_file.flush()
            _log_file.close()
            _log_file = None


def enable_run_log(path) -> None:
    """Append a plain-text copy of console output to path, flushed each line.

    A second call closes the previous file first. The parent directory is
    created so the banner can be logged before Context builds the output tree.
    """
    global _log_file, _log_console
    close_run_log()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _print_lock:
        _log_file = _TimestampedLog(path.open("a", encoding="utf-8", buffering=1))
        _log_console = Console(
            file=_log_file,
            force_terminal=False,
            highlight=False,
            # Room for the timestamp prefix without re-wrapping terminal lines.
            width=max(console.width, 120),
        )


def run_log_path():
    """Path of the open run log, or None when no log is open."""
    handle = _log_file
    if handle is None:
        return None
    return Path(handle._handle.name)


def log_only(message: str) -> None:
    """Write one line to the run log without printing it on the terminal.

    For output the terminal already shows through another channel, such as
    the web server's request lines on stderr.
    """
    with _print_lock:
        if _log_console is None or _log_file is None:
            return
        _log_console.print(f"    {message}", markup=False, highlight=False, soft_wrap=True)
        _log_file.flush()


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class _RunLogHandler(logging.Handler):
    """Copy records from a stdlib logger into the run log."""

    def emit(self, record):
        try:
            text = _ANSI.sub("", record.getMessage())
        except Exception:
            return
        for line in text.splitlines():
            if line.strip():
                log_only(line.strip())


def mirror_logger_to_run_log(name: str) -> None:
    """Send a stdlib logger's records to the run log as well as its own handlers.

    Flask's request lines go through the ``werkzeug`` logger to stderr and
    never touch the kmer-ord console, which left the binner's log empty.
    """
    logger = logging.getLogger(name)
    if any(isinstance(handler, _RunLogHandler) for handler in logger.handlers):
        return
    logger.addHandler(_RunLogHandler())
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)


def format_duration(seconds) -> str:
    """Seconds as a duration a person can read at a glance.

    Under a minute keeps one decimal (4.2s) because stage timings that short
    are compared with each other. Longer runs drop to whole seconds.
    """
    if seconds in (None, "", "N/A"):
        return "N/A"
    try:
        total = float(seconds)
    except (TypeError, ValueError):
        return str(seconds)
    if total < 0:
        return f"{total:.1f}s"
    if total < 60:
        return f"{total:.1f}s"
    whole = int(round(total))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def section(title: str) -> None:
    console.print()
    console.rule(title, align="left", style="Dim")

def info(message: str) -> None:
    console.print(f"    {message}", markup=False, highlight=False)

def warn(message: str) -> None:
    console.print(f"    WARNING  {message}", style="Dim", markup=False, highlight=False)

def divider() -> None:
    console.print("    " + "─" * 52, style="Dim")


# tqdm redraws the current line with carriage returns. A pipe delivers those
# updates as one chunk, and writing them would fill the run log with bars.
_PROGRESS_BAR = re.compile(r"^\s*\d+%\|")


def _iter_log_lines(stream):
    for chunk in stream:
        for piece in str(chunk).split("\n"):
            # A trailing \r is the newline half of \r\n, not a redraw.
            piece = piece.rstrip("\r")
            if "\r" in piece:
                piece = piece.rsplit("\r", 1)[-1]
            if not piece.strip() or _PROGRESS_BAR.match(piece):
                continue
            yield piece


def run_logged_command(cmd, *, check: bool = False, verbose: bool = False, keep=None) -> int:
    """Run cmd and copy its output onto the kmer-ord console.

    The command should include ``conda run --no-capture-output`` so conda
    does not hold the child's output until it exits. PYTHONUNBUFFERED makes
    Python children flush each print through the pipe.

    ``verbose`` prints every complete line. Otherwise ``keep(line)`` decides,
    and ``keep=None`` keeps every complete line. Progress-bar redraws are
    always dropped. Returns the exit code. ``check=True`` raises
    ``CalledProcessError`` after the stream has been printed.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    stream = proc.stdout
    if stream is None:
        raise RuntimeError("logged command was started without a stdout pipe")
    try:
        for line in _iter_log_lines(stream):
            if verbose or keep is None or keep(line):
                console.print(line, markup=False, highlight=False)
    finally:
        if hasattr(stream, "read"):
            stream.read()
        code = proc.wait()
    if check and code != 0:
        raise subprocess.CalledProcessError(code, cmd)
    return code
