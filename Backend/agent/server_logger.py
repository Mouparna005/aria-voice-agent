"""
Server file logging for ws_server.py.

Tees stdout/stderr and attaches a rotating file handler to Python/Uvicorn
loggers so every terminal message, pipeline step, and traceback is saved
to Backend/logs/ws_server.log without changing console output.
"""
import io
import logging
import os
import sys
import threading
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
_SETUP_LOCK = threading.Lock()
_INITIALIZED = False


class _TeeStream(io.TextIOBase):
    """Forwards writes to the original console stream and a thread-safe log file."""

    def __init__(self, primary, log_file, lock: threading.Lock):
        self._primary = primary
        self._log_file = log_file
        self._lock = lock
        self._at_line_start = True

    @property
    def encoding(self):
        return getattr(self._primary, "encoding", "utf-8")

    def isatty(self):
        return getattr(self._primary, "isatty", lambda: False)()

    def fileno(self):
        return self._primary.fileno()

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            try:
                self._primary.write(data)
                self._primary.flush()
            except Exception:
                pass
            try:
                # Prefix bare lines that do not already start with a timestamp
                for chunk in data.splitlines(keepends=True):
                    if self._at_line_start and chunk.strip() and not chunk.lstrip().startswith("[20"):
                        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        self._log_file.write(f"[{ts}] {chunk}")
                    else:
                        self._log_file.write(chunk)
                    self._at_line_start = chunk.endswith(("\n", "\r"))
                self._log_file.flush()
            except Exception:
                pass
        return len(data)

    def flush(self):
        with self._lock:
            for stream in (self._primary, self._log_file):
                try:
                    stream.flush()
                except Exception:
                    pass


def setup_server_logging(log_dir: Optional[Path] = None, filename: str = "ws_server.log") -> Optional[Path]:
    """Enables rotating file logging for stdout, stderr, and uvicorn/root loggers."""
    global _INITIALIZED
    enabled = os.getenv("AGENT_SERVER_LOG", "on").strip().lower() not in ("off", "0", "false", "no")
    if not enabled:
        return None

    with _SETUP_LOCK:
        target_dir = Path(log_dir or os.getenv("AGENT_LOG_DIR", str(BASE_DIR / "logs")))
        if not target_dir.is_absolute():
            target_dir = BASE_DIR / target_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        log_path = target_dir / filename

        if _INITIALIZED:
            return log_path

        # Rotate when ws_server.log exceeds 10 MB (keep 7 backups)
        max_bytes = int(os.getenv("AGENT_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
        backup_count = int(os.getenv("AGENT_LOG_BACKUPS", "7"))
        if log_path.exists() and log_path.stat().st_size >= max_bytes:
            handler = RotatingFileHandler(str(log_path), maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
            handler.doRollover()
            handler.close()

        lock = threading.Lock()
        log_file = open(log_path, mode="a", encoding="utf-8", buffering=1)
        log_file.write(f"\n=== Server Log Started {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")

        sys.stdout = _TeeStream(sys.stdout, log_file, lock)
        sys.stderr = _TeeStream(sys.stderr, log_file, lock)

        # Ensure uvicorn/FastAPI loggers propagate into our tee'd streams without duplicate file writes
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=False)
        _INITIALIZED = True
        return log_path

