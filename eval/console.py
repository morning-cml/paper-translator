"""Windows GBK-safe and windowed-mode (`console=False`) safe console & JSON helpers."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

_LOG_SINK: Callable[[str], None] | None = None


def set_log_sink(sink: Callable[[str], None] | None) -> None:
    """Register an optional callback receiving all `safe_print` lines (e.g. file logger)."""
    global _LOG_SINK
    _LOG_SINK = sink


def encode_for_stream(text: str, stream: TextIO | None = None) -> str:
    """Return a version of `text` guaranteed to encode on `stream` without UnicodeEncodeError."""
    target = stream if stream is not None else sys.stdout
    encoding = (getattr(target, "encoding", None) if target is not None else None) or "utf-8"
    try:
        text.encode(encoding, errors="strict")
        return text
    except UnicodeEncodeError:
        return text.encode(encoding, errors="replace").decode(encoding, errors="replace")
    except LookupError:
        return text.encode("ascii", errors="replace").decode("ascii", errors="replace")


def safe_print(
    text: str = "",
    *,
    stream: TextIO | None = None,
    flush: bool = True,
) -> None:
    """Print `text` safely on Windows cp936/GBK, POSIX, and console-less GUI builds."""
    sink = _LOG_SINK
    if sink is not None:
        with contextlib.suppress(Exception):
            sink(text)

    target = stream if stream is not None else sys.stdout
    if target is None:
        return
    if sink is not None and getattr(target, "_is_log_backed", False):
        return

    safe_text = encode_for_stream(text, target)
    with contextlib.suppress(OSError, ValueError):
        print(safe_text, file=target, flush=flush)


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Atomically persist JSON via a same-directory unique `.part` file and `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target
