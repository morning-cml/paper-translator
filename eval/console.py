"""Windows GBK-safe console output and atomic JSON persistence helpers."""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, TextIO


def encode_for_stream(text: str, stream: TextIO | None = None) -> str:
    """Return a version of `text` guaranteed to encode on `stream` without UnicodeEncodeError."""
    target = stream if stream is not None else sys.stdout
    encoding = getattr(target, "encoding", None) or "utf-8"
    try:
        text.encode(encoding, errors="strict")
        return text
    except UnicodeEncodeError:
        return text.encode(encoding, errors="replace").decode(encoding, errors="replace")
    except LookupError:
        return text.encode("ascii", errors="replace").decode("ascii", errors="replace")


def safe_print(text: str = "", *, stream: TextIO | None = None) -> None:
    """Print `text` safely on Windows cp936/GBK and POSIX terminals alike."""
    target = stream if stream is not None else sys.stdout
    safe_text = encode_for_stream(text, target)
    print(safe_text, file=target)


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
