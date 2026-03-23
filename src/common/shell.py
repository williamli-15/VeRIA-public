from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any


def run_cmd(
    cmd: list[str] | tuple[str, ...],
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | float | None = None,
) -> dict[str, Any]:
    start = time.time()
    completed = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        timeout=timeout,
        capture_output=True,
        text=True,
        check=False,
    )
    duration_sec = time.time() - start
    return {
        "cmd": list(cmd),
        "cwd": str(cwd) if cwd is not None else None,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "duration_sec": duration_sec,
    }
