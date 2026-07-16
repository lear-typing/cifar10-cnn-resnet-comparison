"""Run train.py with live output while saving the latest local log."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main() -> int:
    # Keep Windows terminals and the UTF-8 log consistent.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    project_root = Path(__file__).resolve().parent
    python_executable = project_root / ".venv" / "Scripts" / "python.exe"
    train_script = project_root / "train.py"
    log_dir = project_root / "logs"
    log_path = log_dir / "last_run.log"

    if not python_executable.is_file():
        raise FileNotFoundError("Windows virtual environment is missing. Run setup_windows.ps1 first.")

    log_dir.mkdir(parents=True, exist_ok=True)
    command = [str(python_executable), "-u", str(train_script), *sys.argv[1:]]
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    header = [
        f"Started: {started_at}",
        f"Working directory: {project_root}",
        f"Command: {subprocess.list2cmdline(command)}",
        "-" * 80,
    ]

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        for line in header:
            print(line, flush=True)
            print(line, file=log_file, flush=True)

        process = subprocess.Popen(
            command,
            cwd=project_root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        assert process.stdout is not None
        try:
            for output_line in process.stdout:
                print(output_line, end="", flush=True)
                log_file.write(output_line)
        except KeyboardInterrupt:
            process.terminate()
            print("\nTraining interrupted.", flush=True)
            log_file.write("\nTraining interrupted.\n")
        finally:
            return_code = process.wait()

        finished = f"Finished with exit code {return_code}. Log: {log_path}"
        print(finished, flush=True)
        print(finished, file=log_file, flush=True)
        return return_code


if __name__ == "__main__":
    raise SystemExit(main())
