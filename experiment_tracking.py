"""Utilities for traceable experiment identifiers and atomic result records."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import torch
import torchvision


UNKNOWN_GIT_COMMIT = "unknown"
_INVALID_WINDOWS_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def sanitize_run_name(run_name: str | None) -> str | None:
    """Return a path-safe readable run name while preserving Unicode text."""
    if run_name is None:
        return None

    cleaned = _INVALID_WINDOWS_PATH_CHARS.sub("-", run_name.strip())
    cleaned = re.sub(r"\s+", "-", cleaned)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "-")
    cleaned = cleaned.strip(" .-_")[:64]
    if not cleaned:
        cleaned = "run"
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"run-{cleaned}"
    return cleaned


def build_run_id(
    started_at: datetime,
    model_name: str,
    seed: int,
    results_dir: Path,
    run_name: str | None = None,
) -> str:
    """Build a readable run identifier and avoid existing result filenames."""
    readable_name = sanitize_run_name(run_name) or model_name
    base_run_id = (
        f"{started_at.strftime('%Y%m%d_%H%M%S')}_"
        f"{readable_name}_seed{seed}"
    )
    candidate = base_run_id
    suffix = 2
    while (results_dir / f"{candidate}.json").exists():
        candidate = f"{base_run_id}_{suffix}"
        suffix += 1
    return candidate


def _find_git_executable() -> str | None:
    git_executable = shutil.which("git")
    if git_executable:
        return git_executable

    if os.name == "nt":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidate = Path(program_files) / "Git" / "cmd" / "git.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def get_git_commit(project_root: Path) -> str:
    """Return the current commit SHA without making experiment runs fail."""
    git_executable = _find_git_executable()
    if git_executable is None:
        return UNKNOWN_GIT_COMMIT

    try:
        completed = subprocess.run(
            [git_executable, "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
            creationflags=(
                subprocess.CREATE_NO_WINDOW
                if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            ),
        )
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_GIT_COMMIT

    commit = completed.stdout.strip()
    if completed.returncode != 0 or not commit:
        return UNKNOWN_GIT_COMMIT
    return commit


def collect_environment_metadata(
    device: torch.device,
) -> dict[str, str | None]:
    """Collect runtime versions and device information for a run record."""
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None
    )
    return {
        "device": str(device),
        "gpu_name": gpu_name,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
    }


def load_json_file(path: Path) -> dict[str, Any]:
    """Load one UTF-8 JSON object."""
    with Path(path).open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)
    if not isinstance(data, dict):
        raise ValueError(f"JSON 顶层必须是对象: {path}")
    return data


def find_latest_run_record(model_name: str, results_dir: Path) -> Path:
    """Return the newest formal run JSON for one model."""
    candidates = sorted(
        Path(results_dir).glob("*.json"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )
    for candidate in candidates:
        try:
            record = load_json_file(candidate)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if record.get("model_name") == model_name:
            return candidate
    raise FileNotFoundError(
        f"在 {Path(results_dir).resolve()} 中找不到模型 {model_name} 的运行记录"
    )


def write_experiment_record(
    record: Mapping[str, Any],
    results_dir: Path,
) -> Path:
    """Atomically write one UTF-8 JSON record without replacing an old run."""
    run_id = str(record.get("run_id", "")).strip()
    if not run_id:
        raise ValueError("实验记录缺少有效的 run_id")

    results_dir.mkdir(parents=True, exist_ok=True)
    destination = results_dir / f"{run_id}.json"
    return write_json_atomic(record, destination, overwrite=False)


def write_json_atomic(
    data: Mapping[str, Any],
    destination: Path,
    *,
    overwrite: bool,
) -> Path:
    """Write JSON through a same-directory temporary file and atomic replace."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"结果文件已存在，不允许覆盖: {destination}")

    safe_stem = sanitize_run_name(destination.stem) or "result"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{safe_stem}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(
                dict(data),
                temporary_file,
                ensure_ascii=False,
                indent=2,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        if destination.exists() and not overwrite:
            raise FileExistsError(f"结果文件已存在，不允许覆盖: {destination}")
        os.replace(temporary_path, destination)
        temporary_path = None
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
