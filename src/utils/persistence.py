"""Google Drive mounting, atomic checkpoint persistence, and real-time logging utilities."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import torch

DEFAULT_DRIVE_DIR = "/content/drive/MyDrive/research_checkpoints/dendritic-swr"


def mount_google_drive(checkpoint_dir: str, local_mode: bool = False) -> Path:
    """Mount Google Drive (unless local_mode=True) and verify the checkpoint directory is writable."""
    target = Path(checkpoint_dir)

    if local_mode:
        target.mkdir(parents=True, exist_ok=True)
        return target

    drive_root = Path("/content/drive")
    mydrive = drive_root / "MyDrive"

    if not mydrive.exists():
        try:
            from google.colab import drive  # type: ignore

            drive.mount(str(drive_root), force_remount=False)
        except Exception as exc:
            raise RuntimeError(
                "Failed to mount Google Drive at /content/drive. "
                "Refusing to fall back to ephemeral local storage."
            ) from exc

    if not mydrive.exists() or not mydrive.is_dir():
        raise RuntimeError(
            f"Google Drive directory '{mydrive}' does not exist after mount. "
            "Refusing to fall back to ephemeral /content/ or /tmp/."
        )

    target.mkdir(parents=True, exist_ok=True)

    probe_path = target / f".write_probe_{os.getpid()}"
    try:
        with open(probe_path, "w", encoding="utf-8") as f:
            f.write("ok")
            f.flush()
            os.fsync(f.fileno())
        probe_path.unlink(missing_ok=True)
    except Exception as exc:
        raise RuntimeError(f"Checkpoint directory '{target}' on Google Drive is not writable.") from exc

    return target


def atomic_torch_save(obj: Any, target_path: Path) -> None:
    """Atomically save a PyTorch object using a temp file + fsync + os.replace."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_json_save(obj: Any, target_path: Path) -> None:
    """Atomically write a JSON-serializable object using a temp file + fsync + os.replace."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def append_jsonl(record: dict[str, Any], log_path: Path) -> None:
    """Append a single JSON record to a JSONL file and fsync immediately."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class _FlushingFileHandler(logging.FileHandler):
    """FileHandler that flushes after every emitted log record."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def setup_drive_logger(log_path: Path, name: str = "dendritic_swr") -> logging.Logger:
    """Configure a logger writing simultaneously to stdout and Google Drive train.log."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = _FlushingFileHandler(str(log_path), mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def verify_required_artifacts(
    checkpoint_dir: Path,
    required_files: Iterable[str] = ("best.pt", "final_results.json"),
) -> bool:
    """Return True iff every required file exists in checkpoint_dir and is non-empty."""
    checkpoint_dir = Path(checkpoint_dir)
    for fname in required_files:
        fpath = checkpoint_dir / fname
        if not fpath.exists() or not fpath.is_file():
            return False
        if fpath.stat().st_size <= 0:
            return False
    return True
