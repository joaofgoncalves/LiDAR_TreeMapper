from __future__ import annotations

from pathlib import Path


def iter_lidar_files(root: Path, recursive: bool = False) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    files = [path for path in root.glob(pattern) if path.is_file() and path.suffix.lower() in {".las", ".laz"}]
    return sorted(files)


def safe_stem(path: Path) -> str:
    return path.stem.replace(" ", "_")
