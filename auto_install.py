"""Utility to ensure local Python dependencies are installed.

This script reads the project's ``requirements.txt`` and installs any
missing or incompatible packages using ``pip``. It supports a dry-run
mode so you can check what would be installed without making changes.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
from pathlib import Path


def load_requirements(path: Path) -> list[str]:
    """Return a list of requirements from ``requirements.txt``.

    Blank lines and comments are ignored so the file can include inline
    notes about dependencies when needed.
    """

    requirements: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        trimmed = line.strip()
        if not trimmed or trimmed.startswith("#"):
            continue
        requirements.append(trimmed)
    return requirements


def _module_name_from_requirement(requirement: str) -> str:
    """Derive an importable module name from a requirement string."""

    base = re.split(r"[<>=!~]", requirement, maxsplit=1)[0].strip()
    alias_map = {"scikit-learn": "sklearn"}
    return alias_map.get(base, base).replace("-", "_")


def find_missing_requirements(requirements: list[str]) -> list[str]:
    """Identify requirements that are missing in the current environment."""

    missing: list[str] = []
    for requirement in requirements:
        module_name = _module_name_from_requirement(requirement)
        if importlib.util.find_spec(module_name) is None:
            missing.append(requirement)
    return missing


def install_requirements(requirements: list[str]) -> None:
    """Install the provided requirements with ``pip``."""

    if not requirements:
        print("All requirements are already satisfied.")
        return

    print("Installing missing requirements with pip:")
    print("  " + "\n  ".join(requirements))
    subprocess.check_call([sys.executable, "-m", "pip", "install", *requirements])


def main() -> int:
    parser = argparse.ArgumentParser(description="Ensure project dependencies are installed.")
    parser.add_argument(
        "--requirements",
        type=Path,
        default=Path("requirements.txt"),
        help="Path to the requirements file (default: requirements.txt).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List missing requirements without installing them.",
    )
    args = parser.parse_args()

    if not args.requirements.exists():
        print(f"Requirements file not found at {args.requirements.resolve()}", file=sys.stderr)
        return 1

    requirements = load_requirements(args.requirements)
    if not requirements:
        print("Requirements file is empty; nothing to install.")
        return 0

    missing = find_missing_requirements(requirements)
    if not missing:
        print("All requirements are already satisfied.")
        return 0

    if args.dry_run:
        print("Missing or incompatible requirements detected:")
        for requirement in missing:
            print(f"- {requirement}")
        return 0

    install_requirements(missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
