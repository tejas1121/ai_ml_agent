"""Verify frozen SHA-256 checksums recorded in README.md."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
README_PATH = PROJECT_ROOT / "README.md"
TABLE_ROW = re.compile(
    r"^\|\s*`([^`]+)`\s*\|\s*`([0-9A-Fa-f]{64})`\s*\|"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    mismatches: list[str] = []
    checked = 0
    skipped = 0

    for line in README_PATH.read_text(encoding="utf-8").splitlines():
        match = TABLE_ROW.match(line)
        if not match:
            continue

        relative_path, expected = match.groups()
        path = PROJECT_ROOT / relative_path
        if not path.is_file():
            print(f"SKIP: {relative_path} (file is not present in this checkout)")
            skipped += 1
            continue

        actual = sha256(path)
        if actual == expected.upper():
            print(f"OK: {relative_path}")
            checked += 1
        else:
            print(
                f"MISMATCH: {relative_path}\n"
                f"  expected {expected.upper()}\n"
                f"  actual   {actual}"
            )
            mismatches.append(relative_path)

    print(
        f"\nFrozen checksum check: {checked} checked, "
        f"{skipped} skipped, {len(mismatches)} mismatched."
    )
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
