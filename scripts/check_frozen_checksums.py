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


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest().upper()


def normalize_to_crlf(content: bytes) -> bytes:
    normalized = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return normalized.replace(b"\n", b"\r\n")


def match_checksum(content: bytes, expected: str) -> str | None:
    expected = expected.upper()
    if sha256_bytes(content) == expected:
        return "raw"
    if sha256_bytes(normalize_to_crlf(content)) == expected:
        return "CRLF-normalized"
    return None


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

        content = path.read_bytes()
        raw_actual = sha256_bytes(content)
        crlf_actual = sha256_bytes(normalize_to_crlf(content))
        expected = expected.upper()
        match_type = match_checksum(content, expected)

        if match_type is not None:
            print(f"OK: {relative_path} ({match_type})")
            checked += 1
        else:
            print(
                f"MISMATCH: {relative_path}\n"
                f"  expected {expected}\n"
                f"  raw      {raw_actual}\n"
                f"  CRLF     {crlf_actual}"
            )
            mismatches.append(relative_path)

    print(
        f"\nFrozen checksum check: {checked} checked, "
        f"{skipped} skipped, {len(mismatches)} mismatched."
    )
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
