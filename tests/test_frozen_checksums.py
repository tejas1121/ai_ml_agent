from __future__ import annotations

from scripts.check_frozen_checksums import (
    match_checksum,
    normalize_to_crlf,
    sha256_bytes,
)


def test_lf_and_crlf_forms_match_the_windows_recorded_hash():
    lf = b"alpha\nbeta\n"
    crlf = b"alpha\r\nbeta\r\n"

    lf_hash = sha256_bytes(normalize_to_crlf(lf))
    crlf_hash = sha256_bytes(crlf)

    assert lf_hash == crlf_hash
    assert lf_hash == sha256_bytes(normalize_to_crlf(crlf))


def test_real_checksum_mismatch_is_distinct():
    content = b"changed\n"
    wrong = "0" * 64

    assert sha256_bytes(content) != wrong
    assert match_checksum(content, wrong) is None
