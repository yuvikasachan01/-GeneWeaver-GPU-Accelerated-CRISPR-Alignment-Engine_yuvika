"""FASTA file ingestion using Biopython with structural and DNA validation."""

from __future__ import annotations

from collections.abc import Iterator
import gzip
from pathlib import Path
from typing import IO, Any

from Bio import SeqIO

from genomics.models import (
    FastaFormatError,
    FastaRecord,
    ValidationConfig,
)
from genomics.validator import validate_and_normalize_sequence

_GZIP_MAGIC = b"\x1f\x8b"


def is_gzip_fasta(path: Path) -> bool:
    """Return True when ``path`` begins with the standard two-byte gzip magic header."""
    with path.open("rb") as handle:
        return handle.read(2) == _GZIP_MAGIC


def open_fasta_stream(path: Path, mode: str = "rt") -> IO[Any]:
    """Open a plain-text or gzip-compressed FASTA file transparently."""
    if is_gzip_fasta(path):
        if "b" in mode:
            return gzip.open(path, mode)
        return gzip.open(path, mode, encoding="utf-8", errors="strict")
    if "b" in mode:
        return path.open(mode)
    return path.open(mode, encoding="utf-8", errors="strict")


def _validate_fasta_path(path: Path) -> None:
    """Ensure the FASTA file exists, is a regular file, and begins like FASTA."""
    if not path.exists():
        raise FastaFormatError(f"FASTA file not found: '{path}'.")
    if not path.is_file():
        raise FastaFormatError(f"FASTA path is not a regular file: '{path}'.")
    if path.stat().st_size == 0:
        raise FastaFormatError(f"FASTA file is empty: '{path}'.")

    try:
        with open_fasta_stream(path, "rt") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                if not stripped.startswith(">"):
                    raise FastaFormatError(
                        f"Malformed FASTA file '{path}': first non-empty line must start with '>'."
                    )
                return
    except (gzip.BadGzipFile, EOFError, UnicodeDecodeError) as exc:
        raise FastaFormatError(f"Malformed or corrupt FASTA file '{path}': {exc}") from exc

    raise FastaFormatError(f"FASTA file contains only whitespace: '{path}'.")


def iter_fasta_records(
    fasta_path: str | Path,
    validation_config: ValidationConfig | None = None,
) -> Iterator[FastaRecord]:
    """Lazily parse and validate FASTA records from ``fasta_path`` using Biopython.

    Yields:
        Validated ``FastaRecord`` instances one record at a time.

    Raises:
        FastaFormatError: If the file is missing, malformed, or yields zero records.
        SequenceValidationError: If any record violates ``validation_config``.
    """
    path = Path(fasta_path)
    _validate_fasta_path(path)
    cfg = validation_config or ValidationConfig()

    seen_ids: set[str] = set()
    record_count = 0

    try:
        with open_fasta_stream(path, "rt") as handle:
            for seq_record in SeqIO.parse(handle, "fasta"):
                record_id = seq_record.id.strip()
                if not record_id:
                    raise FastaFormatError(
                        f"Malformed FASTA header in '{path}': record #{record_count + 1} has empty ID."
                    )
                if record_id in seen_ids:
                    raise FastaFormatError(
                        f"Duplicate FASTA record ID '{record_id}' in '{path}'."
                    )
                seen_ids.add(record_id)

                normalized_seq, ambig_count, ambig_ratio = validate_and_normalize_sequence(
                    str(seq_record.seq),
                    config=cfg,
                    record_id=record_id,
                )
                record_count += 1
                yield FastaRecord(
                    record_id=record_id,
                    description=seq_record.description.strip(),
                    sequence=normalized_seq,
                    length=len(normalized_seq),
                    ambiguous_count=ambig_count,
                    ambiguous_ratio=ambig_ratio,
                )
    except (gzip.BadGzipFile, EOFError, UnicodeDecodeError) as exc:
        raise FastaFormatError(f"Malformed or corrupt FASTA file '{path}': {exc}") from exc

    if record_count == 0:
        raise FastaFormatError(f"No valid FASTA records found in '{path}'.")


def parse_fasta_file(
    fasta_path: str | Path,
    validation_config: ValidationConfig | None = None,
) -> list[FastaRecord]:
    """Parse and validate all records from a FASTA file into memory.

    Use ``iter_fasta_records`` for large files where loading all sequences at once
    is undesirable.
    """
    return list(iter_fasta_records(fasta_path, validation_config=validation_config))
