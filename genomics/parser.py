"""FASTA file ingestion using Biopython with structural and DNA validation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from Bio import SeqIO

from genomics.models import (
    FastaFormatError,
    FastaRecord,
    ValidationConfig,
)
from genomics.validator import validate_and_normalize_sequence


def _validate_fasta_path(path: Path) -> None:
    """Ensure the FASTA file exists, is a regular file, and begins like FASTA."""
    if not path.exists():
        raise FastaFormatError(f"FASTA file not found: '{path}'.")
    if not path.is_file():
        raise FastaFormatError(f"FASTA path is not a regular file: '{path}'.")
    if path.stat().st_size == 0:
        raise FastaFormatError(f"FASTA file is empty: '{path}'.")

    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith(">"):
                raise FastaFormatError(
                    f"Malformed FASTA file '{path}': first non-empty line must start with '>'."
                )
            return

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

    with path.open("r", encoding="utf-8") as handle:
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
