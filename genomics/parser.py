"""FASTA file ingestion using Biopython with structural and DNA validation."""

from __future__ import annotations

from collections.abc import Iterator
import gzip
from pathlib import Path
from typing import IO, Any

from Bio import SeqIO

from genomics.chunker import estimate_chunk_count, validate_chunk_params
from genomics.models import (
    FastaFormatError,
    FastaManifest,
    FastaRecord,
    SequenceValidationError,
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


def iter_record_stats(
    fasta_path: str | Path,
    validation_config: ValidationConfig | None = None,
) -> Iterator[tuple[str, int, int]]:
    """Yield ``(record_id, length, ambiguous_count)`` per record in O(1) sequence memory."""
    path = Path(fasta_path)
    _validate_fasta_path(path)
    cfg = validation_config or ValidationConfig()
    line_cfg = ValidationConfig(
        ambiguous_policy=cfg.ambiguous_policy,
        convert_u_to_t=cfg.convert_u_to_t,
        min_length=1,
        max_ambiguous_ratio=None,
    )

    seen_ids: set[str] = set()
    record_count = 0
    current_id: str | None = None
    current_len = 0
    current_ambig = 0

    def _validated_summary() -> tuple[str, int, int] | None:
        nonlocal record_count
        if current_id is None:
            return None
        if current_len < cfg.min_length:
            raise SequenceValidationError(
                f"Record '{current_id}' has length {current_len}, "
                f"below minimum required length {cfg.min_length}."
            )
        if cfg.max_ambiguous_ratio is not None:
            ratio = current_ambig / current_len
            if ratio > cfg.max_ambiguous_ratio:
                raise SequenceValidationError(
                    f"Record '{current_id}' ambiguous base ratio {ratio:.4f} exceeds "
                    f"max_ambiguous_ratio {cfg.max_ambiguous_ratio:.4f}."
                )
        record_count += 1
        return current_id, current_len, current_ambig

    try:
        with open_fasta_stream(path, "rt") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if stripped.startswith(">"):
                    summary = _validated_summary()
                    if summary is not None:
                        yield summary
                    header_body = stripped[1:].strip()
                    next_id = header_body.split(None, 1)[0] if header_body else ""
                    if not next_id:
                        raise FastaFormatError(
                            f"Malformed FASTA header in '{path}': record #{record_count + 1} has empty ID."
                        )
                    if next_id in seen_ids:
                        raise FastaFormatError(
                            f"Duplicate FASTA record ID '{next_id}' in '{path}'."
                        )
                    seen_ids.add(next_id)
                    current_id = next_id
                    current_len = 0
                    current_ambig = 0
                    continue

                if current_id is None:
                    raise FastaFormatError(
                        f"Malformed FASTA file '{path}': sequence data found before header."
                    )
                norm, ambig, _ = validate_and_normalize_sequence(
                    stripped,
                    config=line_cfg,
                    record_id=current_id,
                )
                current_len += len(norm)
                current_ambig += ambig

        summary = _validated_summary()
        if summary is not None:
            yield summary
    except (gzip.BadGzipFile, EOFError, UnicodeDecodeError) as exc:
        raise FastaFormatError(f"Malformed or corrupt FASTA file '{path}': {exc}") from exc

    if record_count == 0:
        raise FastaFormatError(f"No valid FASTA records found in '{path}'.")


def inspect_fasta_file(
    fasta_path: str | Path,
    chunk_size: int = 10_000,
    overlap: int = 64,
    validation_config: ValidationConfig | None = None,
) -> FastaManifest:
    """Inspect and validate a FASTA file in O(1) sequence memory to produce a ``FastaManifest``."""
    path = Path(fasta_path)
    validate_chunk_params(chunk_size, overlap)
    is_gz = is_gzip_fasta(path) if path.exists() and path.is_file() else False

    record_count = 0
    total_bases = 0
    total_ambiguous = 0
    min_len = 0
    max_len = 0
    estimated_chunks = 0

    for _, length, ambig in iter_record_stats(path, validation_config=validation_config):
        record_count += 1
        total_bases += length
        total_ambiguous += ambig
        estimated_chunks += estimate_chunk_count(length, chunk_size=chunk_size, overlap=overlap)
        if record_count == 1:
            min_len = length
            max_len = length
        else:
            min_len = min(min_len, length)
            max_len = max(max_len, length)

    return FastaManifest(
        path=str(path),
        file_size_bytes=path.stat().st_size,
        is_gzipped=is_gz,
        record_count=record_count,
        total_bases=total_bases,
        total_ambiguous_bases=total_ambiguous,
        min_record_length=min_len,
        max_record_length=max_len,
        estimated_chunks=estimated_chunks,
    )
