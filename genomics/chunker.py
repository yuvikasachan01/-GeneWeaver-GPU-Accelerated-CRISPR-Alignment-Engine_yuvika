"""Overlapping sequence chunk generator for downstream CRISPR alignment modules."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from genomics.models import ChunkConfigError, FastaRecord, SequenceChunk
from genomics.validator import count_ambiguous_bases


def validate_chunk_params(chunk_size: int, overlap: int) -> int:
    """Validate ``chunk_size`` and ``overlap`` and return the step stride."""
    if chunk_size < 1:
        raise ChunkConfigError(f"chunk_size must be >= 1, got {chunk_size}.")
    if overlap < 0:
        raise ChunkConfigError(f"overlap must be >= 0, got {overlap}.")
    if overlap >= chunk_size:
        raise ChunkConfigError(
            f"overlap ({overlap}) must be strictly less than chunk_size ({chunk_size})."
        )
    return chunk_size - overlap


def chunk_sequence(
    record: FastaRecord,
    chunk_size: int = 10_000,
    overlap: int = 64,
) -> Iterator[SequenceChunk]:
    """Split a single ``FastaRecord`` into overlapping ``SequenceChunk`` windows."""
    stride = validate_chunk_params(chunk_size, overlap)
    seq = record.sequence
    seq_len = record.length

    if seq_len <= chunk_size:
        yield SequenceChunk(
            record_id=record.record_id,
            chunk_index=0,
            start=0,
            end=seq_len,
            length=seq_len,
            sequence=seq,
            ambiguous_count=record.ambiguous_count,
        )
        return

    chunk_index = 0
    start = 0
    while start < seq_len:
        end = min(start + chunk_size, seq_len)
        subseq = seq[start:end]
        yield SequenceChunk(
            record_id=record.record_id,
            chunk_index=chunk_index,
            start=start,
            end=end,
            length=end - start,
            sequence=subseq,
            ambiguous_count=count_ambiguous_bases(subseq),
        )
        if end == seq_len:
            break
        start += stride
        chunk_index += 1


def chunk_records(
    records: Iterable[FastaRecord],
    chunk_size: int = 10_000,
    overlap: int = 64,
) -> Iterator[SequenceChunk]:
    """Generate overlapping ``SequenceChunk`` windows across multiple ``FastaRecord`` items."""
    validate_chunk_params(chunk_size, overlap)
    for record in records:
        yield from chunk_sequence(record, chunk_size=chunk_size, overlap=overlap)
