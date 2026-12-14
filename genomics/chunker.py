"""Overlapping sequence chunk generator for downstream CRISPR alignment modules."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from genomics.models import ChunkConfigError, ChunkSummary, FastaRecord, SequenceChunk
from genomics.validator import count_ambiguous_bases


def recommended_overlap(guide_length: int = 20, pam_length: int = 3) -> int:
    """Return the minimum overlap needed so a guide + PAM site is never split.

    A window of length ``guide_length + pam_length`` crossing a chunk boundary
    appears intact in the next chunk whenever ``overlap >= guide_length + pam_length - 1``.
    """
    if guide_length < 1:
        raise ChunkConfigError(f"guide_length must be >= 1, got {guide_length}.")
    if pam_length < 0:
        raise ChunkConfigError(f"pam_length must be >= 0, got {pam_length}.")
    return guide_length + pam_length - 1


def estimate_chunk_count(
    sequence_length: int,
    chunk_size: int = 10_000,
    overlap: int = 64,
) -> int:
    """Return the exact number of overlapping chunks produced for ``sequence_length``."""
    stride = validate_chunk_params(chunk_size, overlap)
    if sequence_length < 0:
        raise ChunkConfigError(f"sequence_length must be >= 0, got {sequence_length}.")
    if sequence_length == 0:
        return 0
    if sequence_length <= chunk_size:
        return 1
    return 1 + (sequence_length - chunk_size + stride - 1) // stride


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


def summarize_chunks(chunks: Iterable[SequenceChunk]) -> ChunkSummary:
    """Compute aggregate statistics over a stream or list of ``SequenceChunk`` objects."""
    total_chunks = 0
    total_bases = 0
    total_ambiguous = 0
    record_ids: set[str] = set()
    min_len = 0
    max_len = 0

    for chunk in chunks:
        total_chunks += 1
        total_bases += chunk.length
        total_ambiguous += chunk.ambiguous_count
        record_ids.add(chunk.record_id)
        if total_chunks == 1:
            min_len = chunk.length
            max_len = chunk.length
        else:
            min_len = min(min_len, chunk.length)
            max_len = max(max_len, chunk.length)

    return ChunkSummary(
        total_chunks=total_chunks,
        total_bases=total_bases,
        unique_records=len(record_ids),
        total_ambiguous_bases=total_ambiguous,
        min_chunk_length=min_len,
        max_chunk_length=max_len,
    )


def is_primary_hit_owner(
    chunk: SequenceChunk,
    local_offset: int,
    chunk_size: int,
    overlap: int,
    is_last_chunk: bool = False,
) -> bool:
    """Return True when ``chunk`` is the canonical owner of a hit at ``local_offset``.

    When adjacent chunks overlap, assigning ownership of offsets ``[0, stride)`` to
    each non-final chunk (and all offsets to the final chunk of a record) guarantees
    every intact candidate window is counted exactly once without duplicates.
    """
    stride = validate_chunk_params(chunk_size, overlap)
    if local_offset < 0 or local_offset >= chunk.length:
        raise IndexError(
            f"local_offset {local_offset} out of bounds for chunk length {chunk.length}."
        )
    if is_last_chunk:
        return True
    return local_offset < stride
