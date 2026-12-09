"""Memory-aware streaming FASTA ingestion and chunk batching pipeline (Week 2)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import gzip
from pathlib import Path

import numpy as np

from genomics.chunker import estimate_chunk_count, validate_chunk_params
from genomics.models import (
    ChunkConfigError,
    ChunkPartition,
    FastaFormatError,
    SequenceChunk,
    SequenceValidationError,
    ValidationConfig,
)
from genomics.parser import (
    _validate_fasta_path,
    is_gzip_fasta,
    iter_record_stats,
    open_fasta_stream,
)
from genomics.validator import (
    count_ambiguous_bases,
    decode_numpy_to_sequence,
    encode_sequence_to_numpy,
    validate_and_normalize_sequence,
)

DEFAULT_PAD_VALUE = 4  # Encodes N / padding in uint8 alignment arrays


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Configuration for the memory-aware streaming FASTA chunking pipeline."""

    chunk_size: int = 10_000
    overlap: int = 64
    validation: ValidationConfig = ValidationConfig()
    max_batch_chunks: int = 64
    max_batch_bytes: int = 4 * 1024 * 1024
    pad_value: int = DEFAULT_PAD_VALUE

    def __post_init__(self) -> None:
        validate_chunk_params(self.chunk_size, self.overlap)
        if self.max_batch_chunks < 1:
            raise ChunkConfigError(f"max_batch_chunks must be >= 1, got {self.max_batch_chunks}.")
        if self.max_batch_bytes < 1:
            raise ChunkConfigError(f"max_batch_bytes must be >= 1, got {self.max_batch_bytes}.")
        if not (0 <= self.pad_value <= 255):
            raise ChunkConfigError(f"pad_value must fit in uint8 (0..255), got {self.pad_value}.")


@dataclass(frozen=True, slots=True)
class PipelineStats:
    """Progress and resource accounting snapshot emitted by the streaming pipeline."""

    bytes_read: int
    total_bytes: int
    records_completed: int
    chunks_emitted: int
    bases_processed: int

    @property
    def progress_fraction(self) -> float:
        """Fraction of file bytes processed (0.0 to 1.0)."""
        if self.total_bytes <= 0:
            return 1.0
        return min(1.0, self.bytes_read / self.total_bytes)


@dataclass(frozen=True, slots=True)
class ChunkBatch:
    """Packed NumPy representation of a bounded-memory batch of ``SequenceChunk``s."""

    record_ids: tuple[str, ...]
    chunk_indices: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    lengths: np.ndarray
    ambiguous_counts: np.ndarray
    encoded_sequences: np.ndarray

    @property
    def size(self) -> int:
        """Number of chunks contained in this batch."""
        return len(self.record_ids)

    @property
    def nbytes(self) -> int:
        """Total array payload size in bytes."""
        return (
            self.chunk_indices.nbytes
            + self.starts.nbytes
            + self.ends.nbytes
            + self.lengths.nbytes
            + self.ambiguous_counts.nbytes
            + self.encoded_sequences.nbytes
        )

    def decode_row(self, row_index: int) -> str:
        """Decode unpadded DNA bases for ``row_index`` from ``encoded_sequences``."""
        if row_index < 0 or row_index >= self.size:
            raise IndexError(
                f"row_index {row_index} out of bounds for batch size {self.size}."
            )
        seq_len = int(self.lengths[row_index])
        return decode_numpy_to_sequence(self.encoded_sequences[row_index, :seq_len])


def estimate_chunk_encoded_bytes(chunk: SequenceChunk, padded_width: int | None = None) -> int:
    """Estimate memory footprint in bytes when packing ``chunk`` into a batch matrix."""
    seq_width = padded_width if padded_width is not None else chunk.length
    metadata_bytes = 36  # chunk_index(8) + start(8) + end(8) + length(8) + ambig(4)
    return seq_width + metadata_bytes


def pack_chunk_batch(
    chunks: list[SequenceChunk],
    pad_value: int = DEFAULT_PAD_VALUE,
) -> ChunkBatch:
    """Pack a non-empty list of ``SequenceChunk``s into contiguous NumPy arrays."""
    if not chunks:
        raise ChunkConfigError("Cannot pack an empty chunk list into a ChunkBatch.")

    n_chunks = len(chunks)
    max_len = max(c.length for c in chunks)
    matrix = np.full((n_chunks, max_len), pad_value, dtype=np.uint8)

    chunk_indices = np.empty(n_chunks, dtype=np.int64)
    starts = np.empty(n_chunks, dtype=np.int64)
    ends = np.empty(n_chunks, dtype=np.int64)
    lengths = np.empty(n_chunks, dtype=np.int64)
    ambiguous_counts = np.empty(n_chunks, dtype=np.int32)
    record_ids: list[str] = []

    for row, chunk in enumerate(chunks):
        encoded = encode_sequence_to_numpy(chunk.sequence)
        matrix[row, : chunk.length] = encoded
        chunk_indices[row] = chunk.chunk_index
        starts[row] = chunk.start
        ends[row] = chunk.end
        lengths[row] = chunk.length
        ambiguous_counts[row] = chunk.ambiguous_count
        record_ids.append(chunk.record_id)

    return ChunkBatch(
        record_ids=tuple(record_ids),
        chunk_indices=chunk_indices,
        starts=starts,
        ends=ends,
        lengths=lengths,
        ambiguous_counts=ambiguous_counts,
        encoded_sequences=np.ascontiguousarray(matrix),
    )


class _StreamingRecordChunker:
    """Bounded-memory sliding window buffer for a single FASTA record."""

    def __init__(
        self,
        record_id: str,
        chunk_size: int,
        overlap: int,
        validation_config: ValidationConfig,
    ) -> None:
        self.record_id = record_id
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.stride = validate_chunk_params(chunk_size, overlap)
        self.validation_config = validation_config

        self._parts: list[str] = []
        self._buf_len = 0
        self._window_start = 0
        self._chunk_index = 0
        self.total_length = 0
        self.total_ambiguous = 0

    def _drain_buffer(self) -> str:
        """Consolidate buffered fragments into a single contiguous string."""
        if not self._parts:
            return ""
        if len(self._parts) == 1:
            return self._parts[0]
        joined = "".join(self._parts)
        self._parts = [joined]
        return joined

    def feed_line(self, raw_line: str) -> Iterator[SequenceChunk]:
        """Validate a sequence line and emit any completed overlapping chunks."""
        line_cfg = ValidationConfig(
            ambiguous_policy=self.validation_config.ambiguous_policy,
            convert_u_to_t=self.validation_config.convert_u_to_t,
            min_length=1,
            max_ambiguous_ratio=None,
        )
        # Skip blank lines within a record without failing min_length=1
        if not raw_line.strip():
            return

        normalized, ambig_count, _ = validate_and_normalize_sequence(
            raw_line,
            config=line_cfg,
            record_id=self.record_id,
        )
        self._parts.append(normalized)
        self._buf_len += len(normalized)
        self.total_length += len(normalized)
        self.total_ambiguous += ambig_count

        if self._buf_len < self.chunk_size:
            return

        buf = self._drain_buffer()
        offset = 0
        while len(buf) - offset >= self.chunk_size:
            subseq = buf[offset : offset + self.chunk_size]
            yield SequenceChunk(
                record_id=self.record_id,
                chunk_index=self._chunk_index,
                start=self._window_start,
                end=self._window_start + self.chunk_size,
                length=self.chunk_size,
                sequence=subseq,
                ambiguous_count=count_ambiguous_bases(subseq),
            )
            offset += self.stride
            self._window_start += self.stride
            self._chunk_index += 1

        tail = buf[offset:]
        self._parts = [tail] if tail else []
        self._buf_len = len(tail)

    def finish(self) -> Iterator[SequenceChunk]:
        """Validate record-level constraints and emit any trailing final chunk."""
        if self.total_length < self.validation_config.min_length:
            raise SequenceValidationError(
                f"Record '{self.record_id}' has length {self.total_length}, "
                f"below minimum required length {self.validation_config.min_length}."
            )

        if self.validation_config.max_ambiguous_ratio is not None:
            ratio = self.total_ambiguous / self.total_length
            if ratio > self.validation_config.max_ambiguous_ratio:
                raise SequenceValidationError(
                    f"Record '{self.record_id}' ambiguous base ratio {ratio:.4f} exceeds "
                    f"max_ambiguous_ratio {self.validation_config.max_ambiguous_ratio:.4f}."
                )

        tail = self._drain_buffer()
        if tail and (self._chunk_index == 0 or len(tail) > self.overlap):
            yield SequenceChunk(
                record_id=self.record_id,
                chunk_index=self._chunk_index,
                start=self._window_start,
                end=self._window_start + len(tail),
                length=len(tail),
                sequence=tail,
                ambiguous_count=count_ambiguous_bases(tail),
            )


def _extract_record_id(header_line: str, path: Path, record_number: int) -> str:
    """Extract and validate the sequence identifier from a FASTA '>' header line."""
    header_body = header_line[1:].strip()
    record_id = header_body.split(None, 1)[0] if header_body else ""
    if not record_id:
        raise FastaFormatError(
            f"Malformed FASTA header in '{path}': record #{record_number} has empty ID."
        )
    return record_id


def stream_fasta_chunks(
    fasta_path: str | Path,
    config: PipelineConfig | None = None,
    on_progress: Callable[[PipelineStats], None] | None = None,
) -> Iterator[SequenceChunk]:
    """Stream overlapping ``SequenceChunk``s directly from disk using O(chunk_size) memory.

    Unlike parsing whole chromosome records into memory first, this generator reads
    one line at a time and keeps only a sliding ``chunk_size`` window per active record.
    """
    path = Path(fasta_path)
    _validate_fasta_path(path)
    cfg = config or PipelineConfig()

    total_bytes = path.stat().st_size
    bytes_read = 0
    records_completed = 0
    chunks_emitted = 0
    bases_processed = 0
    seen_ids: set[str] = set()
    active_chunker: _StreamingRecordChunker | None = None

    def _emit_progress() -> None:
        if on_progress is not None:
            on_progress(
                PipelineStats(
                    bytes_read=bytes_read,
                    total_bytes=total_bytes,
                    records_completed=records_completed,
                    chunks_emitted=chunks_emitted,
                    bases_processed=bases_processed,
                )
            )

    is_gzip = is_gzip_fasta(path)

    try:
        with open_fasta_stream(path, "rb") as handle:
            for raw_bytes in handle:
                if is_gzip and getattr(handle, "fileobj", None) is not None:
                    bytes_read = handle.fileobj.tell()
                else:
                    bytes_read += len(raw_bytes)
                try:
                    stripped = raw_bytes.decode("utf-8").strip()
                except UnicodeDecodeError as exc:
                    raise FastaFormatError(
                        f"Malformed FASTA file '{path}': invalid UTF-8 sequence data."
                    ) from exc
                if not stripped:
                    continue

                if stripped.startswith(">"):
                    if active_chunker is not None:
                        for chunk in active_chunker.finish():
                            chunks_emitted += 1
                            yield chunk
                        records_completed += 1
                        bases_processed += active_chunker.total_length
                        _emit_progress()

                    record_id = _extract_record_id(stripped, path, records_completed + 1)
                    if record_id in seen_ids:
                        raise FastaFormatError(
                            f"Duplicate FASTA record ID '{record_id}' in '{path}'."
                        )
                    seen_ids.add(record_id)
                    active_chunker = _StreamingRecordChunker(
                        record_id=record_id,
                        chunk_size=cfg.chunk_size,
                        overlap=cfg.overlap,
                        validation_config=cfg.validation,
                    )
                    continue

                if active_chunker is None:
                    raise FastaFormatError(
                        f"Malformed FASTA file '{path}': sequence data found before header."
                    )

                for chunk in active_chunker.feed_line(stripped):
                    chunks_emitted += 1
                    yield chunk

            if active_chunker is not None:
                for chunk in active_chunker.finish():
                    chunks_emitted += 1
                    yield chunk
                records_completed += 1
                bases_processed += active_chunker.total_length
                if is_gzip:
                    bytes_read = total_bytes
                _emit_progress()
    except (gzip.BadGzipFile, EOFError) as exc:
        raise FastaFormatError(f"Malformed or corrupt gzip FASTA file '{path}': {exc}") from exc

    if records_completed == 0:
        raise FastaFormatError(f"No valid FASTA records found in '{path}'.")


def iter_chunk_batches(
    fasta_path: str | Path,
    config: PipelineConfig | None = None,
    on_progress: Callable[[PipelineStats], None] | None = None,
) -> Iterator[ChunkBatch]:
    """Stream FASTA chunks packed into memory-bounded ``ChunkBatch`` NumPy containers.

    Each yielded batch respects both ``config.max_batch_chunks`` and
    ``config.max_batch_bytes`` so downstream CPU, CUDA, and Dask stages never exceed
    the configured host/transfer memory budget.
    """
    cfg = config or PipelineConfig()
    pending: list[SequenceChunk] = []
    pending_max_len = 0

    for chunk in stream_fasta_chunks(fasta_path, config=cfg, on_progress=on_progress):
        candidate_count = len(pending) + 1
        candidate_max_len = max(pending_max_len, chunk.length)
        projected_bytes = candidate_count * estimate_chunk_encoded_bytes(
            chunk, padded_width=candidate_max_len
        )

        if pending and (
            candidate_count > cfg.max_batch_chunks or projected_bytes > cfg.max_batch_bytes
        ):
            yield pack_chunk_batch(pending, pad_value=cfg.pad_value)
            pending = [chunk]
            pending_max_len = chunk.length
        else:
            pending.append(chunk)
            pending_max_len = candidate_max_len

    if pending:
        yield pack_chunk_batch(pending, pad_value=cfg.pad_value)


def plan_chunk_partitions(
    fasta_path: str | Path,
    config: PipelineConfig | None = None,
    chunks_per_partition: int = 32,
) -> list[ChunkPartition]:
    """Plan deterministic Dask-ready ``ChunkPartition`` slices without loading sequences."""
    if chunks_per_partition < 1:
        raise ChunkConfigError(
            f"chunks_per_partition must be >= 1, got {chunks_per_partition}."
        )

    cfg = config or PipelineConfig()
    stride = validate_chunk_params(cfg.chunk_size, cfg.overlap)
    partitions: list[ChunkPartition] = []
    partition_index = 0

    for record_id, seq_len, _ in iter_record_stats(fasta_path, validation_config=cfg.validation):
        n_chunks = estimate_chunk_count(seq_len, chunk_size=cfg.chunk_size, overlap=cfg.overlap)
        for c_start in range(0, n_chunks, chunks_per_partition):
            c_end = min(c_start + chunks_per_partition, n_chunks)
            seq_start = c_start * stride
            seq_end = min((c_end - 1) * stride + cfg.chunk_size, seq_len)
            partitions.append(
                ChunkPartition(
                    partition_index=partition_index,
                    record_id=record_id,
                    chunk_start_index=c_start,
                    chunk_end_index=c_end,
                    seq_start=seq_start,
                    seq_end=seq_end,
                )
            )
            partition_index += 1

    return partitions


def stream_record_chunks(
    fasta_path: str | Path,
    record_ids: Iterable[str],
    config: PipelineConfig | None = None,
) -> Iterator[SequenceChunk]:
    """Stream overlapping chunks only for the requested ``record_ids``."""
    target_ids = frozenset(record_ids)
    path = Path(fasta_path)
    _validate_fasta_path(path)
    if not target_ids:
        return

    seen_targets: set[str] = set()
    active_target: str | None = None
    for chunk in stream_fasta_chunks(path, config=config):
        if chunk.record_id != active_target:
            if active_target is not None:
                seen_targets.add(active_target)
                if seen_targets == target_ids:
                    break
            active_target = chunk.record_id if chunk.record_id in target_ids else None
        if chunk.record_id in target_ids:
            yield chunk
