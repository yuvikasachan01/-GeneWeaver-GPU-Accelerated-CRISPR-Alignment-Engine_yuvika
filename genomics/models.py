"""Data models, configuration types, and exceptions for the genomics pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GenomicsError(Exception):
    """Base exception for all genomics ingestion, validation, and chunking errors."""


class FastaFormatError(GenomicsError):
    """Raised when an input FASTA file is missing, empty, or structurally invalid."""


class SequenceValidationError(GenomicsError):
    """Raised when a DNA sequence violates the configured alphabet or length rules."""


class ChunkConfigError(GenomicsError):
    """Raised when chunking parameters (size, overlap, or batching) are invalid."""


class AmbiguousBasePolicy(str, Enum):
    """Policy controlling how non-ACGT IUPAC DNA bases are handled during validation."""

    STRICT = "strict"
    ALLOW_N = "allow_n"
    REPLACE_AMBIGUOUS_WITH_N = "replace_ambiguous_with_n"
    ALLOW_IUPAC = "allow_iupac"


@dataclass(frozen=True, slots=True)
class ValidationConfig:
    """Configuration for DNA sequence normalization and alphabet validation."""

    ambiguous_policy: AmbiguousBasePolicy = AmbiguousBasePolicy.ALLOW_N
    convert_u_to_t: bool = False
    min_length: int = 1
    max_ambiguous_ratio: float | None = None

    def __post_init__(self) -> None:
        if self.min_length < 1:
            raise SequenceValidationError("min_length must be at least 1.")
        if self.max_ambiguous_ratio is not None and not (0.0 <= self.max_ambiguous_ratio <= 1.0):
            raise SequenceValidationError("max_ambiguous_ratio must be between 0.0 and 1.0.")


@dataclass(frozen=True, slots=True)
class FastaRecord:
    """Validated and normalized DNA sequence record parsed from a FASTA source."""

    record_id: str
    description: str
    sequence: str
    length: int
    ambiguous_count: int
    ambiguous_ratio: float


@dataclass(frozen=True, slots=True)
class SequenceChunk:
    """Overlapping slice of a normalized FastaRecord ready for alignment hand-off."""

    record_id: str
    chunk_index: int
    start: int
    end: int
    length: int
    sequence: str
    ambiguous_count: int

    def to_global_position(self, local_offset: int) -> int:
        """Convert a zero-based offset within this chunk to a record-global coordinate."""
        if local_offset < 0 or local_offset >= self.length:
            raise IndexError(
                f"local_offset {local_offset} out of bounds for chunk length {self.length}."
            )
        return self.start + local_offset


@dataclass(frozen=True, slots=True)
class ChunkSummary:
    """Aggregate summary metrics across a sequence of generated ``SequenceChunk``s."""

    total_chunks: int
    total_bases: int
    unique_records: int
    total_ambiguous_bases: int
    min_chunk_length: int
    max_chunk_length: int


@dataclass(frozen=True, slots=True)
class FastaManifest:
    """Preflight metadata summary produced without holding sequences in memory."""

    path: str
    file_size_bytes: int
    is_gzipped: bool
    record_count: int
    total_bases: int
    total_ambiguous_bases: int
    min_record_length: int
    max_record_length: int
    estimated_chunks: int

    def to_dict(self) -> dict[str, object]:
        """Serialize manifest metrics to a JSON-compatible dictionary."""
        return {
            "path": self.path,
            "file_size_bytes": self.file_size_bytes,
            "is_gzipped": self.is_gzipped,
            "record_count": self.record_count,
            "total_bases": self.total_bases,
            "total_ambiguous_bases": self.total_ambiguous_bases,
            "min_record_length": self.min_record_length,
            "max_record_length": self.max_record_length,
            "estimated_chunks": self.estimated_chunks,
        }


@dataclass(frozen=True, slots=True)
class ChunkPartition:
    """Descriptor for a Dask-distributable slice of chunks within a FASTA record."""

    partition_index: int
    record_id: str
    chunk_start_index: int
    chunk_end_index: int
    seq_start: int
    seq_end: int

    @property
    def chunk_count(self) -> int:
        """Number of overlapping chunks assigned to this partition."""
        return self.chunk_end_index - self.chunk_start_index

    def to_dict(self) -> dict[str, object]:
        """Serialize partition metadata to a JSON-compatible dictionary."""
        return {
            "partition_index": self.partition_index,
            "record_id": self.record_id,
            "chunk_start_index": self.chunk_start_index,
            "chunk_end_index": self.chunk_end_index,
            "chunk_count": self.chunk_count,
            "seq_start": self.seq_start,
            "seq_end": self.seq_end,
        }


@dataclass(frozen=True, slots=True)
class BaseComposition:
    """Nucleotide composition and GC-content summary for a sequence or chunk."""

    length: int
    count_a: int
    count_c: int
    count_g: int
    count_t: int
    count_ambiguous: int

    @property
    def gc_fraction(self) -> float:
        """Fraction of G+C bases across total sequence length (0.0 to 1.0)."""
        if self.length == 0:
            return 0.0
        return (self.count_g + self.count_c) / self.length

    @property
    def canonical_gc_fraction(self) -> float:
        """Fraction of G+C bases across non-ambiguous ACGT bases (0.0 to 1.0)."""
        canonical = self.length - self.count_ambiguous
        if canonical == 0:
            return 0.0
        return (self.count_g + self.count_c) / canonical

    def to_dict(self) -> dict[str, object]:
        """Serialize composition metrics to a JSON-compatible dictionary."""
        return {
            "length": self.length,
            "count_a": self.count_a,
            "count_c": self.count_c,
            "count_g": self.count_g,
            "count_t": self.count_t,
            "count_ambiguous": self.count_ambiguous,
            "gc_fraction": round(self.gc_fraction, 6),
            "canonical_gc_fraction": round(self.canonical_gc_fraction, 6),
        }
