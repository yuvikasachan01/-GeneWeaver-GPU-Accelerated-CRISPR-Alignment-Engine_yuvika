"""GeneWeaver genomics package: FASTA parsing, validation, and sequence chunking."""

from genomics.chunker import (
    chunk_records,
    chunk_sequence,
    recommended_overlap,
    summarize_chunks,
    validate_chunk_params,
)
from genomics.models import (
    AmbiguousBasePolicy,
    ChunkConfigError,
    ChunkSummary,
    FastaFormatError,
    FastaRecord,
    GenomicsError,
    SequenceChunk,
    SequenceValidationError,
    ValidationConfig,
)
from genomics.parser import iter_fasta_records, parse_fasta_file
from genomics.pipeline import (
    DEFAULT_PAD_VALUE,
    ChunkBatch,
    PipelineConfig,
    PipelineStats,
    estimate_chunk_encoded_bytes,
    iter_chunk_batches,
    pack_chunk_batch,
    stream_fasta_chunks,
)
from genomics.validator import (
    ALL_IUPAC_DNA_BASES,
    CANONICAL_DNA_BASES,
    IUPAC_AMBIGUOUS_BASES,
    count_ambiguous_bases,
    encode_sequence_to_numpy,
    normalize_raw_sequence,
    validate_and_normalize_sequence,
)

__all__ = [
    "ALL_IUPAC_DNA_BASES",
    "AmbiguousBasePolicy",
    "CANONICAL_DNA_BASES",
    "ChunkBatch",
    "ChunkConfigError",
    "ChunkSummary",
    "DEFAULT_PAD_VALUE",
    "FastaFormatError",
    "FastaRecord",
    "GenomicsError",
    "IUPAC_AMBIGUOUS_BASES",
    "PipelineConfig",
    "PipelineStats",
    "SequenceChunk",
    "SequenceValidationError",
    "ValidationConfig",
    "chunk_records",
    "chunk_sequence",
    "count_ambiguous_bases",
    "encode_sequence_to_numpy",
    "estimate_chunk_encoded_bytes",
    "iter_chunk_batches",
    "iter_fasta_records",
    "normalize_raw_sequence",
    "pack_chunk_batch",
    "parse_fasta_file",
    "recommended_overlap",
    "stream_fasta_chunks",
    "summarize_chunks",
    "validate_and_normalize_sequence",
    "validate_chunk_params",
]
