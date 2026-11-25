"""GeneWeaver genomics package: FASTA parsing, validation, and sequence chunking."""

from genomics.chunker import chunk_records, chunk_sequence, validate_chunk_params
from genomics.models import (
    AmbiguousBasePolicy,
    ChunkConfigError,
    FastaFormatError,
    FastaRecord,
    GenomicsError,
    SequenceChunk,
    SequenceValidationError,
    ValidationConfig,
)
from genomics.parser import iter_fasta_records, parse_fasta_file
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
    "ChunkConfigError",
    "FastaFormatError",
    "FastaRecord",
    "GenomicsError",
    "IUPAC_AMBIGUOUS_BASES",
    "SequenceChunk",
    "SequenceValidationError",
    "ValidationConfig",
    "chunk_records",
    "chunk_sequence",
    "count_ambiguous_bases",
    "encode_sequence_to_numpy",
    "iter_fasta_records",
    "normalize_raw_sequence",
    "parse_fasta_file",
    "validate_and_normalize_sequence",
    "validate_chunk_params",
]
