"""Tests for preflight FASTA manifest inspection, chunk estimation, and CRISPR guide helpers."""

import gzip
from pathlib import Path

import pytest

from genomics import (
    AmbiguousBasePolicy,
    ChunkConfigError,
    FastaFormatError,
    FastaRecord,
    PipelineConfig,
    SequenceValidationError,
    ValidationConfig,
    chunk_sequence,
    estimate_chunk_count,
    inspect_fasta_file,
    reverse_complement,
    stream_fasta_chunks,
    validate_guide_rna,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_reverse_complement_canonical_and_iupac() -> None:
    assert reverse_complement("acgt") == "ACGT"
    assert reverse_complement("AAGCT") == "AGCTT"
    assert reverse_complement("ACGTNRYSWKMBDHV") == "BDHVKMWSRYNACGT"
    assert reverse_complement("augc", convert_u_to_t=True) == "GCAT"

    with pytest.raises(SequenceValidationError):
        reverse_complement("ACGTZ")


def test_validate_guide_rna_normalization_and_validation() -> None:
    assert validate_guide_rna("  ggcaugcugcaugcaugcug \n") == "GGCATGCTGCATGCATGCTG"
    assert (
        validate_guide_rna("ACGTN" * 4, expected_length=20, allow_ambiguous=True)
        == "ACGTNACGTNACGTNACGTN"
    )

    with pytest.raises(SequenceValidationError, match="20 nt"):
        validate_guide_rna("ACGT" * 6, expected_length=20)
    with pytest.raises(SequenceValidationError, match="below minimum"):
        validate_guide_rna("ACGT", expected_length=20)
    with pytest.raises(SequenceValidationError, match="strict"):
        validate_guide_rna("ACGTN" * 4, expected_length=20, allow_ambiguous=False)


@pytest.mark.parametrize("seq_len", [0, 1, 8, 10, 11, 17, 24, 25, 31])
def test_estimate_chunk_count_matches_actual_chunk_sequence(seq_len: int) -> None:
    chunk_size = 10
    overlap = 3
    estimated = estimate_chunk_count(seq_len, chunk_size=chunk_size, overlap=overlap)
    if seq_len == 0:
        assert estimated == 0
        return

    rec = FastaRecord(
        record_id="r",
        description="r",
        sequence="A" * seq_len,
        length=seq_len,
        ambiguous_count=0,
        ambiguous_ratio=0.0,
    )
    actual = len(list(chunk_sequence(rec, chunk_size=chunk_size, overlap=overlap)))
    assert estimated == actual


def test_estimate_chunk_count_rejects_negative_length() -> None:
    with pytest.raises(ChunkConfigError):
        estimate_chunk_count(-1)


def test_inspect_fasta_file_plain_and_gzip_parity(tmp_path: Path) -> None:
    plain_path = DATA_DIR / "sample_crispr.fasta"
    gz_path = tmp_path / "sample_crispr.fasta.gz"
    gz_path.write_bytes(gzip.compress(plain_path.read_bytes()))

    cfg = PipelineConfig(chunk_size=50, overlap=22)
    expected_chunks = list(stream_fasta_chunks(plain_path, config=cfg))

    plain_manifest = inspect_fasta_file(plain_path, chunk_size=50, overlap=22)
    gz_manifest = inspect_fasta_file(gz_path, chunk_size=50, overlap=22)

    assert not plain_manifest.is_gzipped
    assert gz_manifest.is_gzipped
    assert plain_manifest.record_count == gz_manifest.record_count == 2
    assert plain_manifest.total_bases == gz_manifest.total_bases
    assert plain_manifest.total_ambiguous_bases == gz_manifest.total_ambiguous_bases == 0
    assert plain_manifest.estimated_chunks == gz_manifest.estimated_chunks == len(expected_chunks)
    assert plain_manifest.to_dict()["record_count"] == 2


def test_inspect_fasta_file_enforces_validation_rules(tmp_path: Path) -> None:
    ambig_path = DATA_DIR / "sample_ambiguous.fasta"
    with pytest.raises(SequenceValidationError):
        inspect_fasta_file(
            ambig_path,
            validation_config=ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.STRICT),
        )

    dup_path = tmp_path / "dup.fasta"
    dup_path.write_text(">x\nACGT\n>x\nTGCA\n", encoding="utf-8")
    with pytest.raises(FastaFormatError, match="Duplicate"):
        inspect_fasta_file(dup_path)
