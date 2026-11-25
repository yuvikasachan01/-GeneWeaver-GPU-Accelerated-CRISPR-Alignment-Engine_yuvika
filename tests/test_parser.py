"""Unit tests for Biopython-based FASTA parsing and structural validation."""

from pathlib import Path

import pytest

from genomics.models import (
    AmbiguousBasePolicy,
    FastaFormatError,
    SequenceValidationError,
    ValidationConfig,
)
from genomics.parser import iter_fasta_records, parse_fasta_file

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_parse_sample_crispr_fasta() -> None:
    records = parse_fasta_file(DATA_DIR / "sample_crispr.fasta")
    assert len(records) == 2
    assert records[0].record_id == "synth_chr1_region_A"
    assert records[1].record_id == "synth_chr2_region_B"
    assert records[1].sequence.isupper()
    assert records[0].ambiguous_count == 0
    assert records[1].ambiguous_count == 0


def test_parse_sample_ambiguous_with_policies() -> None:
    path = DATA_DIR / "sample_ambiguous.fasta"

    with pytest.raises(SequenceValidationError):
        parse_fasta_file(path, ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.ALLOW_N))

    replaced = parse_fasta_file(
        path, ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.REPLACE_AMBIGUOUS_WITH_N)
    )
    assert len(replaced) == 2
    assert set(replaced[1].sequence) <= {"A", "C", "G", "T", "N"}

    preserved = parse_fasta_file(
        path, ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.ALLOW_IUPAC)
    )
    assert "R" in preserved[1].sequence


def test_missing_empty_and_malformed_fasta_errors(tmp_path: Path) -> None:
    with pytest.raises(FastaFormatError, match="not found"):
        parse_fasta_file(tmp_path / "does_not_exist.fasta")

    empty_file = tmp_path / "empty.fasta"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(FastaFormatError, match="empty"):
        parse_fasta_file(empty_file)

    no_header = tmp_path / "bad.fasta"
    no_header.write_text("ATCGATCGATCG\n", encoding="utf-8")
    with pytest.raises(FastaFormatError, match="start with '>'"):
        parse_fasta_file(no_header)

    duplicate_ids = tmp_path / "dup.fasta"
    duplicate_ids.write_text(">seq1\nATCG\n>seq1\nGCTA\n", encoding="utf-8")
    with pytest.raises(FastaFormatError, match="Duplicate"):
        parse_fasta_file(duplicate_ids)


def test_iter_fasta_records_is_lazy(tmp_path: Path) -> None:
    fasta = tmp_path / "lazy.fasta"
    fasta.write_text(">r1\nATCG\n>r2\nGCTA\n", encoding="utf-8")
    iterator = iter_fasta_records(fasta)
    first = next(iterator)
    assert first.record_id == "r1"
    second = next(iterator)
    assert second.record_id == "r2"
    with pytest.raises(StopIteration):
        next(iterator)
