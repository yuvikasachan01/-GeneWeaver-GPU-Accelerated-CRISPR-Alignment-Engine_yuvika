"""Unit tests for overlapping sequence chunk generation and coordinate mapping."""

import pytest

from genomics.chunker import chunk_records, chunk_sequence, validate_chunk_params
from genomics.models import ChunkConfigError, FastaRecord


def _make_record(seq: str, record_id: str = "chr_test") -> FastaRecord:
    ambig = len(seq) - sum(seq.count(b) for b in ("A", "C", "G", "T"))
    return FastaRecord(
        record_id=record_id,
        description=record_id,
        sequence=seq,
        length=len(seq),
        ambiguous_count=ambig,
        ambiguous_ratio=ambig / len(seq),
    )


def test_validate_chunk_params_rejects_invalid_values() -> None:
    assert validate_chunk_params(100, 20) == 80
    with pytest.raises(ChunkConfigError):
        validate_chunk_params(0, 0)
    with pytest.raises(ChunkConfigError):
        validate_chunk_params(100, -1)
    with pytest.raises(ChunkConfigError):
        validate_chunk_params(100, 100)


def test_chunk_sequence_shorter_than_chunk_size() -> None:
    record = _make_record("ATCGATCG")
    chunks = list(chunk_sequence(record, chunk_size=32, overlap=8))
    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].end == 8
    assert chunks[0].sequence == "ATCGATCG"


def test_chunk_sequence_overlap_and_reconstruction() -> None:
    # 25 bp sequence with chunk_size=10, overlap=3 -> stride=7:
    # [0:10], [7:17], [14:24], [21:25]
    seq = "ACGTACGTACGTACGTACGTACGTA"
    record = _make_record(seq)
    chunks = list(chunk_sequence(record, chunk_size=10, overlap=3))

    assert [(c.start, c.end) for c in chunks] == [(0, 10), (7, 17), (14, 24), (21, 25)]
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.sequence == seq[chunk.start : chunk.end]
        assert chunk.length == chunk.end - chunk.start

    # Check boundary overlap and global coordinate mapping
    assert chunks[0].sequence[-3:] == chunks[1].sequence[:3]
    assert chunks[1].to_global_position(2) == 9
    with pytest.raises(IndexError):
        chunks[1].to_global_position(10)


def test_chunk_sequence_exact_end_stops_without_redundant_tail() -> None:
    # 17 bp with chunk_size=10, overlap=3 -> [0:10], [7:17]
    seq = "A" * 17
    chunks = list(chunk_sequence(_make_record(seq), chunk_size=10, overlap=3))
    assert [(c.start, c.end) for c in chunks] == [(0, 10), (7, 17)]


def test_chunk_records_across_multiple_records() -> None:
    r1 = _make_record("A" * 15, record_id="r1")
    r2 = _make_record("C" * 12, record_id="r2")
    chunks = list(chunk_records([r1, r2], chunk_size=10, overlap=2))
    assert [(c.record_id, c.chunk_index, c.start, c.end) for c in chunks] == [
        ("r1", 0, 0, 10),
        ("r1", 1, 8, 15),
        ("r2", 0, 0, 10),
        ("r2", 1, 8, 12),
    ]
