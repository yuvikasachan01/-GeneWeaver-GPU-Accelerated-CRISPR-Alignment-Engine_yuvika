"""Tests for synthetic FASTA generation and zero-duplicate chunk hit ownership."""

from pathlib import Path

import pytest

from genomics import (
    ChunkConfigError,
    PipelineConfig,
    SequenceValidationError,
    generate_synthetic_fasta,
    is_primary_hit_owner,
    parse_fasta_file,
    recommended_overlap,
    stream_fasta_chunks,
)


def test_generate_synthetic_fasta_reproducible_with_planted_motifs(tmp_path: Path) -> None:
    motif_a = "GGCATGCTGCATGCATGCTGAGG"
    motif_b = "ATCGATCGATCGATCGATCGNGG"

    out_1 = tmp_path / "synth1.fasta"
    out_2 = tmp_path / "synth2.fasta"
    out_gz = tmp_path / "synth.fasta.gz"

    res_1 = generate_synthetic_fasta(
        out_1,
        num_records=2,
        bases_per_record=240,
        seed=123,
        ambiguous_rate=0.05,
        motifs_per_record=(motif_a, motif_b),
    )
    res_2 = generate_synthetic_fasta(
        out_2,
        num_records=2,
        bases_per_record=240,
        seed=123,
        ambiguous_rate=0.05,
        motifs_per_record=(motif_a, motif_b),
    )
    res_gz = generate_synthetic_fasta(
        out_gz,
        num_records=2,
        bases_per_record=240,
        seed=123,
        ambiguous_rate=0.05,
        motifs_per_record=(motif_a, motif_b),
        gzip_output=True,
    )

    assert out_1.read_text(encoding="utf-8") == out_2.read_text(encoding="utf-8")
    assert res_1.planted_motifs == res_2.planted_motifs == res_gz.planted_motifs
    assert len(res_1.planted_motifs) == 4

    records = parse_fasta_file(out_gz)
    assert len(records) == 2
    by_id = {rec.record_id: rec for rec in records}
    for planted in res_1.planted_motifs:
        rec = by_id[planted.record_id]
        assert rec.sequence[planted.start : planted.end] == planted.sequence


def test_generate_synthetic_fasta_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ChunkConfigError):
        generate_synthetic_fasta(tmp_path / "bad.fasta", num_records=0)
    with pytest.raises(SequenceValidationError):
        generate_synthetic_fasta(tmp_path / "bad.fasta", ambiguous_rate=1.5)
    with pytest.raises(SequenceValidationError):
        generate_synthetic_fasta(
            tmp_path / "bad.fasta",
            bases_per_record=10,
            motifs_per_record=("ACGTACGTACGT",),
        )


@pytest.mark.parametrize(
    ("seq_len", "chunk_size", "overlap", "window_len"),
    [
        (25, 10, 3, 4),
        (50, 30, recommended_overlap(20, 3), 23),
        (182, 60, recommended_overlap(20, 3), 23),
        (17, 10, 2, 3),
    ],
)
def test_is_primary_hit_owner_deduplicates_every_window_exactly_once(
    tmp_path: Path,
    seq_len: int,
    chunk_size: int,
    overlap: int,
    window_len: int,
) -> None:
    fasta = tmp_path / "ownership.fasta"
    generate_synthetic_fasta(fasta, num_records=1, bases_per_record=seq_len, seed=7)

    chunks = list(
        stream_fasta_chunks(fasta, config=PipelineConfig(chunk_size=chunk_size, overlap=overlap))
    )
    owned_positions: list[int] = []
    for idx, chunk in enumerate(chunks):
        is_last = idx == len(chunks) - 1
        for local_offset in range(0, chunk.length - window_len + 1):
            if is_primary_hit_owner(
                chunk,
                local_offset,
                chunk_size=chunk_size,
                overlap=overlap,
                is_last_chunk=is_last,
            ):
                owned_positions.append(chunk.to_global_position(local_offset))

    expected_positions = list(range(0, seq_len - window_len + 1))
    assert owned_positions == expected_positions
