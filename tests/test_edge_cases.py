"""Edge-case tests for CRISPR overlap sizing, chunk summaries, and FASTA corner cases."""

from pathlib import Path

import pytest

from genomics import (
    ChunkConfigError,
    PipelineConfig,
    ValidationConfig,
    chunk_records,
    iter_fasta_records,
    recommended_overlap,
    stream_fasta_chunks,
    summarize_chunks,
)


def test_recommended_overlap_for_crispr_windows() -> None:
    # Default 20-nt guide + 3-nt NGG PAM -> 22 bp overlap
    assert recommended_overlap() == 22
    assert recommended_overlap(guide_length=20, pam_length=0) == 19

    with pytest.raises(ChunkConfigError):
        recommended_overlap(guide_length=0)
    with pytest.raises(ChunkConfigError):
        recommended_overlap(pam_length=-1)


def test_summarize_chunks_empty_and_populated(tmp_path: Path) -> None:
    empty_summary = summarize_chunks([])
    assert empty_summary.total_chunks == 0
    assert empty_summary.total_bases == 0
    assert empty_summary.unique_records == 0
    assert empty_summary.min_chunk_length == 0
    assert empty_summary.max_chunk_length == 0

    fasta = tmp_path / "summary.fasta"
    fasta.write_text(">r1\nACGTACGTNN\n>r2\nACGT\n", encoding="utf-8")
    chunks = list(stream_fasta_chunks(fasta, PipelineConfig(chunk_size=6, overlap=2)))
    summary = summarize_chunks(chunks)

    assert summary.total_chunks == 3
    assert summary.total_bases == 16
    assert summary.unique_records == 2
    assert summary.total_ambiguous_bases == 2
    assert summary.min_chunk_length == 4
    assert summary.max_chunk_length == 6


def test_single_base_record_and_max_overlap(tmp_path: Path) -> None:
    fasta = tmp_path / "edge.fasta"
    fasta.write_text(">single\nA\n>slide1\nACGT\n", encoding="utf-8")

    cfg = PipelineConfig(chunk_size=2, overlap=1)
    streamed = list(stream_fasta_chunks(fasta, cfg))
    in_mem = list(chunk_records(iter_fasta_records(fasta), chunk_size=2, overlap=1))
    assert streamed == in_mem
    assert [(c.record_id, c.start, c.end) for c in streamed] == [
        ("single", 0, 1),
        ("slide1", 0, 2),
        ("slide1", 1, 3),
        ("slide1", 2, 4),
    ]


def test_crlf_fasta_and_u_to_t_streaming_parity(tmp_path: Path) -> None:
    fasta = tmp_path / "crlf_rna.fasta"
    fasta.write_bytes(b">rna_rec\r\nauGc\r\n\r\nugca\r\n")

    progress_fractions: list[float] = []
    cfg = PipelineConfig(
        chunk_size=5,
        overlap=2,
        validation=ValidationConfig(convert_u_to_t=True),
    )
    streamed = list(
        stream_fasta_chunks(
            fasta,
            config=cfg,
            on_progress=lambda stats: progress_fractions.append(stats.progress_fraction),
        )
    )
    assert [c.sequence for c in streamed] == ["ATGCT", "CTGCA"]
    assert progress_fractions == [pytest.approx(1.0)]
