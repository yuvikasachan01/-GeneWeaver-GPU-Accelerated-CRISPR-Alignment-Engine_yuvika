"""Tests for transparent gzip-compressed FASTA parsing and streaming."""

import gzip
from pathlib import Path

import pytest

from genomics import (
    FastaFormatError,
    PipelineConfig,
    PipelineStats,
    iter_chunk_batches,
    parse_fasta_file,
    stream_fasta_chunks,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_gzip_fasta_parsing_matches_plain_fasta(tmp_path: Path) -> None:
    plain_path = DATA_DIR / "sample_crispr.fasta"
    gz_path = tmp_path / "sample_crispr.fasta.gz"
    gz_path.write_bytes(gzip.compress(plain_path.read_bytes()))

    assert parse_fasta_file(gz_path) == parse_fasta_file(plain_path)


def test_gzip_fasta_streaming_and_batches_match_plain(tmp_path: Path) -> None:
    plain_path = DATA_DIR / "sample_crispr.fasta"
    gz_path = tmp_path / "sample_crispr.fasta.gz"
    gz_path.write_bytes(gzip.compress(plain_path.read_bytes()))

    cfg = PipelineConfig(chunk_size=48, overlap=22, max_batch_chunks=4)
    plain_chunks = list(stream_fasta_chunks(plain_path, config=cfg))

    progress: list[PipelineStats] = []
    gz_chunks = list(stream_fasta_chunks(gz_path, config=cfg, on_progress=progress.append))
    assert gz_chunks == plain_chunks
    assert progress[-1].progress_fraction == pytest.approx(1.0)
    assert progress[-1].records_completed == 2

    gz_batches = list(iter_chunk_batches(gz_path, config=cfg))
    assert sum(batch.size for batch in gz_batches) == len(plain_chunks)


def test_corrupt_or_non_fasta_gzip_raises_format_error(tmp_path: Path) -> None:
    plain_path = DATA_DIR / "sample_crispr.fasta"
    compressed = gzip.compress(plain_path.read_bytes())

    truncated_gz = tmp_path / "truncated.fasta.gz"
    truncated_gz.write_bytes(compressed[: len(compressed) // 2])

    with pytest.raises(FastaFormatError, match="corrupt"):
        parse_fasta_file(truncated_gz)
    with pytest.raises(FastaFormatError, match="corrupt"):
        list(stream_fasta_chunks(truncated_gz))

    bad_content_gz = tmp_path / "not_fasta.fasta.gz"
    bad_content_gz.write_bytes(gzip.compress(b"ACGTACGTACGT\n"))

    with pytest.raises(FastaFormatError, match="start with '>'"):
        parse_fasta_file(bad_content_gz)
    with pytest.raises(FastaFormatError, match="start with '>'"):
        list(stream_fasta_chunks(bad_content_gz))
