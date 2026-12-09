"""Tests for Dask-ready chunk partition planning and record-filtered streaming."""

import gzip
from pathlib import Path

import pytest

from genomics import (
    ChunkConfigError,
    PipelineConfig,
    plan_chunk_partitions,
    stream_fasta_chunks,
    stream_record_chunks,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_plan_chunk_partitions_matches_streamed_chunks(tmp_path: Path) -> None:
    plain_path = DATA_DIR / "sample_crispr.fasta"
    gz_path = tmp_path / "sample_crispr.fasta.gz"
    gz_path.write_bytes(gzip.compress(plain_path.read_bytes()))

    cfg = PipelineConfig(chunk_size=50, overlap=22)
    partitions = plan_chunk_partitions(plain_path, config=cfg, chunks_per_partition=2)
    assert partitions == plan_chunk_partitions(gz_path, config=cfg, chunks_per_partition=2)
    assert len(partitions) > 0

    all_chunks = list(stream_fasta_chunks(plain_path, config=cfg))
    by_record_and_idx = {(c.record_id, c.chunk_index): c for c in all_chunks}

    covered_chunks = 0
    for idx, part in enumerate(partitions):
        assert part.partition_index == idx
        assert part.chunk_count >= 1
        covered_chunks += part.chunk_count

        part_chunks = [
            by_record_and_idx[(part.record_id, c_idx)]
            for c_idx in range(part.chunk_start_index, part.chunk_end_index)
        ]
        assert part_chunks[0].start == part.seq_start
        assert part_chunks[-1].end == part.seq_end
        assert part.to_dict()["chunk_count"] == part.chunk_count

    assert covered_chunks == len(all_chunks)


def test_plan_chunk_partitions_invalid_size() -> None:
    with pytest.raises(ChunkConfigError, match="chunks_per_partition"):
        plan_chunk_partitions(DATA_DIR / "sample_crispr.fasta", chunks_per_partition=0)


def test_stream_record_chunks_filters_records_and_handles_empty() -> None:
    sample_path = DATA_DIR / "sample_crispr.fasta"
    cfg = PipelineConfig(chunk_size=60, overlap=22)

    all_chunks = list(stream_fasta_chunks(sample_path, config=cfg))
    only_second = list(
        stream_record_chunks(sample_path, ["synth_chr2_region_B"], config=cfg)
    )
    assert only_second == [c for c in all_chunks if c.record_id == "synth_chr2_region_B"]
    assert len(only_second) > 0

    only_first = list(
        stream_record_chunks(sample_path, ["synth_chr1_region_A"], config=cfg)
    )
    assert only_first == [c for c in all_chunks if c.record_id == "synth_chr1_region_A"]

    assert list(stream_record_chunks(sample_path, [], config=cfg)) == []
    assert list(stream_record_chunks(sample_path, ["missing_id"], config=cfg)) == []
