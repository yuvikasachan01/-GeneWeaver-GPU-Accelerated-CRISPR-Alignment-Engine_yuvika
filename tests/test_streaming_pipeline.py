"""Week 2 tests for memory-aware streaming FASTA chunking and large-file handling."""

from pathlib import Path
import tracemalloc

import numpy as np
import pytest

from genomics.chunker import chunk_records
from genomics.models import (
    AmbiguousBasePolicy,
    ChunkConfigError,
    FastaFormatError,
    SequenceValidationError,
    ValidationConfig,
)
from genomics.parser import iter_fasta_records
from genomics.pipeline import (
    PipelineConfig,
    PipelineStats,
    iter_chunk_batches,
    pack_chunk_batch,
    stream_fasta_chunks,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _write_synthetic_large_fasta(
    path: Path,
    num_records: int,
    bases_per_record: int,
    line_width: int = 80,
) -> None:
    """Write a synthetic multi-megabase FASTA file using minimal generator memory."""
    motif = "ACGTACGTAGGCTAGCTAGCN" + ("ACGT" * 14) + "ACG"
    assert len(motif) == line_width
    full_lines, remainder = divmod(bases_per_record, line_width)
    with path.open("w", encoding="utf-8") as handle:
        for rec_idx in range(num_records):
            handle.write(f">synth_large_{rec_idx} synthetic benchmark chromosome\n")
            for _ in range(full_lines):
                handle.write(motif + "\n")
            if remainder:
                handle.write(motif[:remainder] + "\n")


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (32, 0),
        (32, 8),
        (50, 22),
        (10_000, 64),
    ],
)
def test_streaming_matches_in_memory_chunking_parity(
    chunk_size: int,
    overlap: int,
) -> None:
    fasta_path = DATA_DIR / "sample_crispr.fasta"
    expected = list(
        chunk_records(
            iter_fasta_records(fasta_path),
            chunk_size=chunk_size,
            overlap=overlap,
        )
    )
    cfg = PipelineConfig(chunk_size=chunk_size, overlap=overlap)
    actual = list(stream_fasta_chunks(fasta_path, config=cfg))
    assert actual == expected


def test_streaming_ambiguous_policies_and_record_validation(tmp_path: Path) -> None:
    fasta_path = DATA_DIR / "sample_ambiguous.fasta"
    cfg_replace = PipelineConfig(
        chunk_size=24,
        overlap=6,
        validation=ValidationConfig(
            ambiguous_policy=AmbiguousBasePolicy.REPLACE_AMBIGUOUS_WITH_N
        ),
    )
    expected = list(
        chunk_records(
            iter_fasta_records(fasta_path, cfg_replace.validation),
            chunk_size=24,
            overlap=6,
        )
    )
    actual = list(stream_fasta_chunks(fasta_path, config=cfg_replace))
    assert actual == expected

    # Record-level max_ambiguous_ratio enforcement across multiple lines
    high_n_fasta = tmp_path / "high_n.fasta"
    high_n_fasta.write_text(">r1\nACGT\nNNNN\n", encoding="utf-8")
    cfg_ratio = PipelineConfig(
        chunk_size=4,
        overlap=1,
        validation=ValidationConfig(max_ambiguous_ratio=0.25),
    )
    with pytest.raises(SequenceValidationError, match="max_ambiguous_ratio"):
        list(stream_fasta_chunks(high_n_fasta, config=cfg_ratio))

    # Empty sequence record between headers
    empty_rec = tmp_path / "empty_rec.fasta"
    empty_rec.write_text(">r1\n>r2\nACGT\n", encoding="utf-8")
    with pytest.raises(SequenceValidationError, match="below minimum"):
        list(stream_fasta_chunks(empty_rec))

    # Duplicate ID detection in streaming mode
    dup_rec = tmp_path / "dup_rec.fasta"
    dup_rec.write_text(">dup\nACGT\n>dup\nTGCA\n", encoding="utf-8")
    with pytest.raises(FastaFormatError, match="Duplicate"):
        list(stream_fasta_chunks(dup_rec))


def test_iter_chunk_batches_respects_count_and_byte_budgets(tmp_path: Path) -> None:
    fasta_path = tmp_path / "batch_test.fasta"
    fasta_path.write_text(
        ">rec1\n" + ("ACGT" * 60) + "\n>rec2\n" + ("TGCA" * 25) + "\n",
        encoding="utf-8",
    )

    # Chunk size 64 -> ~100 bytes per chunk row; max_batch_bytes=260 forces max ~2 chunks/batch
    cfg = PipelineConfig(
        chunk_size=64,
        overlap=16,
        max_batch_chunks=10,
        max_batch_bytes=260,
    )
    batches = list(iter_chunk_batches(fasta_path, config=cfg))
    assert len(batches) >= 3

    reconstructed_count = 0
    for batch in batches:
        assert 1 <= batch.size <= 10
        assert batch.encoded_sequences.dtype == np.uint8
        assert batch.encoded_sequences.flags["C_CONTIGUOUS"]
        assert batch.encoded_sequences.shape[0] == batch.size
        assert batch.nbytes <= 260 or batch.size == 1
        reconstructed_count += batch.size

    direct_chunks = list(stream_fasta_chunks(fasta_path, config=cfg))
    assert reconstructed_count == len(direct_chunks)

    # Verify right-padding on tail chunks
    last_batch = batches[-1]
    last_len = int(last_batch.lengths[-1])
    width = last_batch.encoded_sequences.shape[1]
    if last_len < width:
        assert np.all(last_batch.encoded_sequences[-1, last_len:] == cfg.pad_value)


def test_large_synthetic_fasta_streaming_uses_bounded_memory(tmp_path: Path) -> None:
    # 4 MB synthetic FASTA across 2 records (2,000,000 bp each)
    large_fasta = tmp_path / "large_4mb.fasta"
    _write_synthetic_large_fasta(large_fasta, num_records=2, bases_per_record=2_000_000)

    progress_events: list[PipelineStats] = []
    cfg = PipelineConfig(
        chunk_size=8192,
        overlap=64,
        max_batch_chunks=16,
        max_batch_bytes=256 * 1024,
    )

    tracemalloc.start()
    try:
        total_chunks = 0
        for batch in iter_chunk_batches(
            large_fasta,
            config=cfg,
            on_progress=progress_events.append,
        ):
            total_chunks += batch.size
            assert batch.nbytes <= cfg.max_batch_bytes
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert total_chunks > 400
    assert len(progress_events) == 2
    assert progress_events[-1].records_completed == 2
    assert progress_events[-1].bases_processed == 4_000_000
    assert progress_events[-1].progress_fraction == pytest.approx(1.0)

    # Peak traced Python allocation while streaming 4 MB file must stay well under file size
    # (confirming we never materialize full 2 MB chromosome strings or all chunks at once)
    assert peak_bytes < 1_500_000, f"Peak traced memory too high: {peak_bytes} bytes"


def test_pipeline_config_and_empty_pack_validation() -> None:
    with pytest.raises(ChunkConfigError):
        PipelineConfig(max_batch_chunks=0)
    with pytest.raises(ChunkConfigError):
        PipelineConfig(max_batch_bytes=0)
    with pytest.raises(ChunkConfigError):
        PipelineConfig(pad_value=300)
    with pytest.raises(ChunkConfigError):
        pack_chunk_batch([])
