"""Tests for NumPy sequence decoding, ChunkBatch row decoding, and the genomics CLI."""

import json
from pathlib import Path

import numpy as np
import pytest

from genomics import (
    PipelineConfig,
    SequenceValidationError,
    decode_numpy_to_sequence,
    encode_sequence_to_numpy,
    iter_chunk_batches,
)
from genomics.__main__ import main

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_decode_numpy_to_sequence_round_trip_and_errors() -> None:
    original = "ACGTNACGTN"
    encoded = encode_sequence_to_numpy(original)
    assert decode_numpy_to_sequence(encoded) == original
    assert decode_numpy_to_sequence(np.empty(0, dtype=np.uint8)) == ""

    with pytest.raises(SequenceValidationError, match="1D"):
        decode_numpy_to_sequence(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(SequenceValidationError, match="integer"):
        decode_numpy_to_sequence(np.array([0.0, 1.0], dtype=np.float32))
    with pytest.raises(SequenceValidationError, match="0..4"):
        decode_numpy_to_sequence(np.array([0, 5], dtype=np.uint8))


def test_chunk_batch_decode_row_unpads_and_checks_bounds(tmp_path: Path) -> None:
    fasta = tmp_path / "decode_batch.fasta"
    fasta.write_text(">r1\nACGTACGTAA\n", encoding="utf-8")

    cfg = PipelineConfig(chunk_size=6, overlap=2, max_batch_chunks=4)
    batches = list(iter_chunk_batches(fasta, config=cfg))
    assert len(batches) == 1
    batch = batches[0]
    assert batch.size == 2
    assert batch.decode_row(0) == "ACGTAC"
    assert batch.decode_row(1) == "ACGTAA"

    with pytest.raises(IndexError):
        batch.decode_row(2)


def test_cli_inspect_and_chunk_json_and_errors(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    sample = str(DATA_DIR / "sample_crispr.fasta")

    assert main(["inspect", sample, "--chunk-size", "60", "--overlap", "22", "--json"]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["record_count"] == 2
    assert inspect_out["estimated_chunks"] >= 2

    assert main(["chunk", sample, "--chunk-size", "60", "--overlap", "22", "--json"]) == 0
    chunk_out = json.loads(capsys.readouterr().out)
    assert chunk_out["records_completed"] == 2
    assert chunk_out["total_chunks"] == inspect_out["estimated_chunks"]

    assert main(["inspect", str(tmp_path / "missing.fasta")]) == 1
    assert "Error:" in capsys.readouterr().err
