"""Tests for nucleotide BaseComposition metrics and the CLI `plan` subcommand."""

import json
from pathlib import Path

import numpy as np
import pytest

from genomics import (
    SequenceValidationError,
    analyze_composition,
    encode_sequence_to_numpy,
)
from genomics.__main__ import main

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_analyze_composition_string_and_encoded_parity() -> None:
    seq = "acgtGGccNN"
    from_str = analyze_composition(seq)
    from_arr = analyze_composition(encode_sequence_to_numpy(seq.upper()))

    assert from_str == from_arr
    assert from_str.length == 10
    assert from_str.count_a == 1
    assert from_str.count_c == 3
    assert from_str.count_g == 3
    assert from_str.count_t == 1
    assert from_str.count_ambiguous == 2
    assert from_str.gc_fraction == pytest.approx(0.6)
    assert from_str.canonical_gc_fraction == pytest.approx(0.75)
    assert from_str.to_dict()["gc_fraction"] == pytest.approx(0.6)


def test_analyze_composition_empty_and_all_ambiguous_and_errors() -> None:
    empty = analyze_composition("")
    assert empty.length == 0
    assert empty.gc_fraction == 0.0
    assert empty.canonical_gc_fraction == 0.0

    only_n = analyze_composition("NNNN")
    assert only_n.count_ambiguous == 4
    assert only_n.gc_fraction == 0.0
    assert only_n.canonical_gc_fraction == 0.0

    with pytest.raises(SequenceValidationError):
        analyze_composition(np.array([0, 7], dtype=np.uint8))


def test_cli_plan_subcommand_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    sample = str(DATA_DIR / "sample_crispr.fasta")

    assert (
        main(
            [
                "plan",
                sample,
                "--chunk-size",
                "50",
                "--overlap",
                "22",
                "--chunks-per-partition",
                "2",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["partition_count"] >= 2
    assert sum(p["chunk_count"] for p in payload["partitions"]) >= 4

    assert main(["plan", sample, "--chunk-size", "50", "--overlap", "22"]) == 0
    assert "Planned " in capsys.readouterr().out
