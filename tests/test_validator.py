"""Unit tests for DNA normalization, validation, ambiguous-base policies, and encoding."""

import numpy as np
import pytest

from genomics.models import AmbiguousBasePolicy, SequenceValidationError, ValidationConfig
from genomics.validator import (
    count_ambiguous_bases,
    encode_sequence_to_numpy,
    normalize_raw_sequence,
    validate_and_normalize_sequence,
)


def test_normalize_raw_sequence_strips_whitespace_and_uppercases() -> None:
    raw = "  atcg \n\t gcta \r\n"
    assert normalize_raw_sequence(raw) == "ATCGGCTA"


def test_normalize_raw_sequence_optional_u_to_t() -> None:
    assert normalize_raw_sequence("augc", convert_u_to_t=True) == "ATGC"
    assert normalize_raw_sequence("augc", convert_u_to_t=False) == "AUGC"


def test_strict_policy_rejects_ambiguous_n() -> None:
    cfg = ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.STRICT)
    with pytest.raises(SequenceValidationError, match="strict"):
        validate_and_normalize_sequence("ATCGN", config=cfg, record_id="r1")


def test_allow_n_policy_accepts_n_and_rejects_other_iupac() -> None:
    cfg = ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.ALLOW_N)
    seq, count, ratio = validate_and_normalize_sequence("atcgN", config=cfg, record_id="r1")
    assert seq == "ATCGN"
    assert count == 1
    assert ratio == pytest.approx(0.2)

    with pytest.raises(SequenceValidationError, match="R"):
        validate_and_normalize_sequence("ATCGR", config=cfg, record_id="r1")


def test_replace_ambiguous_with_n_policy() -> None:
    cfg = ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.REPLACE_AMBIGUOUS_WITH_N)
    seq, count, ratio = validate_and_normalize_sequence("atcgRYSW", config=cfg, record_id="r2")
    assert seq == "ATCGNNNN"
    assert count == 4
    assert ratio == pytest.approx(0.5)


def test_allow_iupac_preserves_extended_symbols() -> None:
    cfg = ValidationConfig(ambiguous_policy=AmbiguousBasePolicy.ALLOW_IUPAC)
    seq, count, _ = validate_and_normalize_sequence("ATCGryswn", config=cfg, record_id="r3")
    assert seq == "ATCGRYSWN"
    assert count == 5


def test_invalid_characters_and_min_length_and_ratio_thresholds() -> None:
    with pytest.raises(SequenceValidationError, match="below minimum"):
        validate_and_normalize_sequence(
            "ATG", config=ValidationConfig(min_length=4), record_id="short"
        )

    with pytest.raises(SequenceValidationError, match="invalid DNA base"):
        validate_and_normalize_sequence("ATCG*1", record_id="bad_chars")

    with pytest.raises(SequenceValidationError, match="max_ambiguous_ratio"):
        validate_and_normalize_sequence(
            "ATNN",
            config=ValidationConfig(max_ambiguous_ratio=0.25),
            record_id="too_ambig",
        )


def test_count_ambiguous_bases() -> None:
    assert count_ambiguous_bases("ACGTACGT") == 0
    assert count_ambiguous_bases("ACGTNRY") == 3


def test_encode_sequence_to_numpy() -> None:
    encoded = encode_sequence_to_numpy("ACGTNR")
    assert encoded.dtype == np.uint8
    assert encoded.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(encoded, np.array([0, 1, 2, 3, 4, 4], dtype=np.uint8))

    assert encode_sequence_to_numpy("").size == 0

    with pytest.raises(SequenceValidationError):
        encode_sequence_to_numpy("ACGTZ")
