"""DNA sequence normalization, validation, ambiguous-base handling, and NumPy encoding."""

from __future__ import annotations

import numpy as np

from genomics.models import (
    AmbiguousBasePolicy,
    BaseComposition,
    SequenceValidationError,
    ValidationConfig,
)

CANONICAL_DNA_BASES = frozenset({"A", "C", "G", "T"})
IUPAC_AMBIGUOUS_BASES = frozenset({"N", "R", "Y", "S", "W", "K", "M", "B", "D", "H", "V"})
ALL_IUPAC_DNA_BASES = CANONICAL_DNA_BASES | IUPAC_AMBIGUOUS_BASES

_WHITESPACE_TRANSLATION = str.maketrans("", "", " \t\r\n\v\f")
_AMBIGUOUS_TO_N_TRANSLATION = str.maketrans({base: "N" for base in IUPAC_AMBIGUOUS_BASES})
_IUPAC_COMPLEMENT_TRANSLATION = str.maketrans(
    "ACGTNRYSWKMBDHV",
    "TGCANYRSWMKVHDB",
)

# Precomputed ASCII lookup table mapping DNA characters to compact uint8 codes:
# A -> 0, C -> 1, G -> 2, T -> 3, N / IUPAC ambiguous -> 4, invalid -> 255
_INVALID_CODE = 255
_ENCODE_LUT = np.full(256, _INVALID_CODE, dtype=np.uint8)
_ENCODE_LUT[ord("A")] = 0
_ENCODE_LUT[ord("C")] = 1
_ENCODE_LUT[ord("G")] = 2
_ENCODE_LUT[ord("T")] = 3
for _ambig in IUPAC_AMBIGUOUS_BASES:
    _ENCODE_LUT[ord(_ambig)] = 4

_DECODE_LUT = np.zeros(256, dtype=np.uint8)
_DECODE_LUT[0] = ord("A")
_DECODE_LUT[1] = ord("C")
_DECODE_LUT[2] = ord("G")
_DECODE_LUT[3] = ord("T")
_DECODE_LUT[4] = ord("N")


def normalize_raw_sequence(raw_sequence: str, convert_u_to_t: bool = False) -> str:
    """Strip whitespace and uppercase a raw DNA sequence string."""
    cleaned = raw_sequence.translate(_WHITESPACE_TRANSLATION).upper()
    if convert_u_to_t:
        cleaned = cleaned.replace("U", "T")
    return cleaned


def _allowed_bases_for_policy(policy: AmbiguousBasePolicy) -> frozenset[str]:
    """Return the set of permitted bases for the given ambiguous-base policy."""
    if policy == AmbiguousBasePolicy.STRICT:
        return CANONICAL_DNA_BASES
    if policy == AmbiguousBasePolicy.ALLOW_N:
        return CANONICAL_DNA_BASES | {"N"}
    return ALL_IUPAC_DNA_BASES


def validate_and_normalize_sequence(
    raw_sequence: str,
    config: ValidationConfig | None = None,
    record_id: str = "<unknown>",
) -> tuple[str, int, float]:
    """Validate and normalize a DNA sequence according to ``config``.

    Returns:
        Tuple of ``(normalized_sequence, ambiguous_count, ambiguous_ratio)``.

    Raises:
        SequenceValidationError: If length, alphabet, or ambiguity thresholds fail.
    """
    cfg = config or ValidationConfig()
    normalized = normalize_raw_sequence(raw_sequence, convert_u_to_t=cfg.convert_u_to_t)

    if len(normalized) < cfg.min_length:
        raise SequenceValidationError(
            f"Record '{record_id}' has length {len(normalized)}, "
            f"below minimum required length {cfg.min_length}."
        )

    allowed = _allowed_bases_for_policy(cfg.ambiguous_policy)
    observed = set(normalized)
    disallowed = observed - allowed
    if disallowed:
        bad_chars = ", ".join(sorted(disallowed))
        raise SequenceValidationError(
            f"Record '{record_id}' contains invalid DNA base(s) for policy "
            f"'{cfg.ambiguous_policy.value}': {bad_chars}."
        )

    if cfg.ambiguous_policy == AmbiguousBasePolicy.REPLACE_AMBIGUOUS_WITH_N:
        normalized = normalized.translate(_AMBIGUOUS_TO_N_TRANSLATION)

    ambiguous_count = count_ambiguous_bases(normalized)
    ambiguous_ratio = ambiguous_count / len(normalized)

    if cfg.max_ambiguous_ratio is not None and ambiguous_ratio > cfg.max_ambiguous_ratio:
        raise SequenceValidationError(
            f"Record '{record_id}' ambiguous base ratio {ambiguous_ratio:.4f} exceeds "
            f"max_ambiguous_ratio {cfg.max_ambiguous_ratio:.4f}."
        )

    return normalized, ambiguous_count, ambiguous_ratio


def count_ambiguous_bases(normalized_sequence: str) -> int:
    """Count non-canonical (non-ACGT) bases in an already-normalized DNA sequence."""
    canonical_count = (
        normalized_sequence.count("A")
        + normalized_sequence.count("C")
        + normalized_sequence.count("G")
        + normalized_sequence.count("T")
    )
    return len(normalized_sequence) - canonical_count


def encode_sequence_to_numpy(normalized_sequence: str) -> np.ndarray:
    """Encode an uppercase IUPAC DNA string into a contiguous uint8 NumPy array.

    Encoding contract:
        ``A -> 0``, ``C -> 1``, ``G -> 2``, ``T -> 3``, ``N / IUPAC ambiguous -> 4``.

    Raises:
        SequenceValidationError: If non-ASCII or unmapped characters are present.
    """
    if not normalized_sequence:
        return np.empty(0, dtype=np.uint8)

    try:
        raw_bytes = normalized_sequence.encode("ascii")
    except UnicodeEncodeError as exc:
        raise SequenceValidationError("Sequence contains non-ASCII characters.") from exc

    byte_view = np.frombuffer(raw_bytes, dtype=np.uint8)
    encoded = _ENCODE_LUT[byte_view]
    if np.any(encoded == _INVALID_CODE):
        raise SequenceValidationError(
            "Sequence contains characters that cannot be encoded as IUPAC DNA."
        )
    return np.ascontiguousarray(encoded)


def _validate_encoded_array(encoded: np.ndarray) -> np.ndarray:
    """Validate that ``encoded`` is a 1D integer array with codes in ``0..4``."""
    arr = np.asarray(encoded)
    if arr.ndim != 1:
        raise SequenceValidationError(
            f"Encoded DNA array must be 1D, got shape {arr.shape}."
        )
    if arr.size == 0:
        return arr
    if not np.issubdtype(arr.dtype, np.integer):
        raise SequenceValidationError(
            f"Encoded DNA array must have integer dtype, got {arr.dtype}."
        )
    if np.any((arr < 0) | (arr > 4)):
        raise SequenceValidationError(
            "Encoded DNA array contains values outside valid range 0..4."
        )
    return arr


def decode_numpy_to_sequence(encoded: np.ndarray) -> str:
    """Decode a 1D ``uint8`` array (values ``0..4``) back into an uppercase DNA string."""
    arr = _validate_encoded_array(encoded)
    if arr.size == 0:
        return ""
    ascii_bytes = _DECODE_LUT[arr.astype(np.uint8, copy=False)]
    return ascii_bytes.tobytes().decode("ascii")


def analyze_composition(sequence_or_encoded: str | np.ndarray) -> BaseComposition:
    """Compute base counts and GC fractions from a DNA string or ``0..4`` NumPy array."""
    if isinstance(sequence_or_encoded, str):
        normalized = normalize_raw_sequence(sequence_or_encoded)
        arr = encode_sequence_to_numpy(normalized)
    else:
        arr = _validate_encoded_array(sequence_or_encoded)

    if arr.size == 0:
        return BaseComposition(
            length=0,
            count_a=0,
            count_c=0,
            count_g=0,
            count_t=0,
            count_ambiguous=0,
        )

    counts = np.bincount(arr.astype(np.uint8, copy=False), minlength=5)
    return BaseComposition(
        length=int(arr.size),
        count_a=int(counts[0]),
        count_c=int(counts[1]),
        count_g=int(counts[2]),
        count_t=int(counts[3]),
        count_ambiguous=int(counts[4]),
    )


def reverse_complement(raw_sequence: str, convert_u_to_t: bool = False) -> str:
    """Validate an IUPAC DNA sequence and return its reverse complement."""
    cfg = ValidationConfig(
        ambiguous_policy=AmbiguousBasePolicy.ALLOW_IUPAC,
        convert_u_to_t=convert_u_to_t,
        min_length=1,
    )
    normalized, _, _ = validate_and_normalize_sequence(
        raw_sequence,
        config=cfg,
        record_id="<reverse_complement>",
    )
    return normalized.translate(_IUPAC_COMPLEMENT_TRANSLATION)[::-1]


def validate_guide_rna(
    guide_sequence: str,
    expected_length: int = 20,
    allow_ambiguous: bool = False,
) -> str:
    """Normalize a CRISPR guide RNA/DNA spacer (converting ``U`` to ``T``) and validate length."""
    if expected_length < 1:
        raise SequenceValidationError("expected_length must be at least 1.")

    policy = AmbiguousBasePolicy.ALLOW_N if allow_ambiguous else AmbiguousBasePolicy.STRICT
    cfg = ValidationConfig(
        ambiguous_policy=policy,
        convert_u_to_t=True,
        min_length=expected_length,
    )
    normalized, _, _ = validate_and_normalize_sequence(
        guide_sequence,
        config=cfg,
        record_id="<guide>",
    )
    if len(normalized) != expected_length:
        raise SequenceValidationError(
            f"Guide sequence must be exactly {expected_length} nt, got {len(normalized)} nt."
        )
    return normalized
