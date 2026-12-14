"""Reproducible synthetic FASTA dataset generator for known-answer & scaling tests."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
import random

from genomics.models import ChunkConfigError, SequenceValidationError
from genomics.validator import validate_and_normalize_sequence

_CANONICAL_ALPHABET = ("A", "C", "G", "T")


@dataclass(frozen=True, slots=True)
class PlantedMotif:
    """Record and coordinate of a known motif injected into a synthetic FASTA file."""

    record_id: str
    start: int
    end: int
    sequence: str


@dataclass(frozen=True, slots=True)
class SyntheticFastaResult:
    """Metadata and planted ground-truth locations produced by ``generate_synthetic_fasta``."""

    path: Path
    num_records: int
    total_bases: int
    seed: int
    is_gzipped: bool
    planted_motifs: tuple[PlantedMotif, ...]


def generate_synthetic_fasta(
    output_path: str | Path,
    num_records: int = 2,
    bases_per_record: int = 1_000,
    seed: int = 42,
    ambiguous_rate: float = 0.0,
    motifs_per_record: tuple[str, ...] = (),
    line_width: int = 80,
    gzip_output: bool = False,
) -> SyntheticFastaResult:
    """Generate a reproducible synthetic FASTA(.gz) file with optional planted motifs.

    Args:
        output_path: Destination ``.fasta`` or ``.fasta.gz`` path.
        num_records: Number of FASTA records to generate (``>= 1``).
        bases_per_record: Sequence length per record in bp (``>= 1``).
        seed: Random seed for reproducible base generation and motif placement.
        ambiguous_rate: Probability in ``[0.0, 1.0]`` of emitting ``N`` at non-motif bases.
        motifs_per_record: Optional DNA/RNA motifs planted once per record at known offsets.
        line_width: FASTA sequence wrap width (``>= 1``).
        gzip_output: Write gzip-compressed output when True.
    """
    if num_records < 1:
        raise ChunkConfigError(f"num_records must be >= 1, got {num_records}.")
    if bases_per_record < 1:
        raise ChunkConfigError(f"bases_per_record must be >= 1, got {bases_per_record}.")
    if line_width < 1:
        raise ChunkConfigError(f"line_width must be >= 1, got {line_width}.")
    if not (0.0 <= ambiguous_rate <= 1.0):
        raise SequenceValidationError("ambiguous_rate must be between 0.0 and 1.0.")

    normalized_motifs: list[str] = []
    for idx, raw_motif in enumerate(motifs_per_record):
        norm, _, _ = validate_and_normalize_sequence(
            raw_motif,
            record_id=f"motif_{idx}",
        )
        normalized_motifs.append(norm)

    total_motif_len = sum(len(m) for m in normalized_motifs)
    if total_motif_len > bases_per_record:
        raise SequenceValidationError(
            f"Combined motif length ({total_motif_len}) exceeds bases_per_record ({bases_per_record})."
        )

    rng = random.Random(seed)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    planted: list[PlantedMotif] = []

    opener = gzip.open if gzip_output else Path.open
    open_kwargs = {"mode": "wt", "encoding": "utf-8"}

    with opener(dest, **open_kwargs) as handle:  # type: ignore[arg-type]
        for rec_idx in range(num_records):
            record_id = f"synth_rec_{rec_idx}"
            bases = [
                "N" if rng.random() < ambiguous_rate else rng.choice(_CANONICAL_ALPHABET)
                for _ in range(bases_per_record)
            ]

            if normalized_motifs:
                slot_width = bases_per_record // len(normalized_motifs)
                for m_idx, motif in enumerate(normalized_motifs):
                    slot_start = m_idx * slot_width
                    max_offset = max(0, slot_width - len(motif))
                    start = slot_start + (rng.randint(0, max_offset) if max_offset > 0 else 0)
                    end = start + len(motif)
                    bases[start:end] = list(motif)
                    planted.append(
                        PlantedMotif(
                            record_id=record_id,
                            start=start,
                            end=end,
                            sequence=motif,
                        )
                    )

            seq = "".join(bases)
            handle.write(f">{record_id} synthetic seed={seed} length={bases_per_record}\n")
            for pos in range(0, len(seq), line_width):
                handle.write(seq[pos : pos + line_width] + "\n")

    return SyntheticFastaResult(
        path=dest,
        num_records=num_records,
        total_bases=num_records * bases_per_record,
        seed=seed,
        is_gzipped=gzip_output,
        planted_motifs=tuple(planted),
    )
