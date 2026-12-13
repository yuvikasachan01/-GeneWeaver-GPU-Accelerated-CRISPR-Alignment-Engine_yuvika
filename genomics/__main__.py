"""CLI entry point (`python -m genomics`) for preflight FASTA inspection and chunking."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys

from genomics.models import AmbiguousBasePolicy, GenomicsError, ValidationConfig
from genomics.parser import inspect_fasta_file
from genomics.pipeline import (
    PipelineConfig,
    PipelineStats,
    iter_chunk_batches,
    plan_chunk_partitions,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m genomics",
        description="GeneWeaver Member 1 CLI for FASTA preflight inspection and chunk streaming.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("inspect", "Validate a FASTA(.gz) file and print manifest metrics."),
        ("chunk", "Stream a FASTA(.gz) file into memory-bounded ChunkBatch containers."),
        ("plan", "Generate Dask-ready ChunkPartition descriptors without loading sequences."),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("fasta_path", help="Path to a .fasta/.fa/.fna or .gz file.")
        sub.add_argument("--chunk-size", type=int, default=10_000, help="Chunk window size in bp.")
        sub.add_argument("--overlap", type=int, default=64, help="Overlap between chunks in bp.")
        sub.add_argument(
            "--policy",
            choices=[p.value for p in AmbiguousBasePolicy],
            default=AmbiguousBasePolicy.ALLOW_N.value,
            help="Ambiguous DNA base validation policy.",
        )
        sub.add_argument(
            "--convert-u-to-t",
            action="store_true",
            help="Convert RNA uracil ('U') to thymine ('T') during normalization.",
        )
        sub.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
        if name == "chunk":
            sub.add_argument(
                "--max-batch-chunks",
                type=int,
                default=64,
                help="Maximum chunks per emitted ChunkBatch.",
            )
            sub.add_argument(
                "--max-batch-bytes",
                type=int,
                default=4 * 1024 * 1024,
                help="Maximum byte budget per emitted ChunkBatch.",
            )
        if name == "plan":
            sub.add_argument(
                "--chunks-per-partition",
                type=int,
                default=32,
                help="Maximum chunks assigned per Dask partition.",
            )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the genomics CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        validation_cfg = ValidationConfig(
            ambiguous_policy=AmbiguousBasePolicy(args.policy),
            convert_u_to_t=args.convert_u_to_t,
        )

        if args.command == "inspect":
            manifest = inspect_fasta_file(
                args.fasta_path,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                validation_config=validation_cfg,
            )
            payload = manifest.to_dict()
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(
                    f"FASTA: {manifest.path} ({'gzip' if manifest.is_gzipped else 'plain'})\n"
                    f"Records: {manifest.record_count} | Bases: {manifest.total_bases} "
                    f"(ambiguous: {manifest.total_ambiguous_bases})\n"
                    f"Record length range: {manifest.min_record_length}..{manifest.max_record_length} bp\n"
                    f"Estimated chunks (size={args.chunk_size}, overlap={args.overlap}): "
                    f"{manifest.estimated_chunks}"
                )
            return 0

        if args.command == "plan":
            cfg = PipelineConfig(
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                validation=validation_cfg,
            )
            partitions = plan_chunk_partitions(
                args.fasta_path,
                config=cfg,
                chunks_per_partition=args.chunks_per_partition,
            )
            payload = {
                "path": str(args.fasta_path),
                "partition_count": len(partitions),
                "partitions": [p.to_dict() for p in partitions],
            }
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                total_chunks = sum(p.chunk_count for p in partitions)
                print(
                    f"Planned {len(partitions)} partition(s) covering {total_chunks} chunk(s) "
                    f"from '{args.fasta_path}'."
                )
            return 0

        cfg = PipelineConfig(
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            validation=validation_cfg,
            max_batch_chunks=args.max_batch_chunks,
            max_batch_bytes=args.max_batch_bytes,
        )
        progress_log: list[PipelineStats] = []
        batches = 0
        total_chunks = 0
        total_batch_bytes = 0
        for batch in iter_chunk_batches(
            args.fasta_path,
            config=cfg,
            on_progress=progress_log.append,
        ):
            batches += 1
            total_chunks += batch.size
            total_batch_bytes += batch.nbytes

        final_stats = progress_log[-1] if progress_log else None
        payload = {
            "path": str(args.fasta_path),
            "batches": batches,
            "total_chunks": total_chunks,
            "total_batch_bytes": total_batch_bytes,
            "records_completed": final_stats.records_completed if final_stats else 0,
            "bases_processed": final_stats.bases_processed if final_stats else 0,
        }
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Streamed {payload['records_completed']} records "
                f"({payload['bases_processed']} bp) into {total_chunks} chunks "
                f"across {batches} batch(es) ({total_batch_bytes} bytes)."
            )
        return 0
    except GenomicsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
