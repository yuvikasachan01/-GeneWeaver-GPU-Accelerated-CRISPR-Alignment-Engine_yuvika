# GeneWeaver Data Format & Alignment Hand-Off Specification

This document defines the input expectations, validation rules, and output contracts produced by Member 1's `genomics` module for Member 2 (CPU baseline), Member 3 (CUDA kernels), and Member 4 (Dask orchestration & Textual UI).

## 1. Input Format (FASTA)

- Standard single-record or multi-record FASTA (`.fasta`, `.fa`, `.fna`), as well as gzip-compressed variants (`.fasta.gz`, `.fa.gz`, `.fna.gz`, detected automatically via gzip magic bytes).
- Each record must begin with a non-empty header (`>` followed by a non-blank sequence ID).
- Sequences may span multiple wrapped lines and contain leading/trailing or internal whitespace (normalized away).
- Empty files, files without valid `>` FASTA headers, or zero-length sequences raise `FastaFormatError` / `SequenceValidationError`.

## 2. DNA Alphabet & Ambiguous-Base Policy

Canonical DNA bases are `A`, `C`, `G`, `T`.
Supported IUPAC ambiguous DNA symbols are `N, R, Y, S, W, K, M, B, D, H, V`.

Four configurable `AmbiguousBasePolicy` modes are supported:

| Policy | Behavior |
|---|---|
| `strict` | Rejects any base outside `{A, C, G, T}`. |
| `allow_n` *(default)* | Allows `{A, C, G, T, N}`; rejects other IUPAC ambiguous codes. |
| `replace_ambiguous_with_n` | Normalizes all IUPAC ambiguous bases (`R, Y, S, W, K, M, B, D, H, V`) to `N`. |
| `allow_iupac` | Preserves all valid IUPAC DNA characters `{A, C, G, T, N, R, Y, S, W, K, M, B, D, H, V}`. |

Any character outside the IUPAC DNA alphabet (e.g., digits, `*`, `-`, `X`, or RNA `U` unless `convert_u_to_t=True`) raises `SequenceValidationError`.

## 3. Normalized Record Contract (`FastaRecord`)

| Field | Type | Description |
|---|---|---|
| `record_id` | `str` | Primary identifier from FASTA header. |
| `description` | `str` | Full FASTA header description. |
| `sequence` | `str` | Normalized uppercase DNA sequence. |
| `length` | `int` | Length of `sequence` in base pairs. |
| `ambiguous_count` | `int` | Count of non-`ACGT` bases in normalized sequence. |
| `ambiguous_ratio` | `float` | Fraction of ambiguous bases (`0.0` to `1.0`). |

## 4. Overlapping Chunk Contract (`SequenceChunk`)

Chunks are generated per record with step `stride = chunk_size - overlap` (`0 <= overlap < chunk_size`).

| Field | Type | Description |
|---|---|---|
| `record_id` | `str` | Source FASTA record ID. |
| `chunk_index` | `int` | Zero-based index within the source record. |
| `start` | `int` | Zero-based inclusive start coordinate on the source sequence. |
| `end` | `int` | Zero-based exclusive end coordinate (`end - start == length`). |
| `length` | `int` | Chunk length in base pairs. |
| `sequence` | `str` | Normalized uppercase DNA substring. |
| `ambiguous_count` | `int` | Number of non-`ACGT` bases inside this chunk. |

### Coordinate Mapping for Alignment Results

When Member 2 or Member 3 identifies a candidate hit at local offset `local_pos` inside a `SequenceChunk`:

```text
global_pos = chunk.start + local_pos
```

Overlap ensures candidate guide/PAM windows spanning a boundary (`overlap >= guide_length + pam_length - 1`, e.g. `overlap >= 22` for 20-nt spacer + 3-nt PAM) appear intact in at least one chunk. Deduplication downstream uses `(record_id, global_pos)`.

## 5. NumPy Encoding Contract (for CPU & CUDA Hand-Off)

`encode_sequence_to_numpy(sequence)` produces a contiguous `np.ndarray` of dtype `np.uint8`:

| Base | Encoded Value (`uint8`) |
|---|---|
| `A` | `0` |
| `C` | `1` |
| `G` | `2` |
| `T` | `3` |
| `N` / other IUPAC | `4` |

## 6. Streaming `ChunkBatch` Contract (Week 2)

For large FASTA files, `iter_chunk_batches(fasta_path, config)` yields `ChunkBatch` objects bounded by `max_batch_chunks` and `max_batch_bytes`:

| Field | Type / Shape | Description |
|---|---|---|
| `record_ids` | `tuple[str, ...]` | Source record ID for each row `i`. |
| `chunk_indices` | `np.ndarray` (`int64`, `(N,)`) | Zero-based chunk index within the source record. |
| `starts` | `np.ndarray` (`int64`, `(N,)`) | Zero-based inclusive start coordinate. |
| `ends` | `np.ndarray` (`int64`, `(N,)`) | Zero-based exclusive end coordinate. |
| `lengths` | `np.ndarray` (`int64`, `(N,)`) | Valid base count in row `i` before right-padding. |
| `ambiguous_counts` | `np.ndarray` (`int32`, `(N,)`) | Non-`ACGT` count within each chunk. |
| `encoded_sequences` | `np.ndarray` (`uint8`, `(N, W)`) | Contiguous C-order matrix padded on the right with `pad_value` (`4`). |

## 7. Progress Reporting Contract (`PipelineStats`)

`stream_fasta_chunks` and `iter_chunk_batches` accept an optional `on_progress(stats: PipelineStats)` callback reporting `bytes_read`, `total_bytes`, `records_completed`, `chunks_emitted`, `bases_processed`, and `progress_fraction`.

## 8. Dask Partitioning & CLI Preflight (`ChunkPartition`, `python -m genomics`)

- `plan_chunk_partitions(fasta_path, config, chunks_per_partition)` returns deterministic `ChunkPartition` descriptors (`partition_index`, `record_id`, `chunk_start_index`, `chunk_end_index`, `seq_start`, `seq_end`) in constant sequence memory so Member 4's Dask scheduler can assign independent slices to workers.
- `stream_record_chunks(fasta_path, record_ids, config)` streams chunks for a selected subset of records.
- `python -m genomics inspect <fasta_path>` and `python -m genomics chunk <fasta_path>` provide CLI preflight inspection and streaming verification.
