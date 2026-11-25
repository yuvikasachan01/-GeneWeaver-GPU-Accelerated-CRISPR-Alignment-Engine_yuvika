# GENEWEAVER — GPU-Accelerated CRISPR Alignment Engine

> **Important scope note:** This is a research/educational prototype, not a clinical diagnostic system. Biological scoring and outputs must be validated against trusted reference data before any scientific or medical interpretation.

## Overview

GENEWEAVER parses FASTA DNA sequences, identifies candidate CRISPR off-target alignments, optionally accelerates supported workloads on NVIDIA GPUs via Numba CUDA, distributes independent chunks with Dask, and displays progress in a Textual terminal dashboard.

## Repository Structure

```text
geneweaver/
├── genomics/           # Member 1: FASTA ingestion, validation, normalization & chunking
├── data/               # Synthetic sample FASTA datasets
├── docs/               # Data-format & module hand-off specifications
├── tests/              # Unit and streaming pipeline tests (pytest)
├── requirements.txt    # Pinned core dependencies
└── README.md
```

## Member 1 Module (`genomics/`) — Bioinformatics & Data Pipeline

### Week 1 Deliverables
- **FASTA Parsing (`genomics/parser.py`)**: Uses `Bio.SeqIO` to parse single- and multi-record FASTA files with structural validation.
- **DNA Validation & Normalization (`genomics/validator.py`)**: Uppercases sequences, strips whitespace, enforces DNA alphabet rules, handles IUPAC ambiguous bases via configurable policies (`strict`, `allow_n`, `replace_ambiguous_with_n`, `allow_iupac`), and encodes sequences to NumPy `uint8` arrays (`A=0, C=1, G=2, T=3, N=4`).
- **Overlapping Chunk Generator (`genomics/chunker.py`)**: Splits normalized records into fixed-size overlapping windows (`chunk_size`, `overlap`) with exact genomic coordinate metadata (`start`, `end`, `chunk_index`) for downstream alignment.
- **Sample Data & Docs**: Synthetic FASTA fixtures in `data/` and hand-off schema in [docs/data_format.md](docs/data_format.md).

## Setup & Testing

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pytest -v
```
