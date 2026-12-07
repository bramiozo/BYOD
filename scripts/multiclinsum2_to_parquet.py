#!/usr/bin/env python3
"""Convert multilingual clinical document/summary folders to Parquet.

Expected input layout::

    <input-dir>/<LANGUAGE>/<DOC_ID>_<LANGUAGE>.txt
    <input-dir>/<LANGUAGE>/<DOC_ID>_<LANGUAGE>_sum.txt

Run with::

    python scripts/multiclinsum2_to_parquet.py <input-dir> <output.parquet>
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


logger = logging.getLogger(__name__)

SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("language", pa.string()),
        ("text", pa.string()),
        ("summary", pa.string()),
    ]
)


def write_parquet(input_dir: Path, output: Path, batch_size: int = 1_000) -> tuple[int, int]:
    """Write document/summary pairs in batches; return written and unmatched counts."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    text_files = [
        (text_path, language_dir.name)
        for language_dir in sorted(path for path in input_dir.iterdir() if path.is_dir())
        for text_path in sorted(language_dir.glob("*.txt"))
        if text_path.name.endswith(f"_{language_dir.name}.txt")
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    batch: list[dict[str, str]] = []
    written = 0
    unmatched = 0

    def write_batch() -> None:
        nonlocal writer, written
        if not batch:
            return
        table = pa.Table.from_pylist(batch, schema=SCHEMA)
        if writer is None:
            writer = pq.ParquetWriter(output, SCHEMA)
        writer.write_table(table)
        written += len(batch)
        batch.clear()

    logger.info(
        "Processing %d candidate text files from %s (batch size: %d)",
        len(text_files),
        input_dir,
        batch_size,
    )

    try:
        for text_path, language in tqdm(text_files, desc="Converting", unit="document"):
            summary_path = text_path.with_name(f"{text_path.stem}_sum.txt")
            if not summary_path.is_file():
                unmatched += 1
                tqdm.write(f"Skipping without summary: {text_path}")
                continue

            batch.append(
                {
                    "doc_id": text_path.name[: -len(f"_{language}.txt")],
                    "language": language,
                    "text": text_path.read_text(encoding="utf-8-sig"),
                    "summary": summary_path.read_text(encoding="utf-8-sig"),
                }
            )
            if len(batch) >= batch_size:
                write_batch()
        write_batch()
    finally:
        if writer is not None:
            writer.close()

    return written, unmatched


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Directory containing one subdirectory per language")
    parser.add_argument("output", type=Path, help="Destination .parquet file")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1_000,
        help="Number of document/summary pairs to buffer per write (default: 1000)",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    written, unmatched = write_parquet(args.input_dir, args.output, args.batch_size)
    if not written:
        parser.error(f"no complete document/summary pairs found in {args.input_dir}")

    print(f"Wrote {written} pairs to {args.output}")
    if unmatched:
        print(f"Skipped {unmatched} document(s) with no matching summary")


if __name__ == "__main__":
    main()
