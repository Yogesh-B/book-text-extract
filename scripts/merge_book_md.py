#!/usr/bin/env python3
"""Merge per-page markdown files into a single markdown file per book.

Original per-page markdown files are preserved.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

PAGE_RE = re.compile(r"^page_(\d+)\.md$")


def extract_page_number(path: Path) -> int:
    """Extract numeric page number from a filename like page_0001.md."""
    match = PAGE_RE.match(path.name)
    if match:
        return int(match.group(1))
    return 0


def merge_book(book_dir: Path, output_path: Path) -> int:
    """Merge all page_*.md files in book_dir/raw/markdown into output_path.

    Returns the number of pages merged.
    """
    md_dir = book_dir / "raw" / "markdown"
    if not md_dir.is_dir():
        return 0

    page_files = sorted(
        (p for p in md_dir.iterdir() if p.is_file() and PAGE_RE.match(p.name)),
        key=extract_page_number,
    )
    if not page_files:
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []
    for page_file in page_files:
        page_num = extract_page_number(page_file)
        content = page_file.read_text(encoding="utf-8").strip()
        sections.append(
            f"-----\npage {page_num}\n\n{content}\n\npage {page_num}\n-----"
        )

    output_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return len(page_files)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge per-page markdown files into one markdown file per book."
    )
    parser.add_argument(
        "--ocr-dir",
        type=Path,
        default=Path("data/ocr_output"),
        help="Root directory containing book OCR output folders (default: data/ocr_output).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/merged_md"),
        help="Directory to write merged book markdown files (default: data/merged_md).",
    )
    parser.add_argument(
        "--book",
        type=str,
        default=None,
        help="Optional single book slug to merge instead of all books.",
    )
    args = parser.parse_args()

    if args.book:
        book_dirs = [args.ocr_dir / args.book]
    else:
        book_dirs = sorted(p for p in args.ocr_dir.iterdir() if p.is_dir())

    merged_books = 0
    total_pages = 0
    for book_dir in book_dirs:
        if not book_dir.is_dir():
            print(f"Skipping missing directory: {book_dir}")
            continue
        out_file = args.output_dir / f"{book_dir.name}.md"
        count = merge_book(book_dir, out_file)
        if count > 0:
            merged_books += 1
            total_pages += count

    print(f"Merged {merged_books} books ({total_pages} pages total) into {args.output_dir}")


if __name__ == "__main__":
    main()
