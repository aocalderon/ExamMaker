#!/usr/bin/env python3
"""
Convert a multi-page PDF of scanned answer sheets to JPG images, decode each
sheet's Code128 barcode, match the corresponding ExamXX.tsv file, and grade
every page using omr.py.
"""

import argparse
import csv
import re
from pathlib import Path

import cv2
import fitz  # PyMuPDF: pip install pymupdf
import numpy as np
from pyzbar.pyzbar import decode as decode_barcodes

import omr

IDX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}


def render_page_to_bgr(page: fitz.Page, dpi: int = 300) -> np.ndarray:
    """Rasterize a PDF page into an OpenCV BGR array."""
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, 3
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def decode_exam_barcode(bgr_img: np.ndarray) -> str | None:
    """
    Decode the Code128 exam identifier from the page image.
    Strips leading/trailing whitespace (e.g. ' ML-2630-01' -> 'ML-2630-01').
    """
    h = bgr_img.shape[0]
    bottom_crop = bgr_img[int(h * 0.70) :, :]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    gray_crop = cv2.cvtColor(bottom_crop, cv2.COLOR_BGR2GRAY)
    _, otsu_crop = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    for candidate in (bgr_img, gray, otsu, bottom_crop, otsu_crop):
        barcodes = decode_barcodes(candidate)
        if barcodes:
            text = barcodes[0].data.decode("utf-8", errors="ignore").strip()
            if text:
                return text
    return None


def find_answer_tsv(answers_dir: Path, exam_code: str) -> Path | None:
    """
    Map a decoded barcode to its TSV key in `answers_dir`.
    Supports:
      - Exact match:       ML-2630-01.tsv or BE0B55.tsv
      - Unpadded numeric:  ML-2630-01 -> Exam1.tsv
      - Zero-padded:       ML-2630-01 -> Exam01.tsv
    """
    stems = [exam_code]
    match = re.search(r"(\d+)$", exam_code)
    if match:
        raw_num = match.group(1)
        stems.extend([f"Exam{int(raw_num)}", f"Exam{raw_num}"])

    for stem in stems:
        candidate = answers_dir / f"{stem}.tsv"
        if candidate.is_file():
            return candidate

    # Case-insensitive fallback
    targets = {s.lower() for s in stems}
    for path in answers_dir.glob("*.tsv"):
        if path.stem.lower() in targets:
            return path

    return None


def fmt_answers(indices: list[int]) -> str:
    return "".join(IDX_TO_LETTER.get(i, "-") for i in indices)


def process_pdf(
    pdf_path: Path,
    answers_dir: Path,
    out_dir: Path,
    questions: int = 20,
    choices: int = 5,
    dpi: int = 300,
    debug: bool = False,
) -> None:
    pages_dir = out_dir / "pages"
    graded_dir = out_dir / "graded"
    pages_dir.mkdir(parents=True, exist_ok=True)
    graded_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []

    with fitz.open(pdf_path) as doc:
        print(f"Processing {pdf_path.name} ({len(doc)} pages)...")

        for page_idx, page in enumerate(doc, start=1):
            bgr = render_page_to_bgr(page, dpi=dpi)
            page_jpg = pages_dir / f"page_{page_idx:02d}.jpg"
            cv2.imwrite(str(page_jpg), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

            exam_code = decode_exam_barcode(bgr)
            if not exam_code:
                print(f"[Page {page_idx:02d}] BARCODE_NOT_FOUND")
                summary_rows.append({
                    "page": page_idx,
                    "exam_code": "",
                    "answer_file": "",
                    "correct": "",
                    "total": "",
                    "score": "",
                    "student_answers": "",
                    "key_answers": "",
                    "status": "BARCODE_NOT_FOUND",
                    "graded_image": "",
                })
                continue

            answer_tsv = find_answer_tsv(answers_dir, exam_code)
            if not answer_tsv:
                print(f"[Page {page_idx:02d}] {exam_code} -> ANSWER_FILE_MISSING")
                summary_rows.append({
                    "page": page_idx,
                    "exam_code": exam_code,
                    "answer_file": "",
                    "correct": "",
                    "total": "",
                    "score": "",
                    "student_answers": "",
                    "key_answers": "",
                    "status": "ANSWER_FILE_MISSING",
                    "graded_image": "",
                })
                continue

            graded_jpg = graded_dir / f"page_{page_idx:02d}_{exam_code}_graded.jpg"
            try:
                result = omr.grade_file(
                    image_path=page_jpg,
                    answers_path=answer_tsv,
                    questions=questions,
                    choices=choices,
                    output_path=graded_jpg,
                    debug=debug,
                )
                print(
                    f"[Page {page_idx:02d}] {exam_code} ({answer_tsv.name}) -> "
                    f"{result['correct']}/{result['total']} ({result['score']:.2f}%)"
                )
                summary_rows.append({
                    "page": page_idx,
                    "exam_code": exam_code,
                    "answer_file": answer_tsv.name,
                    "correct": result["correct"],
                    "total": result["total"],
                    "score": f"{result['score']:.2f}",
                    "student_answers": fmt_answers(result["user_answers"]),
                    "key_answers": fmt_answers(result["exam_answers"]),
                    "status": "OK",
                    "graded_image": graded_jpg.name,
                })
            except Exception as exc:
                print(f"[Page {page_idx:02d}] {exam_code} -> ERROR: {exc}")
                summary_rows.append({
                    "page": page_idx,
                    "exam_code": exam_code,
                    "answer_file": answer_tsv.name,
                    "correct": "",
                    "total": "",
                    "score": "",
                    "student_answers": "",
                    "key_answers": "",
                    "status": f"ERROR: {exc}",
                    "graded_image": "",
                })

    report_path = out_dir / f"{pdf_path.stem}_grades.tsv"
    fieldnames = [
        "page",
        "exam_code",
        "answer_file",
        "correct",
        "total",
        "score",
        "student_answers",
        "key_answers",
        "status",
        "graded_image",
    ]
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nFinished. Grades saved to: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-grade a multi-page PDF of answer sheets using omr.py."
    )
    parser.add_argument("--pdf", "-p", type=Path, required=True, help="Input PDF containing answer sheets.")
    parser.add_argument("--answers-dir", "-a", type=Path, required=True, help="Directory with ExamXX.tsv answer keys.")
    parser.add_argument("--out-dir", "-o", type=Path, default=None, help="Output directory (default: <pdf_stem>_graded).")
    parser.add_argument("--questions", "-q", type=int, default=20, help="Number of questions (default: 20).")
    parser.add_argument("--choices", "-c", type=int, default=5, help="Choices per question (default: 5).")
    parser.add_argument("--dpi", type=int, default=300, help="PDF render DPI (default: 300).")
    parser.add_argument("--debug", "-d", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"{args.pdf.stem}_graded")
    process_pdf(
        pdf_path=args.pdf,
        answers_dir=args.answers_dir,
        out_dir=out_dir,
        questions=args.questions,
        choices=args.choices,
        dpi=args.dpi,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()