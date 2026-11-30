#!/usr/bin/env python3
"""
Batch-grade a folder of individual JPG answer sheets using omr.py.

Example:
    python grade_folder.py \
        --exams-dir ./as \
        --answers-dir ./answers \
        --out-dir ./as_graded
"""

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from pyzbar.pyzbar import decode as decode_barcodes

import omr


IDX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}


def decode_exam_barcode(bgr_img: np.ndarray) -> str | None:
    """
    Decode the Code128 exam identifier from an answer sheet image.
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


def collect_exam_images(exams_dir: Path, extensions: tuple[str, ...]) -> list[Path]:
    """Return sorted exam image paths, ignoring previously generated *_graded files."""
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    images = [
        p
        for p in sorted(exams_dir.iterdir(), key=lambda x: x.name.lower())
        if p.is_file()
        and p.suffix.lower() in ext_set
        and not p.stem.lower().endswith("_graded")
    ]
    return images


def process_folder(
    exams_dir: Path,
    answers_dir: Path,
    out_dir: Path,
    questions: int = 20,
    choices: int = 5,
    extensions: tuple[str, ...] = (".jpg", ".jpeg"),
    debug: bool = False,
) -> None:
    if not exams_dir.is_dir():
        raise NotADirectoryError(f"Exams directory not found: {exams_dir}")
    if not answers_dir.is_dir():
        raise NotADirectoryError(f"Answers directory not found: {answers_dir}")

    graded_dir = out_dir / "graded"
    graded_dir.mkdir(parents=True, exist_ok=True)

    exam_files = collect_exam_images(exams_dir, extensions=extensions)
    print(f"Found {len(exam_files)} exam image(s) in {exams_dir}")

    summary_rows: list[dict] = []

    for img_path in exam_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[{img_path.name}] UNREADABLE_IMAGE")
            summary_rows.append({
                "file": img_path.name,
                "exam_code": "",
                "answer_file": "",
                "correct": "",
                "total": "",
                "score": "",
                "student_answers": "",
                "key_answers": "",
                "status": "UNREADABLE_IMAGE",
                "graded_image": "",
            })
            continue

        exam_code = decode_exam_barcode(bgr)
        if not exam_code:
            print(f"[{img_path.name}] BARCODE_NOT_FOUND")
            summary_rows.append({
                "file": img_path.name,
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
            print(f"[{img_path.name}] {exam_code} -> ANSWER_FILE_MISSING")
            summary_rows.append({
                "file": img_path.name,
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

        graded_jpg = graded_dir / f"{img_path.stem}_{exam_code}_graded.jpg"
        try:
            result = omr.grade_file(
                image_path=img_path,
                answers_path=answer_tsv,
                questions=questions,
                choices=choices,
                output_path=graded_jpg,
                debug=debug,
            )
            print(
                f"[{img_path.name}] {exam_code} ({answer_tsv.name}) -> "
                f"{result['correct']}/{result['total']} ({result['score']:.2f}%)"
            )
            summary_rows.append({
                "file": img_path.name,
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
            print(f"[{img_path.name}] {exam_code} -> ERROR: {exc}")
            summary_rows.append({
                "file": img_path.name,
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

    report_path = out_dir / f"{exams_dir.name}_grades.tsv"
    fieldnames = [
        "file",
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
        description="Batch-grade a folder of JPG answer sheets using omr.py."
    )
    parser.add_argument(
        "--exams-dir", "-e", type=Path, required=True,
        help="Directory containing individual JPG answer sheet images.",
    )
    parser.add_argument(
        "--answers-dir", "-a", type=Path, required=True,
        help="Directory containing TSV solution keys (e.g. Exam1.tsv or BE0B55.tsv).",
    )
    parser.add_argument(
        "--out-dir", "-o", type=Path, default=None,
        help="Output directory for graded JPGs and grades TSV (default: <exams-dir>_graded).",
    )
    parser.add_argument(
        "--questions", "-q", type=int, default=20,
        help="Number of questions (default: 20).",
    )
    parser.add_argument(
        "--choices", "-c", type=int, default=5,
        help="Choices per question (default: 5).",
    )
    parser.add_argument(
        "--ext", nargs="+", default=[".jpg", ".jpeg"],
        help="Image extensions to include (default: .jpg .jpeg; add .png if needed).",
    )
    parser.add_argument(
        "--debug", "-d", action=argparse.BooleanOptionalAction, default=False,
    )
    args = parser.parse_args()

    out_dir = args.out_dir or args.exams_dir.parent / f"{args.exams_dir.name}_graded"
    process_folder(
        exams_dir=args.exams_dir,
        answers_dir=args.answers_dir,
        out_dir=out_dir,
        questions=args.questions,
        choices=args.choices,
        extensions=tuple(args.ext),
        debug=args.debug,
    )


if __name__ == "__main__":
    main()