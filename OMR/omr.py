#!/usr/bin/env python3

import argparse
from pathlib import Path

import cv2
import numpy as np
import utils


W = 950
H = 1200


def load_answers(answers_path: str | Path, questions: int = 20) -> list[int]:
    """Read answer letters (A-E) from column index 2 of a TSV file."""
    path = Path(answers_path)
    records = path.read_text(encoding="utf-8").splitlines()
    answers_letters: list[int] = []

    for record in records:
        if not record.strip():
            continue
        parts = record.split("\t")
        if len(parts) <= 2:
            continue
        letter = parts[2].strip().upper()
        if len(letter) == 1 and "A" <= letter <= "E":
            answers_letters.append(ord(letter) - ord("A"))

    # Pad with -1 if the TSV has fewer answers than questions on the sheet
    while len(answers_letters) < questions:
        answers_letters.append(-1)

    return answers_letters


def grade_image(
    img: np.ndarray,
    exam_answers: list[int],
    questions: int = 20,
    choices: int = 5,
    output_path: str | Path | None = None,
    debug: bool = False,
) -> dict:
    """Grade a single BGR image array and optionally save the annotated JPG."""
    heightImg = 75 * questions
    widthImg = 100 * choices

    img = cv2.resize(img, (W, H))
    height, width, channels = img.shape
    if debug:
        print(f"Width: {width}, Height: {height}, Channels: {channels}")

    imgFinal = img.copy()
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
    imgCanny = cv2.Canny(imgBlur, 10, 70)
    if debug:
        cv2.imwrite("/tmp/canny.jpg", imgCanny)

    # Find contours
    contours, _ = cv2.findContours(imgCanny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if debug:
        imgContours = img.copy()
        cv2.drawContours(imgContours, contours, -1, (0, 255, 0), 10)
        cv2.imwrite("/tmp/countours.jpg", imgContours)

    rectCon = utils.rectContour(contours)
    if not rectCon:
        raise ValueError("No exam contour detected.")

    biggestPoints = utils.getCornerPoints(rectCon[0])
    if biggestPoints.size == 0:
        raise ValueError("Could not extract 4 corner points for exam contour.")

    biggestPoints = utils.reorder(biggestPoints)
    if debug:
        imgBigContour = img.copy()
        cv2.drawContours(imgBigContour, biggestPoints, -1, (0, 255, 0), 20)
        cv2.imwrite("/tmp/big_contour.jpg", imgBigContour)

    pts1 = np.float32(biggestPoints)
    pts2 = np.float32([[0, 0], [widthImg, 0], [0, heightImg], [widthImg, heightImg]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    imgWarpColored = cv2.warpPerspective(img, matrix, (widthImg, heightImg))
    if debug:
        cv2.imwrite("/tmp/warp.jpg", imgWarpColored)

    # Threshold and count non-zero pixels per bubble
    imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
    imgThresh = cv2.threshold(imgWarpGray, 170, 255, cv2.THRESH_BINARY_INV)[1]
    if debug:
        cv2.imwrite("/tmp/thresh.jpg", imgThresh)

    boxes = utils.splitBoxes(imgThresh, questions, choices)
    myPixelVal = np.zeros((questions, choices))
    countR = 0
    countC = 0
    for image in boxes:
        myPixelVal[countR][countC] = cv2.countNonZero(image)
        countC += 1
        if countC == choices:
            countC = 0
            countR += 1

    # Detect marked choices
    myIndex = []
    for x in range(questions):
        arr = myPixelVal[x]
        myIndexVal = np.where(arr == np.amax(arr))
        myIndex.append(int(myIndexVal[0][0]))

    if debug:
        print("ANSWERS", myIndex)
        print("CORRECT", exam_answers[:questions])

    # Grade against answer key
    grading = [
        1 if exam_answers[x] == myIndex[x] else 0
        for x in range(questions)
    ]
    n = len([x for x in exam_answers[:questions] if x != -1])
    score = (sum(grading) / n) * 100 if n > 0 else 0.0

    # Render overlays
    utils.showAnswers(imgWarpColored, myIndex, grading, exam_answers, questions, choices)
    utils.drawGrid(imgWarpColored, questions, choices)
    if debug:
        cv2.imwrite("/tmp/grid.jpg", imgWarpColored)

    imgRawDrawings = np.zeros_like(imgWarpColored)
    utils.showAnswers(imgRawDrawings, myIndex, grading, exam_answers, questions, choices)
    invMatrix = cv2.getPerspectiveTransform(pts2, pts1)
    imgRawFinal = cv2.warpPerspective(
        imgRawDrawings, invMatrix, (imgFinal.shape[1], imgFinal.shape[0])
    )
    if debug:
        cv2.imwrite("/tmp/raw.jpg", imgRawFinal)

    imgFinal = cv2.addWeighted(imgFinal, 1, imgRawFinal, 1, 0)
    cv2.putText(
        imgFinal,
        f"{score:.2f}%",
        (100, H - 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2,
    )

    if debug:
        cv2.imwrite("/tmp/final.jpg", imgFinal)

    if output_path is not None:
        cv2.imwrite(str(output_path), imgFinal)

    return {
        "score": score,
        "correct": sum(grading),
        "total": n,
        "user_answers": myIndex,
        "exam_answers": exam_answers[:questions],
        "grading": grading,
        "img_final": imgFinal,
    }


def grade_file(
    image_path: str | Path,
    answers_path: str | Path,
    questions: int = 20,
    choices: int = 5,
    output_path: str | Path | None = None,
    debug: bool = False,
) -> dict:
    """Load an image file and a TSV answer key, then grade the sheet."""
    img_path = Path(image_path)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    exam_answers = load_answers(answers_path, questions=questions)
    if output_path is None:
        output_path = img_path.parent / f"{img_path.stem}_graded.jpg"

    return grade_image(
        img=img,
        exam_answers=exam_answers,
        questions=questions,
        choices=choices,
        output_path=output_path,
        debug=debug,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Process the arguments.")
    parser.add_argument("--exam", "-e", type=str, help="The exam file", default="4.jpg")
    parser.add_argument("--answers", "-a", type=str, help="The answers file", default="dbs/answers/BE0B55.tsv")
    parser.add_argument("--questions", "-q", type=int, help="The number of questions", default=20)
    parser.add_argument("--size", "-s", type=int, help="The number of questions on answer sheet", default=20)
    parser.add_argument("--choices", "-c", type=int, help="The number of choices per question", default=5)
    parser.add_argument("--camfeed", "-f", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--debug", "-d", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    exam_answers = load_answers(args.answers, questions=args.questions)
    if args.debug:
        print(f"Letters: {exam_answers}")

    if args.camfeed:
        cap = cv2.VideoCapture(0)
        if args.debug:
            print(f"Resolution: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
            print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
        try:
            while True:
                ret, img = cap.read()
                if not ret:
                    print("Stream ended or failed to read frame.")
                    break
                try:
                    result = grade_image(
                        img,
                        exam_answers,
                        questions=args.questions,
                        choices=args.choices,
                        debug=args.debug,
                    )
                    print("SCORE  ", result["score"])
                    cv2.imshow("Result", result["img_final"])
                except Exception:
                    print("No exam")
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
    else:
        try:
            result = grade_file(
                image_path=args.exam,
                answers_path=args.answers,
                questions=args.questions,
                choices=args.choices,
                debug=args.debug,
            )
            print("SCORE  ", result["score"])
            display_w, display_h = int(W / 1.5), int(H / 1.5)
            disp = cv2.resize(result["img_final"], (display_w, display_h))
            cv2.imshow("Result", disp)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception as exc:
            print(f"No exam ({exc})")


if __name__ == "__main__":
    main()