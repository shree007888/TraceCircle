#!/usr/bin/env python3
"""Evaluate OCR board-code recognition before and after preprocessing/matching improvements."""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import easyocr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ocr_pipeline as ocr


def load_labels(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "true_board_code"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path} must contain columns: {sorted(required)}")
        return [dict(row) for row in reader]


def _resolve_image(value: str, labels_path: Path) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    relative = candidate if candidate.suffix else Path(candidate).with_suffix(".jpg")
    for base in (ROOT, labels_path.parent, labels_path.parent.parent):
        attempt = base / relative
        if attempt.exists():
            return attempt
    return ROOT / relative


def legacy_preprocess(image: cv2.Mat) -> tuple[cv2.Mat, cv2.Mat]:
    height, width = image.shape[:2]
    scale = min(1.0, 1600 / max(height, width)) if max(height, width) else 1.0
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return image, clahe.apply(gray)


def legacy_identify(
    results: Iterable[Any],
    parts: Sequence[Mapping[str, Any]],
    board_db: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    text = " ".join(str(item[1]) for item in results if len(item) >= 3)
    cleaned = ocr.clean_text(text)
    match = re.search(r"MS\d{4}", cleaned)
    if match:
        code = match.group()[:2] + "-" + match.group()[2:]
        if code.upper() in board_db:
            return {
                "predicted_code": code,
                "matched": True,
                "confirmed": True,
                "score": 1.0,
                "method": "exact_code",
                "record": board_db[code.upper()],
                "ocr_text": text,
            }
        return {
            "predicted_code": code,
            "matched": False,
            "confirmed": False,
            "score": 0.0,
            "method": "code_not_found",
            "record": None,
            "ocr_text": text,
        }

    scored: list[tuple[float, Mapping[str, Any]]] = []
    for row in parts:
        name = str(row.get("name", ""))
        score = difflib.SequenceMatcher(None, cleaned, ocr.clean_text(name)).ratio()
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_row = scored[0] if scored else (0.0, {})
    return {
        "predicted_code": None,
        "matched": best_score >= 0.50,
        "confirmed": False,
        "score": best_score,
        "method": "part_name",
        "record": best_row or None,
        "ocr_text": text,
    }


def predict_new(
    image: cv2.Mat,
    reader: Any,
    params: Mapping[str, Any],
    parts: Sequence[Mapping[str, Any]],
    board_db: Mapping[str, Mapping[str, Any]],
    image_name: str,
    unmatched_path: Path,
) -> dict[str, Any]:
    result = ocr.run_ocr_advanced(image, reader, params)
    match = ocr.identify_motherboard(
        result["results"],
        parts,
        board_db,
        params,
        image_name=image_name,
        unmatched_path=unmatched_path,
    )
    moderate = float(params.get("matching", {}).get("moderate_threshold", 0.50)) * 100.0
    board_candidates = match.get("board_candidates") or []
    predicted = None
    if board_candidates:
        best = board_candidates[0]
        if float(best.get("score", 0.0)) >= moderate:
            predicted = best["board_code"]
    if match.get("matched") and match.get("code") in board_db:
        predicted = match["code"]
    best_score = float(board_candidates[0].get("score", 0.0)) if board_candidates else 0.0
    return {
        "predicted_code": predicted,
        "matched": bool(predicted and predicted.upper() in board_db),
        "confirmed": bool(match.get("confirmed") and predicted),
        "score": best_score / 100.0 if best_score else 0.0,
        "method": match.get("method", "none"),
        "record": match.get("record"),
        "ocr_text": result.get("text", ""),
        "candidates": match.get("candidates", []),
        "status": match.get("status", ""),
    }


def predict_legacy(
    image: cv2.Mat,
    reader: Any,
    parts: Sequence[Mapping[str, Any]],
    board_db: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    full, enhanced = legacy_preprocess(image)
    full_results = reader.readtext(full, detail=1, paragraph=False)
    enhanced_results = reader.readtext(enhanced, detail=1, paragraph=False)
    results = list(full_results) + list(enhanced_results)
    prediction = legacy_identify(results, parts, board_db)
    prediction["ocr_text"] = prediction.get("ocr_text", "")
    return prediction


def _compact(value: str | None) -> str:
    return ocr.compact_code(value or "")


def compute_metrics(
    rows: Sequence[Mapping[str, Any]],
    board_db: Mapping[str, Mapping[str, Any]],
    moderate: float = 0.50,
) -> dict[str, Any]:
    labeled = [row for row in rows if row.get("label_status") == "labeled" and row.get("true_board_code")]
    db_codes = {_compact(code) for code in board_db}
    correct = 0
    unreadable = 0
    matched = 0
    for row in labeled:
        predicted = _compact(row.get("predicted_code"))
        true = _compact(row.get("true_board_code"))
        is_correct = bool(predicted and predicted == true)
        is_unreadable = not bool(row.get("predicted_code")) or float(row.get("score", 0.0)) < moderate
        is_matched = bool(row.get("predicted_code")) and _compact(row["predicted_code"]) in db_codes
        correct += int(is_correct)
        unreadable += int(is_unreadable)
        matched += int(is_matched)
    total = len(labeled)
    return {
        "evaluated": total,
        "correct": correct,
        "unreadable": unreadable,
        "matched_in_db": matched,
        "top1_accuracy": correct / total if total else None,
        "unreadable_share": unreadable / total if total else None,
        "matched_in_db_share": matched / total if total else None,
    }


def failure_reason(row: Mapping[str, Any], board_db: Mapping[str, Mapping[str, Any]]) -> str:
    if row.get("label_status") != "labeled" or not row.get("true_board_code"):
        return "unlabeled"
    if not row.get("predicted_code"):
        return "unreadable"
    if _compact(row["predicted_code"]) not in {_compact(code) for code in board_db}:
        return "not_in_database"
    if _compact(row["predicted_code"]) != _compact(row["true_board_code"]):
        return "wrong_board_code"
    return ""


def _row_output(
    row: Mapping[str, Any],
    board_db: Mapping[str, Mapping[str, Any]],
    moderate: float = 0.50,
) -> dict[str, Any]:
    return {
        "image": row.get("image", ""),
        "label_status": row.get("label_status", ""),
        "true_board_code": row.get("true_board_code", ""),
        "predicted_code": row.get("predicted_code") or "",
        "predicted_confidence": round(float(row.get("score", 0.0) or 0.0), 6),
        "confirmed": bool(row.get("confirmed")),
        "matched_in_db": bool(row.get("predicted_code")) and _compact(row["predicted_code"]) in {
            _compact(code) for code in board_db
        },
        "unreadable": not bool(row.get("predicted_code")) or float(row.get("score", 0.0)) < moderate,
        "failure_reason": failure_reason(row, board_db),
        "method": row.get("method", ""),
        "ocr_text": row.get("ocr_text", ""),
        "status": row.get("status", ""),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default=ROOT / "eval/ocr_labels.csv")
    parser.add_argument("--failures", default=ROOT / "eval/ocr_failures.csv")
    parser.add_argument("--unlabeled-out", default=ROOT / "eval/ocr_unlabeled.csv")
    parser.add_argument("--report-json", default=ROOT / "eval/ocr_report.json")
    parser.add_argument("--report-md", default=ROOT / "eval/ocr_report.md")
    parser.add_argument("--unmatched", default=ROOT / "unmatched_boards.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-legacy", action="store_true", help="Skip the before/after legacy predictor")
    args = parser.parse_args(argv)

    labels_path = Path(args.labels)
    labels = load_labels(labels_path)
    if args.limit is not None:
        labels = labels[: args.limit]

    params = ocr.default_parameters()
    reader = easyocr.Reader(["en"], gpu=False)
    parts = ocr.load_parts()
    board_db = ocr.load_board_db()
    unmatched_path = Path(args.unmatched)

    new_rows: list[dict[str, Any]] = []
    legacy_rows: list[dict[str, Any]] = []
    for label in labels:
        image_path = _resolve_image(label.get("image", ""), labels_path)
        base = {
            "image": label.get("image", ""),
            "label_status": label.get("label_status", "labeled" if label.get("true_board_code") else "unlabeled"),
            "true_board_code": label.get("true_board_code", ""),
        }
        if not image_path.exists():
            new_rows.append({**base, "predicted_code": None, "score": 0.0, "confirmed": False,
                             "method": "unreadable_image", "ocr_text": "", "status": "Image not found"})
            legacy_rows.append({**base, "predicted_code": None, "score": 0.0, "confirmed": False,
                               "method": "unreadable_image", "ocr_text": "", "status": "Image not found"})
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            new_rows.append({**base, "predicted_code": None, "score": 0.0, "confirmed": False,
                             "method": "unreadable_image", "ocr_text": "", "status": "Could not decode image"})
            legacy_rows.append({**base, "predicted_code": None, "score": 0.0, "confirmed": False,
                               "method": "unreadable_image", "ocr_text": "", "status": "Could not decode image"})
            continue
        new_prediction = predict_new(
            image, reader, params, parts, board_db, label.get("image", ""), unmatched_path
        )
        new_rows.append({**base, **new_prediction})
        if args.no_legacy:
            legacy_rows.append({**base, "predicted_code": None, "score": 0.0, "confirmed": False,
                               "method": "skipped", "ocr_text": "", "status": "Legacy skipped"})
        else:
            legacy_rows.append({**base, **predict_legacy(image, reader, parts, board_db)})

    new_metrics = compute_metrics(new_rows, board_db, float(params.get("matching", {}).get("moderate_threshold", 0.50)))
    legacy_metrics = (
        compute_metrics(
            legacy_rows,
            board_db,
            float(params.get("matching", {}).get("moderate_threshold", 0.50)),
        )
        if not args.no_legacy
        else None
    )
    new_outputs = [_row_output(row, board_db, float(params.get("matching", {}).get("moderate_threshold", 0.50))) for row in new_rows]
    failures = [row for row in new_outputs if row["failure_reason"] not in {"", "unlabeled"}]
    unlabeled = [row for row in new_outputs if row["label_status"] != "labeled" or not row.get("true_board_code")]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "labels_file": str(labels_path),
        "labeled_count": sum(1 for row in new_rows if row.get("label_status") == "labeled" and row.get("true_board_code")),
        "unlabeled_count": sum(1 for row in new_rows if not (row.get("label_status") == "labeled" and row.get("true_board_code"))),
        "before": legacy_metrics,
        "after": new_metrics,
        "failures": failures,
        "unlabeled": unlabeled,
        "notes": [
            "Before uses the original full+CLAHE OCR, MS\\d{4} regex, and difflib part-name matching.",
            "After uses multi-variant preprocessing, auto-rotation/tiles fallback, regex candidates, and RapidFuzz board matching.",
            "Unlabeled rows are excluded from accuracy and shown separately.",
            "If labeled_count is 0, accuracy metrics are null (Not available), not zero.",
        ],
    }

    _write_csv(
        Path(args.failures),
        failures,
        ("image", "label_status", "true_board_code", "predicted_code", "predicted_confidence",
         "confirmed", "matched_in_db", "unreadable", "failure_reason", "method", "ocr_text", "status"),
    )
    _write_csv(
        Path(args.unlabeled_out),
        unlabeled,
        ("image", "label_status", "true_board_code", "predicted_code", "predicted_confidence",
         "confirmed", "matched_in_db", "unreadable", "failure_reason", "method", "ocr_text", "status"),
    )
    Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.report_json).open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    def fmt(value: float | None) -> str:
        return "Not available" if value is None else f"{value:.3f}"

    md_lines = [
        "# OCR evaluation",
        "",
        f"Generated: {report['generated_at']}",
        f"Labels: `{labels_path}`",
        f"Labeled images: {report['labeled_count']}; unlabeled images: {report['unlabeled_count']}",
        "",
        "| Predictor | Top-1 accuracy | Unreadable share | Matched in DB |",
        "|---|---:|---:|---:|",
        f"| Before (legacy) | {fmt(legacy_metrics['top1_accuracy'] if legacy_metrics else None)} | "
        f"{fmt(legacy_metrics['unreadable_share'] if legacy_metrics else None)} | "
        f"{fmt(legacy_metrics['matched_in_db_share'] if legacy_metrics else None)} |",
        f"| After (new pipeline) | {fmt(new_metrics['top1_accuracy'])} | "
        f"{fmt(new_metrics['unreadable_share'])} | {fmt(new_metrics['matched_in_db_share'])} |",
        "",
        "Before/after use the same labeled images. Unlabeled images are excluded from accuracy.",
        "If there are no labeled images, the metrics are Not available (not zero).",
        "",
        f"Failures written to `{args.failures}` ({len(failures)}).",
        f"Unlabeled rows written to `{args.unlabeled_out}` ({len(unlabeled)}).",
        "",
    ]
    if failures:
        md_lines.extend(["## Failures", "", "| Image | True | Predicted | Reason | OCR text |", "|---|---|---|---|---|"])
        for row in failures:
            ocr_text = str(row.get("ocr_text", "")).replace("|", "\\|").replace("\n", " ")[:300]
            md_lines.append(
                f"| {row['image']} | {row['true_board_code']} | {row['predicted_code'] or 'None'} | "
                f"{row['failure_reason']} | {ocr_text} |"
            )
    Path(args.report_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Labeled: {report['labeled_count']}; unlabeled: {report['unlabeled_count']}")
    if legacy_metrics:
        print(
            "Before: top1={}, unreadable={}, matched_in_db={}".format(
                fmt(legacy_metrics["top1_accuracy"]),
                fmt(legacy_metrics["unreadable_share"]),
                fmt(legacy_metrics["matched_in_db_share"]),
            )
        )
    print(
        "After:  top1={}, unreadable={}, matched_in_db={}".format(
            fmt(new_metrics["top1_accuracy"]),
            fmt(new_metrics["unreadable_share"]),
            fmt(new_metrics["matched_in_db_share"]),
        )
    )
    print(f"Failures: {len(failures)} -> {args.failures}")
    print(f"Unlabeled: {len(unlabeled)} -> {args.unlabeled_out}")
    print(f"Report: {args.report_json} / {args.report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
