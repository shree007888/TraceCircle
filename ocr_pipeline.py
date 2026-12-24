"""OCR preprocessing, board-code extraction, and database matching."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import yaml
from rapidfuzz import fuzz, process

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BOARD_DB = BASE_DIR / "motherboard_database.csv"
DEFAULT_PARTS_CSV = BASE_DIR / "motherboard_parts.csv"
DEFAULT_UNMATCHED_CSV = BASE_DIR / "unmatched_boards.csv"
DEFAULT_ASSUMPTIONS = BASE_DIR / "assumptions.yaml"

CODE_PATTERNS = (
    ("ms_code", re.compile(r"\bMS[\s\-]?(\d{4})\b", re.IGNORECASE)),
    ("prefixed_code", re.compile(r"\b(?:M[DS]|MB|MBD)[\s\-]?(\d{4,6})\b", re.IGNORECASE)),
    ("alnum_code", re.compile(r"\b([A-Z]{2,4}[\s\-]?\d{4,6})\b", re.IGNORECASE)),
    ("generic_digits", re.compile(r"\b(\d{4})\b")),
)

UNMATCHED_FIELDS = (
    "timestamp",
    "image_name",
    "ocr_text",
    "detected_code",
    "best_candidate",
    "board_score",
    "matched",
    "status",
    "candidates",
)


def clean_text(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def compact_code(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def _as_results(results: Iterable[Any]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for item in results or []:
        if isinstance(item, Mapping):
            converted.append(
                {
                    "bbox": item.get("bbox"),
                    "text": str(item.get("text", "")),
                    "confidence": float(item.get("confidence", 0.0) or 0.0),
                    "variant": item.get("variant", "ocr"),
                }
            )
        elif isinstance(item, (tuple, list)) and len(item) >= 3:
            converted.append(
                {
                    "bbox": item[0],
                    "text": str(item[1]),
                    "confidence": float(item[2] or 0.0),
                    "variant": "ocr",
                }
            )
    return converted


def _rotate(image: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _resize_for_ocr(image: np.ndarray, max_dimension: int, upscale_small: bool) -> np.ndarray:
    height, width = image.shape[:2]
    longest = max(height, width)
    scale = min(1.0, max_dimension / longest) if longest else 1.0
    if scale < 1.0:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    if upscale_small and min(image.shape[:2]) < 800:
        image = cv2.resize(
            image,
            None,
            fx=2.0,
            fy=2.0,
            interpolation=cv2.INTER_CUBIC,
        )
    return image


def preprocess_variants(image: np.ndarray, params: Mapping[str, Any]) -> list[tuple[str, np.ndarray]]:
    ocr_params = params.get("ocr", {})
    max_dimension = int(ocr_params.get("max_dimension", 1600))
    original_min_dimension = min(image.shape[:2]) if image.ndim == 3 else min(image.shape[:2])
    work = _resize_for_ocr(image, max_dimension, upscale_small=False)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    variants: list[tuple[str, np.ndarray]] = [("gray", gray), ("clahe", clahe.apply(gray))]
    if original_min_dimension < 800:
        upscaled = cv2.resize(
            gray,
            None,
            fx=2.0,
            fy=2.0,
            interpolation=cv2.INTER_CUBIC,
        )
        variants.append(("upscaled_clahe", clahe.apply(upscaled)))
    return variants


def _ocr_image(reader: Any, image: np.ndarray, min_confidence: float = 0.0) -> list[dict[str, Any]]:
    try:
        raw = reader.readtext(image, detail=1, paragraph=False)
    except Exception:
        return []
    results: list[dict[str, Any]] = []
    for item in raw or []:
        try:
            bbox, text, confidence = item[0], str(item[1]), float(item[2])
        except (TypeError, ValueError, IndexError):
            continue
        if confidence >= min_confidence:
            results.append({"bbox": bbox, "text": text, "confidence": confidence, "variant": "ocr"})
    return results


def _make_tiles(image: np.ndarray, overlap: float = 0.20) -> list[np.ndarray]:
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        return [image]
    tile_height = max(2, int(height * 0.70))
    tile_width = max(2, int(width * 0.70))
    step_y = max(1, int(height * 0.50))
    step_x = max(1, int(width * 0.50))
    tiles: list[np.ndarray] = []
    seen: set[tuple[int, int]] = set()
    y = 0
    while y < height:
        x = 0
        while x < width:
            if (y, x) not in seen:
                tile = image[y : min(height, y + tile_height), x : min(width, x + tile_width)]
                if tile.size:
                    tiles.append(tile)
                    seen.add((y, x))
            x += step_x
        y += step_y
    if not tiles:
        tiles = [image]
    return tiles


def _extract_codes(text: str) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(raw: str, code: str, source: str, confidence: float = 1.0) -> None:
        compact = compact_code(code)
        if not compact:
            return
        key = f"{source}:{compact}"
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "raw": raw,
                "code": code,
                "compact": compact,
                "source": source,
                "confidence": confidence,
            }
        )

    for source, pattern in CODE_PATTERNS:
        for match in pattern.finditer(text or ""):
            raw = match.group(0)
            value = match.group(1) if match.groups() else raw
            code = f"MS-{value}" if source == "ms_code" else value
            add(raw, code, source)

    cleaned = clean_text(text)
    for match in re.finditer(r"MS(\d{4})", cleaned):
        add(match.group(0), f"MS-{match.group(1)}", "cleaned_ms_code")
    for match in re.finditer(r"\b(\d{4})\b", cleaned):
        add(match.group(1), match.group(1), "cleaned_generic_digits")

    unique: list[dict[str, Any]] = []
    by_compact: dict[str, dict[str, Any]] = {}
    preferred_prefixes = ("ms_code", "cleaned_ms_code")
    for candidate in candidates:
        previous = by_compact.get(candidate["compact"])
        if previous is None:
            by_compact[candidate["compact"]] = candidate
        elif candidate["source"].startswith(preferred_prefixes) and not previous["source"].startswith(preferred_prefixes):
            by_compact[candidate["compact"]] = candidate
    return list(by_compact.values())


def load_board_db(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load board records from CSV or JSON, keyed by upper-case board code."""
    source = Path(path) if path is not None else DEFAULT_BOARD_DB
    if source.is_dir():
        csv_candidate = source / "motherboard_database.csv"
        json_candidate = source / "motherboard_database.json"
        source = json_candidate if json_candidate.exists() else csv_candidate
    if not source.exists():
        return {}

    rows: list[dict[str, Any]] = []
    if source.suffix.lower() == ".json":
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            rows = payload.get("boards", payload.get("data", []))
        elif isinstance(payload, list):
            rows = payload
    else:
        with source.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

    records: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        code = str(row.get("board_code") or row.get("code") or "").strip().upper()
        if not code:
            continue
        record = dict(row)
        record["board_code"] = code
        record["record_type"] = "board"
        price = row.get("price_usd", row.get("price", row.get("market_price_usd")))
        try:
            price_value = float(price) if price not in (None, "") else None
        except (TypeError, ValueError):
            price_value = None
        record["price_usd"] = price_value
        record["price"] = price_value
        name = row.get("name") or row.get("possible_models")
        if not name:
            manufacturer = row.get("manufacturer")
            name = f"{manufacturer} {code}".strip() if manufacturer else code
        record["name"] = name
        records[code] = record
    return records


def load_parts(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load motherboard part records from CSV or JSON.

    Pass a directory to prefer ``motherboard_parts.json`` and fall back to
    ``motherboard_parts.csv``. The JSON form is a list of objects with the same
    fields as the CSV (name, price, socket, form_factor, max_memory,
    memory_slots, color).
    """
    source = Path(path) if path is not None else DEFAULT_PARTS_CSV
    if source.is_dir():
        json_candidate = source / "motherboard_parts.json"
        csv_candidate = source / "motherboard_parts.csv"
        source = json_candidate if json_candidate.exists() else csv_candidate
    if not source.exists():
        return []

    rows: list[dict[str, Any]] = []
    if source.suffix.lower() == ".json":
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        rows = payload.get("parts", payload.get("data", [])) if isinstance(payload, dict) else payload
    else:
        with source.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

    records: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        record = dict(row)
        record["record_type"] = "part"
        records.append(record)
    return records


def _board_choices(board_db: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for code, record in board_db.items():
        choices.append((compact_code(code), f"code:{code}"))
        digits = re.sub(r"\D", "", code)
        if digits:
            choices.append((digits, f"digits:{code}"))
        name = str(record.get("name") or record.get("possible_models") or "")
        if name:
            choices.append((clean_text(name), f"name:{code}"))
    return choices


def match_boards(
    candidates: Sequence[Mapping[str, Any]],
    board_db: Mapping[str, Mapping[str, Any]],
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not candidates or not board_db:
        return []
    choices = _board_choices(board_db)
    choice_strings = [choice for choice, _ in choices]
    choice_meta = [meta for _, meta in choices]
    matches: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        text = candidate.get("compact") or clean_text(candidate.get("code", ""))
        if not text:
            continue
        picks = process.extract(
            text,
            choice_strings,
            scorer=fuzz.WRatio,
            limit=10,
        )
        for _chosen, score, index in picks:
            if index is None or index >= len(choice_meta):
                continue
            meta = choice_meta[index]
            if not isinstance(meta, str) or ":" not in meta:
                continue
            kind, board_code = meta.split(":", 1)
            board_code = board_code.upper()
            record = board_db.get(board_code)
            if record is None:
                continue
            previous = matches.get(board_code)
            if previous is None or score > previous["score"]:
                matches[board_code] = {
                    "board_code": board_code,
                    "score": float(score),
                    "confidence": float(score) / 100.0,
                    "match_type": kind,
                    "candidate": dict(candidate),
                    "record": record,
                }
    return sorted(matches.values(), key=lambda item: item["score"], reverse=True)


def match_parts(
    text: str,
    parts: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not text or not parts:
        return []
    names = [str(row.get("name", "")) for row in parts]
    if not any(names):
        return []
    picks = process.extract(
        clean_text(text),
        names,
        scorer=fuzz.WRatio,
        limit=5,
    )
    matches: list[dict[str, Any]] = []
    for chosen, score, index in picks:
        if index is None or index >= len(parts):
            continue
        record = dict(parts[index])
        record["record_type"] = "part"
        matches.append(
            {
                "name": record.get("name", ""),
                "score": float(score),
                "confidence": float(score) / 100.0,
                "record": record,
                "record_type": "part",
            }
        )
    return matches


def identify_motherboard(
    ocr_results: Iterable[Any],
    parts: Sequence[Mapping[str, Any]],
    board_db: Mapping[str, Mapping[str, Any]],
    params: Mapping[str, Any],
    image_name: str = "",
    unmatched_path: str | Path | None = None,
) -> dict[str, Any]:
    results = _as_results(ocr_results)
    text = " ".join(str(item.get("text", "")) for item in results)
    candidates = _extract_codes(text)
    board_matches = match_boards(candidates, board_db, params)
    part_matches = match_parts(text, parts, params)

    strong = float(params.get("matching", {}).get("strong_threshold", 0.72))
    moderate = float(params.get("matching", {}).get("moderate_threshold", 0.50))

    best_board = board_matches[0] if board_matches else None
    strong_threshold = strong * 100.0
    confirmed = bool(
        best_board
        and (
            best_board["score"] >= strong_threshold
            or (best_board["match_type"] in {"code", "digits"} and best_board["score"] >= 95.0)
        )
    )
    matched = bool(best_board and best_board["score"] >= moderate * 100.0)

    if confirmed:
        record = best_board["record"]
        code = best_board["board_code"]
        if best_board["score"] >= 95.0:
            confidence = "High"
            method = "exact_code"
            status = f"Exact board code match: {code}"
        else:
            confidence = "Strong"
            method = "fuzzy_board"
            status = f"Strong board match: {code} ({best_board['score']:.1f} fuzzy score)"
    elif matched:
        record = best_board["record"]
        code = best_board["board_code"]
        confidence = "Moderate"
        method = "fuzzy_board"
        status = f"Moderate board candidate: {code} ({best_board['score']:.1f} fuzzy score)"
    else:
        record = None
        code = candidates[0]["code"] if candidates else None
        confidence = "None"
        method = "none"
        if part_matches:
            status = (
                "No board match; OCR text best-matches a part name, which is not a board market price. "
                "Reuse value is Not estimated."
            )
        elif candidates:
            status = "Board code candidate detected but not found in the board database."
        else:
            status = "No reliable board match and no board-code candidate."

    candidate_rows: list[dict[str, Any]] = []
    for match in board_matches[:3]:
        candidate_rows.append(
            {
                "type": "board",
                "name": match["record"].get("name") or match["board_code"],
                "board_code": match["board_code"],
                "score": match["score"],
                "confidence": match["confidence"],
                "record": match["record"],
                "price_usd": match["record"].get("price_usd"),
            }
        )
    for match in part_matches[:3]:
        candidate_rows.append(
            {
                "type": "part",
                "name": match["name"],
                "score": match["score"],
                "confidence": match["confidence"],
                "record": match["record"],
                "price_usd": match["record"].get("price"),
            }
        )

    result = {
        "matched": matched,
        "confirmed": confirmed,
        "code": code,
        "record": record,
        "record_type": "board" if record is not None else None,
        "confidence": confidence,
        "score": (best_board["score"] / 100.0) if best_board else 0.0,
        "candidates": candidate_rows,
        "status": status,
        "raw_text": text,
        "ocr_text": text,
        "method": method,
        "unmatched": not matched,
        "board_candidates": board_matches[:5],
        "part_candidates": part_matches[:5],
        "image_name": image_name,
    }
    if not matched:
        log_unmatched(
            image_name=image_name,
            ocr_text=text,
            detected_code=code,
            best_candidate=best_board["board_code"] if best_board else (candidates[0]["code"] if candidates else None),
            board_score=(best_board["score"] / 100.0) if best_board else 0.0,
            matched=False,
            status=status,
            candidates=candidate_rows,
            path=unmatched_path,
        )
    return result


def log_unmatched(
    image_name: str,
    ocr_text: str,
    detected_code: str | None,
    best_candidate: str | None,
    board_score: float,
    matched: bool,
    status: str,
    candidates: Sequence[Mapping[str, Any]],
    path: str | Path | None = None,
) -> None:
    if matched:
        return
    target = Path(path) if path is not None else DEFAULT_UNMATCHED_CSV
    target.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_name": image_name,
        "ocr_text": " ".join(str(ocr_text or "").split())[:4000],
        "detected_code": detected_code or "",
        "best_candidate": best_candidate or "",
        "board_score": f"{board_score:.6f}",
        "matched": "false",
        "status": status,
        "candidates": " | ".join(
            f"{item.get('type')}:{item.get('name')}@{float(item.get('score', 0)):.1f}"
            for item in candidates
        ),
    }
    exists = target.exists() and target.stat().st_size > 0
    with target.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=UNMATCHED_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_ocr_advanced(
    image: np.ndarray,
    reader: Any,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    min_confidence = float(params.get("ocr", {}).get("min_confidence", 0.50))
    rotations = [int(angle) for angle in params.get("ocr", {}).get("rotations", [0, 90, 180, 270]) if int(angle) != 0]
    variants = preprocess_variants(image, params)
    results: list[dict[str, Any]] = []
    for variant_name, variant_image in variants:
        for item in _ocr_image(reader, variant_image, 0.0):
            item["variant"] = variant_name
            results.append(item)

    def current_text() -> str:
        return " ".join(str(item.get("text", "")) for item in results)

    candidates = _extract_codes(current_text())
    if not candidates or max(item.get("confidence", 0.0) for item in results) < min_confidence:
        best_name, best_image = variants[-1] if variants else ("gray", image)
        for angle in rotations:
            for item in _ocr_image(reader, _rotate(best_image, angle), 0.0):
                item["variant"] = f"rotate{angle}"
                results.append(item)
        candidates = _extract_codes(current_text())

    if not candidates:
        best_name, best_image = variants[-1] if variants else ("gray", image)
        for index, tile in enumerate(_make_tiles(best_image)):
            for item in _ocr_image(reader, tile, 0.0):
                item["variant"] = f"tile{index}"
                results.append(item)
        candidates = _extract_codes(current_text())

    return {
        "results": results,
        "text": current_text(),
        "candidates": candidates,
        "variants": [name for name, _ in variants],
        "crops": len(_make_tiles(variants[-1][1])) if variants else 0,
    }


def default_parameters(path: str | Path | None = None) -> dict[str, Any]:
    source = Path(path) if path is not None else DEFAULT_ASSUMPTIONS
    with source.open("r", encoding="utf-8") as handle:
        assumptions = yaml.safe_load(handle)
    return assumptions["parameters"]


def run_ocr(
    image: np.ndarray,
    reader: Any | None = None,
    params: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compatibility wrapper returning (all_results, []) for older callers."""
    if reader is None:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False)
    if params is None:
        params = default_parameters()
    result = run_ocr_advanced(image, reader, params)
    return result["results"], []
