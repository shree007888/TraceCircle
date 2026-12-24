from pathlib import Path

import ocr_eval


def test_compute_metrics_with_labeled_rows():
    board_db = {"MS-1234": {}}
    rows = [
        {
            "label_status": "labeled",
            "true_board_code": "MS-1234",
            "predicted_code": "MS-1234",
            "score": 1.0,
            "confirmed": True,
        },
        {
            "label_status": "labeled",
            "true_board_code": "MS-1234",
            "predicted_code": None,
            "score": 0.0,
            "confirmed": False,
        },
        {
            "label_status": "unlabeled",
            "true_board_code": "",
            "predicted_code": None,
            "score": 0.0,
            "confirmed": False,
        },
    ]
    metrics = ocr_eval.compute_metrics(rows, board_db, 0.5)
    assert metrics["evaluated"] == 2
    assert metrics["correct"] == 1
    assert metrics["unreadable"] == 1
    assert metrics["matched_in_db"] == 1
    assert metrics["top1_accuracy"] == 0.5
    assert metrics["unreadable_share"] == 0.5
    assert metrics["matched_in_db_share"] == 0.5


def test_compute_metrics_with_no_labeled_rows():
    metrics = ocr_eval.compute_metrics([], {"MS-1234": {}}, 0.5)
    assert metrics["evaluated"] == 0
    assert metrics["top1_accuracy"] is None
    assert metrics["unreadable_share"] is None
    assert metrics["matched_in_db_share"] is None


def test_failure_reason():
    board_db = {"MS-1234": {}}
    row = {
        "label_status": "labeled",
        "true_board_code": "MS-1234",
        "predicted_code": "MS-9999",
        "score": 0.8,
    }
    assert ocr_eval.failure_reason(row, board_db) == "not_in_database"

    row["predicted_code"] = None
    assert ocr_eval.failure_reason(row, board_db) == "unreadable"

    row["predicted_code"] = "MS-1234"
    assert ocr_eval.failure_reason(row, board_db) == ""

    row["label_status"] = "unlabeled"
    assert ocr_eval.failure_reason(row, board_db) == "unlabeled"


def test_compact_code_normalization():
    assert ocr_eval._compact("MS-7699") == "MS7699"
    assert ocr_eval._compact(None) == ""
