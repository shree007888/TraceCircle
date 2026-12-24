import json

import pytest

import ocr_pipeline as ocr


def test_extract_codes_finds_ms_7699():
    text = "MS 76 99 VER : 1  M5 - 76 9 9"
    candidates = ocr._extract_codes(text)
    compacts = [candidate["compact"] for candidate in candidates]
    assert "MS7699" in compacts


def test_identify_board_matches_ms_7699(tmp_path):
    board_db = ocr.load_board_db()
    parts = ocr.load_parts()
    params = ocr.default_parameters()
    results = [("box", "MS 76 99", 0.98), ("box", "M5 - 76 9 9", 0.58)]
    match = ocr.identify_motherboard(
        results,
        parts,
        board_db,
        params,
        image_name="motherboard1.jpg",
        unmatched_path=tmp_path / "unmatched.csv",
    )
    assert match["matched"] is True
    assert match["confirmed"] is True
    assert match["code"] == "MS-7699"
    assert match["record"]["board_code"] == "MS-7699"
    assert match["record"]["price_usd"] is None
    assert match["record_type"] == "board"


def test_unmatched_code_is_logged(tmp_path):
    board_db = {"MS-9999": {"board_code": "MS-9999", "name": "Test board", "record_type": "board"}}
    parts: list[dict] = []
    params = ocr.default_parameters()
    results = [("box", "MS 1234", 0.9)]
    path = tmp_path / "unmatched.csv"
    match = ocr.identify_motherboard(
        results,
        parts,
        board_db,
        params,
        image_name="unknown.jpg",
        unmatched_path=path,
    )
    assert match["matched"] is False
    assert path.exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[0] == "timestamp"
    assert any("unknown.jpg" in line for line in lines)
    assert any("MS-1234" in line for line in lines)


def test_board_db_loads_csv_and_json(tmp_path):
    board_db = ocr.load_board_db()
    assert "MS-7699" in board_db
    assert board_db["MS-7699"]["record_type"] == "board"
    assert board_db["MS-7699"]["price_usd"] is None

    json_path = tmp_path / "motherboard_database.json"
    json_path.write_text(
        json.dumps(
            {
                "boards": [
                    {
                        "board_code": "AB-1234",
                        "manufacturer": "Test",
                        "possible_models": "Test model",
                        "identification_status": "candidate",
                        "price_usd": 12.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    json_db = ocr.load_board_db(json_path)
    assert json_db["AB-1234"]["record_type"] == "board"
    assert json_db["AB-1234"]["price_usd"] == 12.5
