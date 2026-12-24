import copy

import pytest

import valuation


@pytest.fixture()
def assumptions():
    return valuation.load_assumptions()


def _row(assumptions, key):
    return next(row for row in assumptions["breakdown"] if row["key"] == key)


def test_assumptions_load_and_gold_is_40_ppm(assumptions):
    assert valuation.validate_assumptions(assumptions) == []
    gold = next(metal for metal in assumptions["metals"] if metal["key"] == "gold")
    assert gold["concentration"]["units"] == "ppm"
    assert (gold["concentration"]["low"], gold["concentration"]["base"], gold["concentration"]["high"]) == (30, 40, 50)
    assert all(metal["price"]["usd_per_kg"] > 0 for metal in assumptions["metals"])
    assert 0.0004 not in [
        metal["concentration"].get("base") for metal in assumptions["metals"]
    ]


def test_ppm_unit_conversion():
    fractions = valuation._concentration_fractions(
        {"units": "ppm", "low": 30, "base": 40, "high": 50}, "gold.concentration"
    )
    assert fractions == (30 / 1_000_000, 40 / 1_000_000, 50 / 1_000_000)
    assert 40 / 1_000_000 == 0.00004


def test_worked_example_by_hand(assumptions):
    """Gold: 0.6 kg * 40 ppm * 0.85 recovery * 66,000 USD/kg = 1.3464 USD.

    Copper: 0.6 kg * 0.14 * 0.95 recovery * 9 USD/kg = 0.7182 USD.
    """
    result = valuation.compute_valuation(None, assumptions)
    gold = _row(result, "gold")
    copper = _row(result, "copper")
    assert gold["mass_kg"] == pytest.approx(0.6 * 40 / 1_000_000)
    assert gold["value"] == pytest.approx(1.3464)
    assert copper["mass_kg"] == pytest.approx(0.6 * 0.14)
    assert copper["value"] == pytest.approx(0.7182)
    assert result["material_value"] == pytest.approx(
        gold["value"] + copper["value"] + sum(
            row["value"] for row in result["breakdown"] if row["key"] not in {"gold", "copper"}
        )
    )


def test_ranges_ordered_low_base_high(assumptions):
    result = valuation.compute_valuation(None, assumptions)
    for row in result["breakdown"]:
        assert row["low"] <= row["base"] <= row["high"]
        assert row["low"] >= 0
    assert result["material_low"] <= result["material_base"] <= result["material_high"]
    assert result["processing_low"] <= result["processing_base"] <= result["processing_high"]
    assert result["net_material_only_low"] <= result["net_material_only_base"] <= result["net_material_only_high"]


def test_no_negative_values(assumptions):
    result = valuation.compute_valuation(None, assumptions)
    for row in result["breakdown"]:
        for field in ("mass_kg", "mass_low_kg", "mass_high_kg", "value", "low", "base", "high"):
            assert row[field] >= 0
        assert row["price_per_kg"] > 0
        assert row["implied_price_per_g"] > 0
    assert result["material_low"] >= 0
    assert result["processing_base"] >= 0
    assert result["net_material_only_value"] >= 0
    assert result["net_material_only_low"] >= 0
    assert result["net_material_only_high"] >= 0


def test_missing_price_is_not_estimated_not_zero(assumptions):
    result = valuation.compute_valuation({}, assumptions)
    assert result["reuse_estimated"] is False
    assert result["reuse_value"] is None
    assert result["reuse_low"] is None
    assert result["net_value"] is None
    assert result["reuse_not_estimated"] is True
    assert "Not estimated" in result["reuse_note"]
    assert result["net_material_only_value"] == pytest.approx(
        result["material_base"] - result["processing_base"]
    )


def test_part_price_is_not_used_for_board_reuse(assumptions):
    part_record = {"name": "Some motherboard part", "price": 500.0}
    result = valuation.compute_valuation(part_record, assumptions)
    assert result["reuse_estimated"] is False
    assert result["reuse_value"] is None


def test_board_price_is_used_with_low_base_high(assumptions):
    record = {
        "record_type": "board",
        "board_code": "MS-7699",
        "name": "MSI 760GA-P43 (FX)",
        "price_usd": 1000.0,
    }
    result = valuation.compute_valuation(record, assumptions)
    assert result["reuse_estimated"] is True
    assert result["reuse_value"] == pytest.approx(1000.0 * 0.40)
    assert result["reuse_low"] == pytest.approx(1000.0 * 0.30)
    assert result["reuse_high"] == pytest.approx(1000.0 * 0.50)
    assert result["net_value"] == pytest.approx(
        result["reuse_base"] + result["material_base"] - result["processing_base"]
    )
    assert result["net_low"] <= result["net_base"] <= result["net_high"]


def test_price_band_sanity_catches_per_kg_per_gram_mixups(assumptions):
    assert valuation.validate_assumptions(assumptions) == []
    bad = copy.deepcopy(assumptions)
    gold = next(metal for metal in bad["metals"] if metal["key"] == "gold")
    gold["price"]["usd_per_kg"] = 660000.0  # 660 USD/g, 10x the provisional 66 USD/g
    errors = valuation.validate_assumptions(bad)
    assert any("outside the plausible band" in error for error in errors)
    with pytest.raises(valuation.AssumptionsError):
        valuation.validate_or_raise(bad)

    bad2 = copy.deepcopy(assumptions)
    gold2 = next(metal for metal in bad2["metals"] if metal["key"] == "gold")
    gold2["price"]["usd_per_kg"] = 66.0  # 66 USD/g entered as if it were USD/kg
    errors2 = valuation.validate_assumptions(bad2)
    assert any("outside the plausible band" in error for error in errors2)


def test_currency_is_converted_once_at_display(assumptions):
    result = valuation.compute_valuation(
        {"record_type": "board", "price_usd": 1000.0}, assumptions
    )
    usd_net = result["net_value"]
    inr_net = valuation.convert_currency(usd_net, "INR", 83.0)
    assert inr_net == pytest.approx(usd_net * 83.0)
    assert result["net_value"] == pytest.approx(401.63236, rel=1e-9)
    displayed = valuation.convert_breakdown_for_display(result["breakdown"], "INR", 83.0)
    assert displayed[0]["base"] == pytest.approx(result["breakdown"][0]["base"] * 83.0)
    assert all(row["display_currency"] == "INR" for row in displayed)


def test_weight_override_scales_linearly(assumptions):
    base = valuation.compute_valuation(None, assumptions)
    doubled = valuation.compute_valuation(None, assumptions, weight_kg=1.2)
    assert doubled["weight_kg"] == pytest.approx(1.2)
    assert doubled["material_base"] == pytest.approx(base["material_base"] * 2.0)
    assert doubled["processing_base"] == pytest.approx(base["processing_base"] * 2.0)


def test_optional_fetch_falls_back_on_failure(assumptions):
    def boom(_assumptions):
        raise RuntimeError("network down")

    result = valuation.fetch_prices_optional(assumptions, boom)
    assert result["status"] == "fallback"
    assert result["used_fallback"] is True
    assert result["assumptions"] == assumptions
    assert "falling back" in result["message"].lower() or "using dated" in result["message"].lower()


def test_optional_fetch_updates_when_successful(assumptions):
    def fetcher(current):
        updated = copy.deepcopy(current)
        gold = next(metal for metal in updated["metals"] if metal["key"] == "gold")
        gold["price"]["usd_per_kg"] = 70000.0
        return updated

    result = valuation.fetch_prices_optional(assumptions, fetcher)
    assert result["status"] == "updated"
    assert result["used_fallback"] is False
    gold = next(metal for metal in result["assumptions"]["metals"] if metal["key"] == "gold")
    assert gold["price"]["usd_per_kg"] == 70000.0


def test_optional_fetch_falls_back_on_invalid_result(assumptions):
    def bad(_assumptions):
        updated = copy.deepcopy(assumptions)
        gold = next(metal for metal in updated["metals"] if metal["key"] == "gold")
        gold["price"]["usd_per_kg"] = 999999999.0
        return updated

    result = valuation.fetch_prices_optional(assumptions, bad)
    assert result["status"] == "fallback"
    assert result["assumptions"] == assumptions
