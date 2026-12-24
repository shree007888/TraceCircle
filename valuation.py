"""TraceCircle valuation logic.

All calculations are performed in USD. INR conversion is deliberately kept out of
this module so the currency rate is applied once at display/export time.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ASSUMPTIONS_PATH = BASE_DIR / "assumptions.yaml"

_REQUIRED_TOP_LEVEL = ("currency", "board", "reuse", "processing", "metals", "parameters")


class AssumptionsError(ValueError):
    """Raised when assumptions.yaml is missing, malformed, or physically implausible."""


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AssumptionsError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    strict_min: bool = False,
    maximum: float | None = None,
) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AssumptionsError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(result):
        raise AssumptionsError(f"{name} must be finite, got {value!r}")
    if minimum is not None:
        if strict_min and result <= minimum:
            raise AssumptionsError(f"{name} must be > {minimum}, got {result}")
        if result < minimum:
            raise AssumptionsError(f"{name} must be >= {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise AssumptionsError(f"{name} must be <= {maximum}, got {result}")
    return result


def _triple(spec: Any, name: str, *, minimum: float | None = None, maximum: float | None = None,
            strict_min: bool = False, positive: bool = False) -> tuple[float, float, float]:
    spec = _mapping(spec, name)
    missing = {"low", "base", "high"} - set(spec)
    if missing:
        raise AssumptionsError(f"{name} must contain low/base/high; missing {sorted(missing)}")
    low = _number(spec["low"], f"{name}.low", minimum=minimum, strict_min=strict_min)
    base = _number(spec["base"], f"{name}.base", minimum=minimum, strict_min=strict_min)
    high = _number(spec["high"], f"{name}.high", minimum=minimum, strict_min=strict_min)
    if not (low <= base <= high):
        raise AssumptionsError(f"{name} must be ordered low <= base <= high, got {low}/{base}/{high}")
    if maximum is not None and (low > maximum or base > maximum or high > maximum):
        raise AssumptionsError(f"{name} values must be <= {maximum}, got {low}/{base}/{high}")
    if positive and low <= 0:
        raise AssumptionsError(f"{name} values must be positive, got {low}/{base}/{high}")
    return low, base, high


def _concentration_fractions(concentration: Any, name: str) -> tuple[float, float, float]:
    conc = _mapping(concentration, name)
    units = str(conc.get("units", "")).strip().lower().replace("-", "_").replace(" ", "_")
    if units in {"mass_fraction", "fraction", "mass_fraction_of_weight", "kg_per_kg"}:
        return _triple(conc, name, minimum=0.0, maximum=1.0)
    if units == "ppm":
        low, base, high = _triple(conc, name, minimum=0.0, positive=True)
        return low / 1_000_000.0, base / 1_000_000.0, high / 1_000_000.0
    raise AssumptionsError(f"{name}.units must be mass_fraction or ppm, got {conc.get('units')!r}")


def _price_usd_per_kg(price: Any, name: str) -> tuple[float, dict[str, Any]]:
    price = _mapping(price, f"{name}.price")
    if "usd_per_kg" in price:
        value = _number(price["usd_per_kg"], f"{name}.price.usd_per_kg", minimum=0.0, strict_min=True)
    elif "price_usd_per_kg" in price:
        value = _number(price["price_usd_per_kg"], f"{name}.price.price_usd_per_kg", minimum=0.0, strict_min=True)
    else:
        raise AssumptionsError(f"{name}.price must contain usd_per_kg")
    for field in ("date", "source_url", "source_note"):
        if field not in price:
            raise AssumptionsError(f"{name}.price must contain a {field!r} field")
    return value, price


def _plausible_band(band: Any, name: str) -> tuple[float, float]:
    band = _mapping(band, f"{name}.plausible_price_per_g")
    missing = {"min", "max"} - set(band)
    if missing:
        raise AssumptionsError(f"{name}.plausible_price_per_g must contain min/max; missing {sorted(missing)}")
    low = _number(band["min"], f"{name}.plausible_price_per_g.min", minimum=0.0, strict_min=True)
    high = _number(band["max"], f"{name}.plausible_price_per_g.max", minimum=0.0, strict_min=True)
    if low >= high:
        raise AssumptionsError(f"{name}.plausible_price_per_g min must be < max, got {low}/{high}")
    return low, high


def validate_assumptions(assumptions: Any) -> list[str]:
    """Return a list of validation errors (empty when the assumptions are usable)."""
    errors: list[str] = []
    if not isinstance(assumptions, Mapping):
        return ["assumptions must be a mapping"]

    for key in _REQUIRED_TOP_LEVEL:
        if key not in assumptions:
            errors.append(f"missing top-level section: {key}")
    if errors:
        return errors
    for key in _REQUIRED_TOP_LEVEL:
        if key == "metals":
            if not isinstance(assumptions.get(key), list):
                errors.append("top-level section must be a list: metals")
        elif not isinstance(assumptions.get(key), Mapping):
            errors.append(f"top-level section must be a mapping: {key}")
    if errors:
        return errors

    currency = _mapping(assumptions.get("currency"), "currency")
    rate = _mapping(currency.get("inr_per_usd"), "currency.inr_per_usd")
    if "value" not in rate:
        errors.append("currency.inr_per_usd.value is required")
    else:
        try:
            rate_value = float(rate["value"])
            if not math.isfinite(rate_value) or rate_value <= 0:
                errors.append("currency.inr_per_usd.value must be finite and > 0")
        except (TypeError, ValueError):
            errors.append("currency.inr_per_usd.value must be numeric")

    board = _mapping(assumptions.get("board"), "board")
    try:
        _triple(board.get("weight_kg"), "board.weight_kg", minimum=0.0, strict_min=True)
    except AssumptionsError as exc:
        errors.append(str(exc))

    reuse = _mapping(assumptions.get("reuse"), "reuse")
    try:
        _triple(reuse.get("functional_board_share_of_market_price"),
                "reuse.functional_board_share_of_market_price", minimum=0.0, maximum=1.0)
    except AssumptionsError as exc:
        errors.append(str(exc))

    processing = _mapping(assumptions.get("processing"), "processing")
    try:
        _triple(processing.get("cost_usd_per_kg"), "processing.cost_usd_per_kg", minimum=0.0, strict_min=True)
    except AssumptionsError as exc:
        errors.append(str(exc))

    metals = assumptions.get("metals")
    if not isinstance(metals, list) or not metals:
        errors.append("metals must be a non-empty list")
        metals = []
    keys: set[str] = set()
    for index, metal in enumerate(metals):
        name = f"metals[{index}]"
        if not isinstance(metal, Mapping):
            errors.append(f"{name} must be a mapping")
            continue
        key = str(metal.get("key") or metal.get("name") or "")
        if not key:
            errors.append(f"{name} must contain key or name")
        elif key in keys:
            errors.append(f"duplicate metal key: {key}")
        else:
            keys.add(key)

        display = f"{name} ({key})" if key else name
        try:
            fractions = _concentration_fractions(metal.get("concentration"), f"{display}.concentration")
            if any(value < 0 or value > 1 for value in fractions):
                errors.append(f"{display}.concentration converts outside 0..1")
        except AssumptionsError as exc:
            errors.append(str(exc))
            fractions = (0.0, 0.0, 0.0)

        try:
            _triple(metal.get("recovery_rate"), f"{display}.recovery_rate", minimum=0.0, maximum=1.0)
        except AssumptionsError as exc:
            errors.append(str(exc))

        try:
            price, price_fields = _price_usd_per_kg(metal.get("price"), display)
        except AssumptionsError as exc:
            errors.append(str(exc))
            price, price_fields = 0.0, {}
        else:
            for field in ("date", "source_url", "source_note"):
                if field not in price_fields:
                    errors.append(f"{display}.price is missing {field!r}")

        try:
            low, high = _plausible_band(metal.get("plausible_price_per_g"), display)
        except AssumptionsError as exc:
            errors.append(str(exc))
            continue

        if price > 0:
            implied_per_g = price / 1000.0
            if not (low <= implied_per_g <= high):
                errors.append(
                    f"{display}: implied price ${implied_per_g:.6g}/g is outside the plausible "
                    f"band ${low:g}-${high:g}/g (check USD/kg vs USD/g and ppm units)"
                )

    params = _mapping(assumptions.get("parameters"), "parameters")
    matching = _mapping(params.get("matching"), "parameters.matching")
    try:
        strong = _number(matching.get("strong_threshold"), "parameters.matching.strong_threshold", minimum=0.0, maximum=1.0)
        moderate = _number(matching.get("moderate_threshold"), "parameters.matching.moderate_threshold", minimum=0.0, maximum=1.0)
        if strong <= moderate:
            errors.append("parameters.matching.strong_threshold must be > moderate_threshold")
    except AssumptionsError as exc:
        errors.append(str(exc))

    try:
        dominance = _number(params.get("dominance_threshold"), "parameters.dominance_threshold", minimum=0.0, maximum=1.0)
    except AssumptionsError as exc:
        errors.append(str(exc))

    ocr = _mapping(params.get("ocr"), "parameters.ocr")
    try:
        _number(ocr.get("max_dimension"), "parameters.ocr.max_dimension", minimum=0.0, strict_min=True)
        _number(ocr.get("min_confidence"), "parameters.ocr.min_confidence", minimum=0.0, maximum=1.0)
        rotations = ocr.get("rotations")
        if not isinstance(rotations, list) or 0 not in rotations:
            errors.append("parameters.ocr.rotations must be a list containing 0")
        _number(ocr.get("max_preprocessing_variants"), "parameters.ocr.max_preprocessing_variants", minimum=0.0, strict_min=True)
    except AssumptionsError as exc:
        errors.append(str(exc))

    try:
        _number(_mapping(params.get("upload"), "parameters.upload").get("max_mb"),
                "parameters.upload.max_mb", minimum=0.0, strict_min=True)
    except AssumptionsError as exc:
        errors.append(str(exc))

    recommendation = _mapping(params.get("recommendation"), "parameters.recommendation")
    try:
        high_price = _number(recommendation.get("high_price_usd"), "parameters.recommendation.high_price_usd", minimum=0.0)
        moderate_price = _number(recommendation.get("moderate_price_usd"), "parameters.recommendation.moderate_price_usd", minimum=0.0)
        if high_price <= moderate_price:
            errors.append("parameters.recommendation.high_price_usd must be > moderate_price_usd")
    except AssumptionsError as exc:
        errors.append(str(exc))

    detection = _mapping(params.get("detection"), "parameters.detection")
    try:
        confidence = _number(detection.get("confidence"), "parameters.detection.confidence", minimum=0.0, maximum=1.0)
        low_score = _number(detection.get("low_confidence_score"), "parameters.detection.low_confidence_score", minimum=0.0, maximum=1.0)
        if confidence > low_score:
            errors.append("parameters.detection.confidence must be <= low_confidence_score")
    except AssumptionsError as exc:
        errors.append(str(exc))

    return errors


def validate_or_raise(assumptions: Any) -> None:
    errors = validate_assumptions(assumptions)
    if errors:
        raise AssumptionsError("Invalid assumptions:\n- " + "\n- ".join(errors))


def load_assumptions(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate assumptions YAML."""
    source = Path(path) if path is not None else DEFAULT_ASSUMPTIONS_PATH
    if not source.exists():
        raise FileNotFoundError(f"Assumptions file not found: {source}")
    try:
        with source.open("r", encoding="utf-8") as handle:
            assumptions = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise AssumptionsError(f"Could not parse {source}: {exc}") from exc
    validate_or_raise(assumptions)
    return copy.deepcopy(assumptions)


def _concentration_low_base_high(concentration: Any) -> tuple[tuple[float, float, float], str]:
    fractions = _concentration_fractions(concentration, "concentration")
    units = str(concentration.get("units", "")).strip().lower()
    return fractions, units


def _extract_board_price(record: Any) -> float | None:
    """Return a board market price in USD, or None when it is not available.

    Generic part prices are intentionally not accepted: only board records with an
    explicit price_usd (or a board-typed price) can produce a reuse estimate.
    """
    if not isinstance(record, Mapping):
        return None
    if "price_usd" in record and record["price_usd"] not in (None, ""):
        try:
            price = float(record["price_usd"])
        except (TypeError, ValueError):
            return None
        return price if price >= 0 else None
    if record.get("record_type") == "board" and "price" in record and record["price"] not in (None, ""):
        try:
            price = float(record["price"])
        except (TypeError, ValueError):
            return None
        return price if price >= 0 else None
    return None


def _material_rows(
    assumptions: Mapping[str, Any],
    weight_low: float,
    weight_base: float,
    weight_high: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metal in assumptions["metals"]:
        key = str(metal.get("key") or metal.get("name"))
        name = str(metal.get("name") or key)
        fractions, units = _concentration_low_base_high(metal["concentration"])
        recovery_low, recovery_base, recovery_high = _triple(
            metal["recovery_rate"], f"metals.{key}.recovery_rate", minimum=0.0, maximum=1.0
        )
        price, price_fields = _price_usd_per_kg(metal["price"], f"metals.{key}")
        band_low, band_high = _plausible_band(metal["plausible_price_per_g"], f"metals.{key}")

        mass_low = weight_low * fractions[0]
        mass_base = weight_base * fractions[1]
        mass_high = weight_high * fractions[2]

        value_low = mass_low * recovery_low * price
        value_base = mass_base * recovery_base * price
        value_high = mass_high * recovery_high * price

        implied_per_g = value_base / (mass_base * recovery_base) / 1000.0 if mass_base > 0 and recovery_base > 0 else price / 1000.0
        band_ok = bool(band_low <= implied_per_g <= band_high)

        rows.append({
            "key": key,
            "metal": name,
            "qty_kg": mass_base,
            "mass_kg": mass_base,
            "mass_low_kg": mass_low,
            "mass_high_kg": mass_high,
            "concentration_units": units,
            "concentration_low": fractions[0],
            "concentration_base": fractions[1],
            "concentration_high": fractions[2],
            "recovery_rate": {"low": recovery_low, "base": recovery_base, "high": recovery_high},
            "price_per_kg": price,
            "price_per_g": price / 1000.0,
            "value": value_base,
            "low": value_low,
            "base": value_base,
            "high": value_high,
            "note": metal.get("note", ""),
            "price_date": price_fields.get("date"),
            "price_source_url": price_fields.get("source_url"),
            "price_source_note": price_fields.get("source_note"),
            "plausible_price_per_g": {"min": band_low, "max": band_high},
            "implied_price_per_g": implied_per_g,
            "price_band_ok": band_ok,
        })
    return rows


def compute_valuation(
    record: Mapping[str, Any] | None,
    assumptions: Mapping[str, Any] | str | Path,
    weight_kg: float | None = None,
) -> dict[str, Any]:
    """Compute low/base/high material, reuse, processing and net values in USD.

    If ``weight_kg`` is provided it is treated as an explicit base-weight override
    with zero width. When omitted, the low/base/high board weight ranges are used.
    Reuse is None (not zero) when the board record has no market price.
    """
    if isinstance(assumptions, (str, Path)):
        assumptions = load_assumptions(assumptions)
    assumptions = copy.deepcopy(assumptions)
    validate_or_raise(assumptions)

    if weight_kg is None:
        weight_low, weight_base, weight_high = _triple(
            assumptions["board"]["weight_kg"], "board.weight_kg", minimum=0.0, strict_min=True
        )
    else:
        weight_base = _number(weight_kg, "weight_kg", minimum=0.0, strict_min=True)
        weight_low = weight_high = weight_base

    breakdown = _material_rows(assumptions, weight_low, weight_base, weight_high)
    material_low = sum(row["low"] for row in breakdown)
    material_base = sum(row["base"] for row in breakdown)
    material_high = sum(row["high"] for row in breakdown)

    cost = _triple(assumptions["processing"]["cost_usd_per_kg"], "processing.cost_usd_per_kg",
                   minimum=0.0, strict_min=True)
    processing_low = weight_low * cost[0]
    processing_base = weight_base * cost[1]
    processing_high = weight_high * cost[2]

    price = _extract_board_price(record)
    reuse_estimated = price is not None
    if reuse_estimated:
        share_low, share_base, share_high = _triple(
            assumptions["reuse"]["functional_board_share_of_market_price"],
            "reuse.functional_board_share_of_market_price",
            minimum=0.0, maximum=1.0,
        )
        reuse_low = price * share_low
        reuse_base = price * share_base
        reuse_high = price * share_high
        board_name = record.get("name") or record.get("possible_models") or record.get("board_code") or "board"
        reuse_note = (
            f"Estimated resale of a working used board at {share_base:.0%} of its market price "
            f"(${price:,.2f}): {board_name}."
        )
    else:
        reuse_low = reuse_base = reuse_high = None
        if record:
            board_name = record.get("name") or record.get("possible_models") or record.get("board_code") or "the board"
            reuse_note = (
                f"Board identified ({board_name}) but no board market price record; "
                "reuse value is Not estimated (not zero)."
            )
        else:
            reuse_note = "No board record; reuse value is Not estimated (not zero)."

    if reuse_estimated:
        net_low = reuse_low + material_low - processing_low
        net_base = reuse_base + material_base - processing_base
        net_high = reuse_high + material_high - processing_high
        net_material_only_value = None
        net_material_only_low = None
        net_material_only_base = None
        net_material_only_high = None
    else:
        net_low = net_base = net_high = None
        net_material_only_value = material_base - processing_base
        net_material_only_base = net_material_only_value
        net_material_only_low = material_low - processing_low
        net_material_only_high = material_high - processing_high

    return {
        "weight_kg": weight_base,
        "weight_range_kg": [weight_low, weight_high],
        "reuse_value": reuse_base if reuse_estimated else None,
        "reuse_low": reuse_low,
        "reuse_base": reuse_base,
        "reuse_high": reuse_high,
        "reuse_estimated": reuse_estimated,
        "reuse_note": reuse_note,
        "material_value": material_base,
        "material_low": material_low,
        "material_base": material_base,
        "material_high": material_high,
        "breakdown": breakdown,
        "processing_cost": processing_base,
        "processing_low": processing_low,
        "processing_base": processing_base,
        "processing_high": processing_high,
        "net_value": net_base,
        "net_low": net_low,
        "net_base": net_base,
        "net_high": net_high,
        "net_material_only_value": net_material_only_value,
        "net_material_only_low": net_material_only_low,
        "net_material_only_base": net_material_only_base,
        "net_material_only_high": net_material_only_high,
        "reuse_not_estimated": not reuse_estimated,
        "currency": "USD",
        "assumptions_version": assumptions.get("version"),
        "assumptions_updated_at": assumptions.get("updated_at"),
    }


def convert_currency(value_usd: float, currency: str, inr_per_usd: float) -> float:
    """Convert a USD value once. Calculations never call this."""
    currency = (currency or "USD").upper()
    value_usd = _number(value_usd, "value_usd", minimum=0.0)
    if currency == "USD":
        return value_usd
    if currency == "INR":
        rate = _number(inr_per_usd, "inr_per_usd", minimum=0.0, strict_min=True)
        return value_usd * rate
    raise AssumptionsError(f"Unsupported currency: {currency!r}")


def convert_breakdown_for_display(
    breakdown: Sequence[Mapping[str, Any]],
    currency: str,
    inr_per_usd: float,
) -> list[dict[str, Any]]:
    """Return display copies of breakdown rows with converted low/base/high values."""
    converted: list[dict[str, Any]] = []
    for row in breakdown:
        item = copy.deepcopy(dict(row))
        for field in ("low", "base", "high"):
            if field in item and item[field] is not None:
                item[field] = convert_currency(float(item[field]), currency, inr_per_usd)
        if "value" in item and item["value"] is not None:
            item["value"] = convert_currency(float(item["value"]), currency, inr_per_usd)
        elif "base" in item:
            item["value"] = item["base"]
        item["display_currency"] = currency
        converted.append(item)
    return converted


def fetch_prices_optional(
    assumptions: Mapping[str, Any],
    fetcher: Callable[[Mapping[str, Any]], Mapping[str, Any] | str | Path | None] | None = None,
) -> dict[str, Any]:
    """Optionally refresh prices, always falling back to the dated config values.

    The function never raises for fetch/parse/validation failures. It returns a result
    dict with the assumptions to use and a status/message for the UI.
    """
    if fetcher is None:
        return {
            "assumptions": assumptions,
            "status": "not_configured",
            "used_fallback": True,
            "message": "No price fetcher is configured; using the dated assumptions.yaml values.",
        }

    try:
        updated = fetcher(assumptions)
        if updated is None:
            raise ValueError("fetcher returned None")
        if isinstance(updated, (str, Path)):
            updated = load_assumptions(updated)
        if not isinstance(updated, Mapping):
            raise ValueError("fetcher must return a mapping, path, or None")
        errors = validate_assumptions(updated)
        if errors:
            raise AssumptionsError("; ".join(errors))
        return {
            "assumptions": copy.deepcopy(updated),
            "status": "updated",
            "used_fallback": False,
            "message": "Prices refreshed from the optional fetcher.",
        }
    except Exception as exc:
        return {
            "assumptions": assumptions,
            "status": "fallback",
            "used_fallback": True,
            "message": f"Price fetch failed ({type(exc).__name__}: {exc}); using dated assumptions.yaml values.",
        }
