import csv
import io
import json
import re
import difflib
from pathlib import Path

import cv2
import numpy as np
import easyocr
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from tracecircle_detector import detect_components, MODEL_PATH

BASE = Path(__file__).resolve().parent
PARTS_CSV = BASE / "motherboard_parts.csv"
BOARD_DB_CSV = BASE / "motherboard_database.csv"
ASSUMPTIONS_JSON = BASE / "recovery_assumptions.json"
DATA_YAML = BASE / "datasets" / "pcb_components" / "data.yaml"
OUTPUTS_DIR = BASE / "outputs"
STYLES_CSS = BASE / "styles.css"

COMPONENT_CLASSES = [
    "Resistor", "Capacitor", "Electrolytic Capacitor", "IC", "Inductor",
    "Diode", "LED", "Transistor", "Oscillator", "Connector",
    "Switch/Button", "Other", "Marker",
]

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def clean_text(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def load_parts():
    rows = []
    if not PARTS_CSV.exists():
        return rows
    with open(PARTS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def load_board_db():
    rows = {}
    if not BOARD_DB_CSV.exists():
        return rows
    with open(BOARD_DB_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            code = row.get("board_code", "").upper()
            if code:
                rows[code] = row
    return rows


def load_assumptions():
    with open(ASSUMPTIONS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_price(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@st.cache_resource
def get_ocr_reader():
    return easyocr.Reader(["en"], gpu=False)


def preprocess_for_ocr(image):
    h, w = image.shape[:2]
    scale = 1.0
    max_dim = 1600
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return image, enhanced


def run_ocr(image):
    reader = get_ocr_reader()
    work, enhanced = preprocess_for_ocr(image)
    full = reader.readtext(work)
    crop = reader.readtext(enhanced)
    return full, crop


def draw_boxes(image, results):
    annotated = image.copy()
    for bbox, text, confidence in results:
        points = [(int(x), int(y)) for x, y in bbox]
        for i in range(4):
            cv2.line(annotated, points[i], points[(i + 1) % 4], (23, 107, 80), 2)
        x, y = points[0]
        cv2.putText(annotated, text, (max(x, 0), max(y - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (23, 107, 80), 1)
    return annotated


def identify_motherboard(ocr_results, parts, board_db):
    combined = " ".join(text for _, text, _ in ocr_results)
    cleaned = clean_text(combined)

    result = {
        "matched": False,
        "code": None,
        "record": None,
        "confidence": "None",
        "score": 0.0,
        "candidates": [],
        "status": "No reliable match",
        "raw_text": combined,
    }

    m = re.search(r"MS\d{4}", cleaned)
    if m:
        code = m.group()[:2] + "-" + m.group()[2:]
        if code in board_db:
            record = dict(board_db[code])
            record["name"] = f"{board_db[code].get('manufacturer', '')} {code}".strip()
            result["matched"] = True
            result["code"] = code
            result["record"] = record
            result["confidence"] = "High"
            result["score"] = 1.0
            result["status"] = f"Exact board code match: {code}"
            return result
        result["code"] = code
        result["status"] = f"Board code {code} detected but not in parts database."

    scored = []
    for row in parts:
        name = row.get("name", "")
        score = difflib.SequenceMatcher(None, cleaned, clean_text(name)).ratio()
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)

    top = scored[:3]
    for score, row in top:
        result["candidates"].append({
            "name": row.get("name", ""),
            "price": row.get("price", ""),
            "socket": row.get("socket", ""),
            "form_factor": row.get("form_factor", ""),
            "score": score,
        })

    if top:
        best_score, best_row = top[0]
        result["score"] = best_score
        if best_score >= 0.72:
            result["matched"] = True
            result["record"] = best_row
            result["confidence"] = "Strong"
            result["status"] = f"Strong candidate: {best_row.get('name', '')}"
        elif best_score >= 0.50:
            result["record"] = best_row
            result["confidence"] = "Moderate"
            result["status"] = f"Moderate candidate: {best_row.get('name', '')}"
        else:
            result["confidence"] = "Weak"
            result["status"] = "OCR text too weak to identify a motherboard reliably."

    return result


def compute_valuation(record, assumptions, weight_kg=None):
    weight = weight_kg if weight_kg else assumptions["board_weight_kg"]
    metals = assumptions["metals"]
    breakdown = []
    material_value = 0.0

    # Gold assumptions (editable via UI, stored in session state)
    gold_ppm = st.session_state.get("gold_ppm", assumptions.get("gold_ppm", 40))
    gold_price_per_g = st.session_state.get("gold_price_per_g", assumptions.get("gold_price_per_g", 66.00))
    gold_recovery_rate = st.session_state.get("gold_recovery_rate", assumptions.get("gold_recovery_rate", 0.85))

    for metal in metals:
        if metal["metal"].startswith("Gold"):
            # ppm = mg/kg.  gold_mg = weight_kg * ppm; gold_g = gold_mg / 1000
            gold_mass_g = weight * gold_ppm / 1000.0
            gold_value = gold_mass_g * gold_price_per_g * gold_recovery_rate
            # Range: low at 70% recovery, high at 95% recovery
            gold_low = gold_mass_g * gold_price_per_g * 0.70
            gold_high = gold_mass_g * gold_price_per_g * 0.95
            material_value += gold_value
            breakdown.append({
                "metal": metal["metal"],
                "qty_kg": gold_mass_g / 1000.0,
                "price_per_kg": gold_price_per_g * 1000.0,
                "value": gold_value,
                "note": metal.get("note", ""),
                "_gold_low": gold_low,
                "_gold_high": gold_high,
                "_gold_mass_g": gold_mass_g,
            })
        else:
            qty_kg = metal["fraction_of_weight"] * weight
            value = qty_kg * metal["price_per_kg"] if "price_per_kg" in metal else qty_kg * metal["price_usd_per_kg"]
            material_value += value
            breakdown.append({
                "metal": metal["metal"],
                "qty_kg": qty_kg,
                "price_per_kg": metal.get("price_per_kg", metal.get("price_usd_per_kg")),
                "value": value,
                "note": metal.get("note", ""),
            })

    processing_cost = weight * assumptions["processing_cost_usd_per_kg"]
    reuse_value = 0.0
    reuse_note = "Board not identified; reuse value cannot be estimated."
    board_name = "Unknown board"
    if record:
        board_name = record.get("name") or record.get("possible_models") or record.get("manufacturer") or "Unknown board"
        price = parse_price(record.get("price_usd") or record.get("price"))
        if price:
            share = assumptions["reuse"]["functional_board_share_of_market_price"]
            reuse_value = price * share
            pct = int(share * 100)
            reuse_note = f"Estimated resale of a working used board ({pct}% of market price: {board_name})."
        else:
            reuse_note = f"Board identified ({board_name}) but no market price record; reuse value cannot be estimated."

    net_value = reuse_value + material_value - processing_cost
    return {
        "weight_kg": weight,
        "reuse_value": reuse_value,
        "reuse_note": reuse_note,
        "material_value": material_value,
        "breakdown": breakdown,
        "processing_cost": processing_cost,
        "net_value": net_value,
    }


def recommendation(record, match, valuation, component_analysis=None):
    """Generate an evidence-based board reuse or recovery recommendation."""

    lines = []
    detections = (
        component_analysis.get("detections", [])
        if isinstance(component_analysis, dict)
        else []
    )
    counts = (
        component_analysis.get("counts", {})
        if isinstance(component_analysis, dict)
        else {}
    )
    total = len(detections)
    average_confidence = (
        sum(float(item.get("confidence", 0)) for item in detections) / total
        if total else 0.0
    )

    # Component classes that may be considered for harvesting assessment.
    harvestable_classes = {
        "Resistor", "Capacitor", "Electrolytic Capacitor", "IC",
        "Inductor", "Diode", "LED", "Transistor", "Oscillator",
        "Connector", "Switch/Button",
    }
    harvestable_count = sum(
        int(counts.get(name, 0))
        for name in harvestable_classes
    )

    # Evidence from the trained detector is useful even when OCR cannot
    # establish the exact motherboard identity.
    if total:
        detected_summary = ", ".join(
            f"{name}: {count}"
            for name, count in sorted(
                counts.items(), key=lambda item: item[1], reverse=True
            )
            if count
        )
        lines.append(
            f"YOLO detected {total} components across "
            f"{len(counts)} component classes."
        )
        lines.append(f"Detected components: {detected_summary}.")
        lines.append(
            f"Average detection confidence: {average_confidence:.1%}."
        )

    if not match.get("matched") or not record:
        if total:
            lines.append(
                "Motherboard identity is unconfirmed; no board-specific "
                "resale value has been assumed."
            )
            lines.append(
                f"{harvestable_count} detections belong to component classes "
                "that may be considered for harvesting."
            )
            lines.append(
                "Detected components are candidates only. Physical condition, "
                "desoldering feasibility and electrical functionality must "
                "be checked before reuse."
            )
            lines.append(
                f"Indicative material recovery value: "
                f"${valuation['material_value']:.2f}."
            )
            lines.append(
                f"Indicative net recovery value: ${valuation['net_value']:.2f} "
                "after estimated processing cost; not a guaranteed sale value."
            )

            if harvestable_count:
                verdict = "Component harvesting assessment"
                summary = (
                    "Board identity could not be confirmed, but the detector "
                    "found potential component-harvesting candidates. "
                    "Inspect and test them before reuse."
                )
            else:
                verdict = "Material recovery assessment"
                summary = (
                    "Board identity could not be confirmed. Detected objects "
                    "do not establish reusable components; assess the board "
                    "for material recovery."
                )

            return verdict, summary, lines

        lines.append(
            "No reliable motherboard identity or component detections "
            "were available for an automated assessment."
        )
        lines.append(
            "Capture a clearer image showing the complete board and its "
            "component side, then run the analysis again."
        )
        lines.append(
            "Manual inspection is required; no board-specific reuse value "
            "has been assumed."
        )
        return (
            "Manual inspection required",
            "There is not enough visual evidence for an automated recovery assessment.",
            lines,
        )

    # Board-specific recommendation when OCR has established a reliable match.
    name = (
        record.get("name")
        or record.get("possible_models")
        or record.get("manufacturer")
        or "Unknown board"
    )
    price = parse_price(record.get("price_usd") or record.get("price"))
    reuse = valuation["reuse_value"]
    material = valuation["material_value"]
    net = valuation["net_value"]

    if price and price >= 150:
        reuse_potential = "High"
    elif price and price >= 70:
        reuse_potential = "Moderate"
    elif price:
        reuse_potential = "Low"
    else:
        reuse_potential = "Uncertain (no market price data)"

    lines.append(f"Identified board: {name}.")
    lines.append(f"Reuse potential: {reuse_potential}.")

    if total:
        lines.append(
            f"Component harvesting candidates: {harvestable_count} "
            f"of {total} detections across {len(counts)} classes."
        )
        lines.append(
            "Component functionality must be verified through physical "
            "inspection and electrical testing."
        )
    else:
        lines.append(
            "No YOLO component detections were available for this image."
        )

    lines.append(
        "Material recovery potential is estimated from the configured "
        "material composition and metal-price assumptions."
    )
    lines.append(
        f"Net indicative recovery value: ${net:.2f} "
        f"(reuse ${reuse:.2f} + materials ${material:.2f} "
        f"- processing ${valuation['processing_cost']:.2f})."
    )

    if reuse_potential == "High":
        verdict = "Reuse recommended"
        summary = (
            "The identified board has a higher indicative market value. "
            "Prioritise functional testing before reuse; recycle if it fails."
        )
    elif reuse_potential == "Moderate":
        verdict = "Reuse or component harvesting"
        summary = (
            "The board has moderate indicative market value. Test it for reuse; "
            "if non-functional, assess components for harvesting."
        )
    elif reuse_potential == "Uncertain (no market price data)":
        verdict = "Market price unavailable — inspection required"
        summary = (
            "The board is identified, but reliable market-price data is unavailable. "
            "Verify its market value and functional condition before deciding "
            "between reuse, component harvesting and material recovery."
        )
        lines.append(
            "No reliable market-price record is available; low resale value "
            "must not be inferred from missing data."
        )
        lines.append(
            "Verify the board's market price and functional condition before "
            "making a final reuse or recycling decision."
        )
    else:
        verdict = "Recycle / material recovery"
        summary = (
            "The available market-price evidence indicates limited reuse value. "
            "Assess material recovery, while checking components for possible reuse."
        )

    return verdict, summary, lines


def metal_chart(breakdown, exclude_gold=False):
    labels = [b["metal"] for b in breakdown if b["value"] > 0]
    values = [b["value"] for b in breakdown if b["value"] > 0]

    if exclude_gold:
        filtered = [(l, v) for l, v in zip(labels, values) if "Gold" not in l]
        if not filtered:
            return None
        labels, values = zip(*filtered)

    if not values:
        return None

    total = sum(values)
    # Categorical palette with clearly distinct hues
    palette = ["#D4A017", "#B87333", "#9CA3AF", "#3B82F6", "#475569", "#10B981", "#1B7F5C"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.45,
        textposition="inside",
        textinfo="label+percent",
        textfont=dict(size=11, color="#FFFFFF"),
        marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
        hovertemplate="<b>%{label}</b><br>Value: %{value:.2f}<br>Share: %{percent}<extra></extra>",
        showlegend=False,
    )])

    fig.add_annotation(
        text=f"<b>${total:.2f}</b><br>Total",
        x=0.5, y=0.5,
        font=dict(size=14, color="#1A2530", family="Inter, sans-serif"),
        showarrow=False
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#1A2530", size=12),
        margin=dict(t=20, b=20, l=20, r=150),
        showlegend=True,
        height=300,
        autosize=True,
        legend=dict(
            font=dict(size=11, color="#1A2530"),
            orientation="v",
            x=1.02,
            y=0.5,
            xanchor="left",
            yanchor="middle",
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#E3E8EE",
            borderwidth=1
        )
    )
    return fig


def inject_css():
    if STYLES_CSS.exists():
        css = STYLES_CSS.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def badge(confidence):
    mapping = {
        "High": ("tc-badge--high", "High confidence"),
        "Strong": ("tc-badge--high", "Strong match"),
        "Moderate": ("tc-badge--moderate", "Moderate match"),
        "Weak": ("tc-badge--low", "Weak match"),
        "None": ("tc-badge--none", "No match"),
    }
    css, label = mapping.get(confidence, ("tc-badge--none", "No match"))
    return f'<span class="tc-badge {css}">{label}</span>'


def check_component_weights():
    """Return True only when the configured TraceCircle checkpoint exists."""
    return MODEL_PATH.is_file()


def format_currency(value, currency, rate):
    if currency == "INR":
        return f"\u20B9{value * rate:,.2f}"
    return f"${value:,.2f}"


def build_pdf_report(analysis, currency, rate):
    """Build a recovery report containing identification and YOLO evidence."""
    from xml.sax.saxutils import escape

    match = analysis.get("match") or {}
    record = match.get("record") or {}
    val = analysis.get("valuation") or {}
    component = analysis.get("component_analysis") or {}
    detections = component.get("detections", [])
    counts = component.get("counts", {})
    total = len(detections)

    average_confidence = (
        sum(float(item.get("confidence", 0)) for item in detections) / total
        if total else 0.0
    )

    def safe(value):
        return escape(str(value if value is not None else "Not available"))

    report_lines = [
        "TraceCircle - Recovery Report",
        "==============================",
        f"Board: {record.get('name', 'Unknown')}",
        f"Match status: {match.get('status', 'Not available')}",
        f"Recommendation: {analysis.get('verdict', 'Not available')}",
        f"Summary: {analysis.get('summary', 'Not available')}",
        "",
        "COMPONENT DETECTION EVIDENCE",
        f"Total detections: {total}",
        f"Component classes detected: {len(counts)}",
        f"Average detection confidence: {average_confidence:.1%}",
    ]

    if counts:
        report_lines.append("Detected components:")
        for name, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
            report_lines.append(f"  {name}: {count}")
    else:
        report_lines.append("No component detections available.")

    report_lines.extend([
        "",
        "DETAILED REASONING",
        *analysis.get("lines", []),
        "",
        "VALUATION",
        f"Reuse value: {format_currency(float(val.get('reuse_value') or 0), currency, rate)}",
        f"Material recovery value: {format_currency(float(val.get('material_value') or 0), currency, rate)}",
        f"Processing cost: {format_currency(float(val.get('processing_cost') or 0), currency, rate)}",
        f"Net indicative recovery value: {format_currency(float(val.get('net_value') or 0), currency, rate)}",
        "",
        "All values are indicative estimates, not guaranteed resale or recovery proceeds.",
        "Component detection does not establish electrical functionality. Physical inspection and testing are required before reuse.",
    ])

    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

        regular_font = Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf")
        bold_font = Path("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf")

        if not regular_font.is_file() or not bold_font.is_file():
            raise FileNotFoundError("Unicode FreeSans fonts are unavailable")

        if "TraceCircleFreeSans" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("TraceCircleFreeSans", str(regular_font)))
        if "TraceCircleFreeSans-Bold" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("TraceCircleFreeSans-Bold", str(bold_font)))

        pdfmetrics.registerFontFamily(
            "TraceCircleFreeSans",
            normal="TraceCircleFreeSans",
            bold="TraceCircleFreeSans-Bold",
            italic="TraceCircleFreeSans",
            boldItalic="TraceCircleFreeSans-Bold",
        )

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=letter)
        styles = getSampleStyleSheet()
        for style_name in ("Normal", "Title", "Heading2"):
            styles[style_name].fontName = "TraceCircleFreeSans"
        story = [
            Paragraph("TraceCircle - Recovery Report", styles["Title"]),
            Spacer(1, 12),
        ]

        for line in report_lines[2:]:
            if line == "":
                story.append(Spacer(1, 7))
            elif line in ("COMPONENT DETECTION EVIDENCE", "DETAILED REASONING", "VALUATION"):
                story.append(Paragraph(f"<b>{safe(line)}</b>", styles["Heading2"]))
            elif line.startswith("  "):
                story.append(Paragraph(f"&nbsp;&nbsp;{safe(line.strip())}", styles["Normal"]))
            else:
                story.append(Paragraph(safe(line), styles["Normal"]))

        doc.build(story)
        buf.seek(0)
        return buf.read(), "application/pdf"

    except Exception:
        return ("\n".join(report_lines)).encode("utf-8"), "text/plain"


# ---------- Page renderers ----------

def render_sidebar(assumptions, weights_available):
    with st.sidebar:
        st.markdown(
            """
            <div class="tc-brand">
                <div class="tc-brand-mark">TC</div>
                <div class="tc-brand-copy">
                    <div class="tc-brand-name">TraceCircle</div>
                    <div class="tc-brand-tagline">E-WASTE ANALYSIS &amp; RECOVERY</div>
                    <div class="tc-brand-flow">SCAN <span>·</span> ANALYZE <span>·</span> RECOVER</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_items = ["Home", "How It Works", "Impact", "About", "Contact"]
        current = st.session_state.page
        idx = nav_items.index(current) if current in nav_items else 0

        nav = st.radio(
            "Navigation",
            nav_items,
            index=idx,
            label_visibility="collapsed",
        )
        st.session_state.page = nav

        st.markdown('<hr class="tc-sidebar-divider">', unsafe_allow_html=True)

        st.markdown('<span class="tc-sidebar-heading">Settings</span>', unsafe_allow_html=True)
        weight = st.number_input(
            "Estimated board weight (kg)",
            min_value=0.05,
            max_value=5.0,
            value=float(assumptions["board_weight_kg"]),
            step=0.05,
            format="%.2f",
            help="Enter the measured motherboard weight when available.",
        )
        st.caption(
            f"Default: {assumptions['board_weight_kg']:.2f} kg — "
            "assumed value, not a physical measurement."
        )
        st.session_state.board_weight = weight

        st.markdown('<span class="tc-sidebar-heading">Component model</span>', unsafe_allow_html=True)
        if weights_available:
            st.markdown(
                '<span class="tc-chip-available"><span class="tc-chip-dot" style="background:var(--tc-primary);"></span> Checkpoint found</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="tc-chip-unavailable"><span class="tc-chip-dot" style="background:var(--tc-amber-text);"></span> Detection unavailable</span>',
                unsafe_allow_html=True,
            )
        with st.expander("Supported classes", expanded=False):
            st.caption(", ".join(COMPONENT_CLASSES))

        st.markdown('<hr class="tc-sidebar-divider">', unsafe_allow_html=True)
        st.caption("TraceCircle \u2022 indicative estimates only")
    return st.session_state.get("board_weight", assumptions["board_weight_kg"])


def render_header(currency, rate):
    st.markdown(
        """
        <div class="tc-header">
            <div class="tc-header-content">
                <div class="tc-hero-eyebrow">E-WASTE INTELLIGENCE PLATFORM</div>
                <h1>Discover the value inside electronic waste.</h1>
                <p>Identify motherboard components, understand material composition and explore indicative recovery value.</p>
            </div>
            <span class="tc-status-pill"><span class="tc-status-dot"></span> Ready to analyze</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Currency selector as inline control in header area
    col_cur1, col_cur2, col_spacer = st.columns([1, 1, 4])
    with col_cur1:
        currency = st.selectbox("Currency", ["USD", "INR"], index=0 if currency == "USD" else 1, label_visibility="collapsed")
    with col_cur2:
        show_inr = currency == "INR"
        rate = st.number_input("Rate", min_value=0.01, value=float(rate), step=0.1, format="%.2f",
                               label_visibility="collapsed", disabled=not show_inr)
    st.session_state.currency = currency
    st.session_state.conversion_rate = rate
    return currency, rate


def render_upload_row():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge">1</div>
            <h3>Upload Motherboard Image</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    analysis = st.session_state.get("analysis")

    if analysis is None:
        uploaded = st.file_uploader(
            "Motherboard photograph",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            accept_multiple_files=False,
            key="main_uploader",
        )
        if uploaded is not None:
            if uploaded.size > MAX_FILE_SIZE_BYTES:
                st.error(f"File too large: {uploaded.size / (1024*1024):.1f} MB. Maximum {MAX_FILE_SIZE_MB} MB.")
                return None
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Could not read the uploaded image. Please upload a valid JPG, JPEG or PNG file.")
                return None
            return {
                "name": uploaded.name,
                "size": len(file_bytes),
                "image": image,
                "file_bytes": file_bytes,
            }
    else:
        # Collapsed strip showing uploaded file
        st.markdown(
            f'<div class="tc-upload-strip">'
            f'<span style="font-weight:700;">{analysis["name"]}</span>'
            f'<span style="color:var(--tc-text-secondary);">\u2022 {analysis["size"] / 1024:.1f} KB</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("Remove", key="remove_upload", type="secondary"):
            st.session_state.analysis = None
            st.session_state.upload_pending = None
            st.rerun()
    return None


def render_results_row(analysis, currency, rate):
    val = analysis["valuation"]
    match = analysis["match"]
    rec = match.get("record")

    # Row B: Recommendation banner (left ~40%) + KPI cards (right)
    rec_col, kpi_col = st.columns([1.5, 2.5])

    with rec_col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="tc-rec-banner">
                    <span class="tc-rec-icon">\u2713</span>
                    <div class="tc-rec-content">
                        <h3>{analysis['verdict']}</h3>
                        <p>{analysis['summary']}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("Detailed reasoning", expanded=False):
                for line in analysis["lines"]:
                    st.write("\u2022 " + line)

    with kpi_col:
        st.markdown('<div class="tc-kpi-grid">', unsafe_allow_html=True)
        kpis = [
            ("Estimated Reuse Value", val["reuse_value"], "indicative"),
            ("Material Recovery Value", val["material_value"], "indicative"),
            ("Processing Cost", val["processing_cost"], "per board"),
            ("Net Indicative Recovery Value", val["net_value"], "reuse + materials - cost"),
        ]
        for label, value, sub in kpis:
            st.markdown(
                f'<div class="tc-kpi-card">'
                f'<div class="tc-kpi-label">{label}</div>'
                f'<div class="tc-kpi-value">{format_currency(value, currency, rate)}</div>'
                f'<div class="tc-kpi-sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)
        st.caption(val["reuse_note"])


def render_cards_row(analysis, currency, rate, weights_available):
    val = analysis["valuation"]
    match = analysis["match"]
    rec = match.get("record")

    id_col, mat_col, mix_col = st.columns(3)

    # Left: Board Identification
    with id_col:
        with st.container(border=True):
            st.markdown('<div class="tc-section-compact"><div class="tc-section-badge">2a</div><h3>Board Identification</h3></div>', unsafe_allow_html=True)
            if rec:
                spec_price = parse_price(rec.get("price"))
                st.markdown(f"<div style='font-size:15px;font-weight:700;margin-bottom:6px;'>{rec.get('name', 'Unknown board')}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:8px;'>{match['status']}</div>", unsafe_allow_html=True)
                if match["code"]:
                    st.markdown(f"<div style='font-size:13px;margin-bottom:4px;'><b>Board code:</b> {match['code']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:13px;margin-bottom:10px;'>{badge(match['confidence'])}</div>", unsafe_allow_html=True)
                # Specs as compact 2-column key/value table
                st.markdown(
                    f"""
                    <table class="tc-table">
                        <tr><td style="width:45%;"><b>Socket</b></td><td>{rec.get('socket', 'Not available')}</td></tr>
                        <tr><td><b>Form factor</b></td><td>{rec.get('form_factor', 'Not available')}</td></tr>
                        <tr><td><b>Max memory</b></td><td>{rec.get('max_memory', 'Not available')} GB</td></tr>
                        <tr><td><b>Memory slots</b></td><td>{rec.get('memory_slots', 'Not available')}</td></tr>
                        <tr><td><b>Market price</b></td><td>{format_currency(spec_price, currency, rate) if spec_price is not None else 'Not available'}</td></tr>
                    </table>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown("<div style='color:var(--tc-text-secondary);'>Not available</div>", unsafe_allow_html=True)
                st.markdown("<div style='color:var(--tc-text-secondary);font-size:13px;'>No matching board record found in the database.</div>", unsafe_allow_html=True)
            if match.get("raw_text"):
                with st.expander("Detected OCR text", expanded=False):
                    st.write(match["raw_text"])

    # Middle: Material Recovery table
    with mat_col:
        with st.container(border=True):
            st.markdown('<div class="tc-section-compact"><div class="tc-section-badge">2b</div><h3>Material Recovery</h3></div>', unsafe_allow_html=True)
            st.markdown('<table class="tc-table">', unsafe_allow_html=True)
            st.markdown('<thead><tr><th style="width:40%;">Material</th><th style="width:35%;">Indicative value</th><th style="width:25%;">Share %</th></tr></thead><tbody>', unsafe_allow_html=True)
            total_val = sum(b["value"] for b in val["breakdown"])
            for b in val["breakdown"]:
                if b["value"] > 0:
                    share = b["value"] / total_val * 100 if total_val > 0 else 0
                    # Gold range note
                    note = b.get("note", "")
                    if "_gold_low" in b:
                        note += f" (range {format_currency(b['_gold_low'], currency, rate)} \u2013 {format_currency(b['_gold_high'], currency, rate)})"
                    st.markdown(
                        f"<tr><td>{b['metal']}</td><td>{format_currency(b['value'], currency, rate)}</td><td>{share:.1f}%</td></tr>",
                        unsafe_allow_html=True,
                    )
            st.markdown(
                f'<tr class="tc-table-row-total"><td><b>Total</b></td><td><b>{format_currency(total_val, currency, rate)}</b></td><td><b>100.0%</b></td></tr>',
                unsafe_allow_html=True,
            )
            st.markdown("</tbody></table>", unsafe_allow_html=True)

    # Right: Material Mix donut chart
    with mix_col:
        with st.container(border=True):
            st.markdown('<div class="tc-section-compact"><div class="tc-section-badge">2c</div><h3>Material Mix</h3></div>', unsafe_allow_html=True)
            exclude_gold = st.checkbox("Show without gold", value=st.session_state.get("exclude_gold", False), key="exclude_gold_cb")
            st.session_state.exclude_gold = exclude_gold
            chart = metal_chart(val["breakdown"], exclude_gold=exclude_gold)
            if chart:
                st.markdown('<div class="tc-donut-wrap">', unsafe_allow_html=True)
                st.plotly_chart(chart, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            # Dominance caption
            total_val = sum(b["value"] for b in val["breakdown"])
            if total_val > 0:
                for b in val["breakdown"]:
                    if b["value"] > 0 and b["value"] / total_val > 0.80:
                        st.caption("Value is dominated by gold; estimate has high uncertainty.")
                        break


def render_visual_evidence(analysis):
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge">3</div>
            <h3>Visual Evidence</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        with st.container(border=True):
            st.markdown('<div style="font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;">Original Image</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(analysis["image"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.markdown('<div class="tc-image-caption">Uploaded motherboard photograph</div>', unsafe_allow_html=True)
    with img_col2:
        with st.container(border=True):
            st.markdown('<div style="font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;">OCR Text Regions</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(analysis["annotated"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.markdown('<div class="tc-image-caption">Detected text regions with bounding boxes</div>', unsafe_allow_html=True)


def render_component_row(analysis, weights_available):
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge">4</div>
            <h3>Component Analysis &amp; Actions</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Component analysis strip (single line)
    with st.container(border=True):
        if not weights_available:
            st.markdown(
                '<div class="tc-notice-amber">'
                'Component detection unavailable. No detections are shown. No trained component-detection weights were found '
                'in the project, so no component counts or percentages are fabricated.'
                '</div>',
                unsafe_allow_html=True,
            )
            with st.expander("Supported classes", expanded=False):
                st.caption(", ".join(COMPONENT_CLASSES))
        else:
            component_analysis = analysis.get("component_analysis")

            if component_analysis is None:
                st.warning(
                    "Component detection could not be completed for this image. "
                    "OCR and motherboard valuation results remain available."
                )
            else:
                metric_cols = st.columns(3)

                with metric_cols[0]:
                    st.metric("Total detections", component_analysis["total"])

                with metric_cols[1]:
                    st.metric(
                        "Component classes detected",
                        len(component_analysis["counts"]),
                    )

                with metric_cols[2]:
                    detections = component_analysis["detections"]
                    average_confidence = (
                        sum(item["confidence"] for item in detections)
                        / len(detections)
                        if detections else 0.0
                    )
                    st.metric(
                        "Average confidence",
                        f"{average_confidence:.1%}",
                    )

                st.markdown("**Detected component counts**")

                count_table = pd.DataFrame([
                    {
                        "Component": class_name,
                        "Detected": component_analysis["counts"].get(class_name, 0),
                    }
                    for class_name in COMPONENT_CLASSES
                ])

                st.dataframe(
                    count_table,
                    hide_index=True,
                    use_container_width=True,
                )

                with st.expander("View YOLO annotated image", expanded=True):
                    st.image(
                        cv2.cvtColor(
                            component_analysis["annotated_image"],
                            cv2.COLOR_BGR2RGB,
                        ),
                        caption="Trained YOLO component-detection output",
                        use_container_width=True,
                    )

                with st.expander("Individual detection details", expanded=False):
                    if detections:
                        details = pd.DataFrame([
                            {
                                "Component": item["class_name"],
                                "Confidence": f'{item["confidence"]:.1%}',
                                "Bounding box": str(item["box"]),
                            }
                            for item in detections
                        ])
                        st.dataframe(
                            details,
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.caption("No components detected at the current confidence threshold.")

    # Action buttons right-aligned
    btn_col1, btn_col2, btn_spacer = st.columns([1, 1, 3])
    with btn_col1:
        pdf_bytes, mime = build_pdf_report(analysis, st.session_state.currency, st.session_state.conversion_rate)
        ext = ".pdf" if mime == "application/pdf" else ".txt"
        st.download_button(
            label="Export report (PDF)",
            data=pdf_bytes,
            file_name=f"tracecircle_report{ext}",
            mime=mime,
            use_container_width=True,
        )
    with btn_col2:
        if st.button("Analyze another board", use_container_width=True, type="secondary"):
            st.session_state.analysis = None
            st.session_state.upload_pending = None
            st.rerun()


def render_footer():
    st.markdown(
        """
        <div class="tc-footer">
            Values are indicative estimates based on typical scrap composition and prevailing metal prices.
            Do not confuse market purchase price with scrap or recovered-metal value. Verify with physical
            inspection and a certified recycler before any action.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Other pages ----------

def render_how_it_works():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>How It Works</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    steps = [
        ("Upload", "Upload a JPG, JPEG or PNG photograph of a motherboard (max 10 MB)."),
        ("OCR and board identification", "EasyOCR reads visible printed codes. Detected codes are matched against the motherboard parts database using exact code matching and fuzzy name matching."),
        ("AI component detection", "The trained YOLOv8s object-detection model identifies candidate components such as ICs, capacitors, resistors, diodes and connectors, and reports detection counts and confidence scores."),
        ("Value estimation", "Reuse value is estimated from available board-market data. Material recovery value uses indicative scrap composition (copper, aluminum, steel and precious-metal estimates) and configured prices. Processing costs are subtracted to calculate net indicative recovery value."),
        ("Recommendation", "The platform combines board identification, detected component evidence and indicative recovery estimates to suggest reuse, component harvesting or material recovery. Physical inspection and electrical testing are required before reuse."),
    ]
    for i, (title, desc) in enumerate(steps, 1):
        with st.container(border=True):
            st.markdown(f"<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:4px;'>{i}. {title}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:13px;color:var(--tc-text-secondary);'>{desc}</div>", unsafe_allow_html=True)

    st.markdown('<div style="margin-top:16px;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Data sources and assumptions</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);'>"
            "Motherboard specifications and market prices come from <code>motherboard_parts.csv</code> "
            "and <code>motherboard_database.csv</code>. Material recovery assumptions (metal fractions, "
            "prices, processing cost) come from <code>recovery_assumptions.json</code>. "
            "Component classes come from <code>datasets/pcb_components/data.yaml</code>."
            "</div>",
            unsafe_allow_html=True,
        )


def render_impact():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>Impact</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:16px;'>"
        "Motherboards contain recoverable materials including copper, aluminum, steel, and trace precious metals. "
        "Identifying a board's model and estimating its recovery value helps decide whether to reuse, harvest "
        "components, or recycle for material value &mdash; reducing e-waste and recovering resources."
        "</div>",
        unsafe_allow_html=True,
    )

    # Estimate section computed only from real inputs
    analysis = st.session_state.get("analysis")
    if analysis is not None:
        val = analysis["valuation"]
        currency = st.session_state.currency
        rate = st.session_state.conversion_rate
        with st.container(border=True):
            st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Indicative recovery estimate (from your uploaded board)</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:8px;'>"
                f"Board: {analysis['match'].get('record', {}).get('name', 'Unknown')}<br>"
                f"Net indicative recovery value: <b>{format_currency(val['net_value'], currency, rate)}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption("All values are indicative estimates based on typical scrap composition and prevailing metal prices. No invention of statistics.")
    else:
        with st.container(border=True):
            st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Indicative recovery estimate</div>", unsafe_allow_html=True)
            st.info("Upload and analyze a motherboard on the Home page to see an indicative recovery estimate here.")


def render_about():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>About</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:12px;'>"
        "TraceCircle is an AI-assisted electronic waste analysis and economic recovery platform. "
        "It analyzes motherboard photographs to identify the model, estimate reuse and material "
        "recovery value, and recommend whether to reuse, harvest components, or recycle."
        "</div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Scope</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);'>"
            "Supports JPG, JPEG, PNG motherboard images. EasyOCR-based text recognition and "
            "YOLOv8s-based component detection. Database matching against ~5,000 motherboard "
            "records. Material recovery estimates use indicative scrap composition assumptions."
            "</div>",
            unsafe_allow_html=True,
        )
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Limitations</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);'>"
            "\u2022 All recovery values are indicative estimates, not guaranteed resale quotes.<br>"
            "\u2022 YOLOv8s detects component candidates; detection does not prove functionality or reusability.<br>"
            "\u2022 OCR identification depends on visible and readable printed codes.<br>"
            "\u2022 Metal composition assumptions are estimates, not laboratory measurements.<br>"
            "\u2022 Inference runs on CPU; first-time EasyOCR setup may require model downloads."
            "</div>",
            unsafe_allow_html=True,
        )


def render_contact():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>Contact</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Get in touch</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:12px;'>"
            "TraceCircle &mdash; Intelligent E-Waste Analysis &amp; Recovery<br>"
            "Email: tracecircle@example.com<br>"
            "GitHub: github.com/tracecircle"
            "</div>",
            unsafe_allow_html=True,
        )


def main():
    st.set_page_config(page_title="TraceCircle", page_icon="\u267b", layout="wide", initial_sidebar_state="auto")
    inject_css()

    parts = load_parts()
    board_db = load_board_db()
    assumptions = load_assumptions()
    weights_available = check_component_weights()

    # ---------- Session state ----------
    if "page" not in st.session_state:
        st.session_state.page = "Home"
    if "analysis" not in st.session_state:
        st.session_state.analysis = None
    if "currency" not in st.session_state:
        st.session_state.currency = "USD"
    if "conversion_rate" not in st.session_state:
        st.session_state.conversion_rate = 83.0
    if "board_weight" not in st.session_state:
        st.session_state.board_weight = float(assumptions["board_weight_kg"])
    if "gold_ppm" not in st.session_state:
        st.session_state.gold_ppm = float(assumptions.get("gold_ppm", 40))
    if "gold_price_per_g" not in st.session_state:
        st.session_state.gold_price_per_g = float(assumptions.get("gold_price_per_g", 66.00))
    if "gold_recovery_rate" not in st.session_state:
        st.session_state.gold_recovery_rate = float(assumptions.get("gold_recovery_rate", 0.85))
    if "exclude_gold" not in st.session_state:
        st.session_state.exclude_gold = False

    # ---------- Sidebar ----------
    weight = render_sidebar(assumptions, weights_available)

    # ---------- Route ----------
    page = st.session_state.page

    if page == "Home":
        currency = st.session_state.currency
        rate = st.session_state.conversion_rate

        # Header
        render_header(currency, rate)

        # Row A: Upload strip
        upload_result = render_upload_row()

        # Handle new upload → run analysis
        if upload_result is not None and st.session_state.analysis is None:
            image = upload_result["image"]
            with st.spinner("Analyzing image\u2026"):
                try:
                    full_results, crop_results = run_ocr(image)
                except Exception as exc:
                    st.error(f"OCR failed: {exc}")
                    full_results, crop_results = [], []
                match = identify_motherboard(full_results + crop_results, parts, board_db)
                annotated = draw_boxes(image, full_results)

                try:
                    component_analysis = detect_components(
                        image,
                        confidence=0.25,
                        image_size=1024,
                    )
                except Exception as exc:
                    st.error(f"Component detection failed: {exc}")
                    component_analysis = None

                valuation = compute_valuation(match.get("record"), assumptions, weight)
                verdict, summary, lines = recommendation(match.get("record"), match, valuation, component_analysis)

            st.session_state.analysis = {
                "name": upload_result["name"],
                "size": upload_result["size"],
                "image": image,
                "annotated": annotated,
                "component_analysis": component_analysis,
                "match": match,
                "valuation": valuation,
                "verdict": verdict,
                "summary": summary,
                "lines": lines,
                "raw_text": match.get("raw_text", ""),
            }
            st.rerun()

        analysis = st.session_state.get("analysis")

        # Rows B-E (only when analysis exists)
        if analysis is not None:
            # Row B
            render_results_row(analysis, currency, rate)

            # Row C
            render_cards_row(analysis, currency, rate, weights_available)

            # Assumptions expander (gold)
            with st.expander("Assumptions (gold recovery)", expanded=False):
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.session_state.gold_ppm = st.number_input(
                        "Gold ppm (mg/kg)", min_value=0.0, value=float(st.session_state.gold_ppm), step=1.0, format="%.1f")
                with col_b:
                    st.session_state.gold_price_per_g = st.number_input(
                        "Gold price (USD/g)", min_value=0.01, value=float(st.session_state.gold_price_per_g), step=0.01, format="%.2f")
                with col_c:
                    st.session_state.gold_recovery_rate = st.number_input(
                        "Gold recovery rate", min_value=0.0, max_value=1.0, value=float(st.session_state.gold_recovery_rate), step=0.05, format="%.2f")
                st.caption("Gold value = weight (kg) x ppm / 1000 x price per gram x recovery rate. Range shown at 70-95% recovery.")

            # Row D
            render_visual_evidence(analysis)

            # Row E
            render_component_row(analysis, weights_available)


    elif page == "How It Works":
        render_how_it_works()
    elif page == "Impact":
        render_impact()
    elif page == "About":
        render_about()
    elif page == "Contact":
        render_contact()


if __name__ == "__main__":
    main()
