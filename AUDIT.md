# TraceCircle — Phase 0 Audit

Date: 2026-12-24
Scope: read-only audit of the repository at commit `557a231` (local `main`), plus untracked/ignored working-tree files.
No application code was changed in Phase 0. This file is the Phase 0 deliverable.

---

## 1. Executive summary

TraceCircle is a Streamlit app that OCRs a motherboard photo, tries to match a board/part
record, and estimates a reuse value plus a material-recovery value. The calculation layer is
not yet trustworthy as a single model:

- Gold is represented twice with different numbers. `recovery_assumptions.json` stores gold as a
  mass fraction of `0.0004` (which is **400 ppm**, not the 40 ppm stated in its own note) at
  `$66,000/kg`. For a 0.6 kg board that row produces **USD 15.84**. The app's special-case gold
  path instead uses a default of **40 ppm**, **$66/g**, and **0.85 recovery**, which produces
  about **USD 1.35** for the same board. The two paths disagree by ~10x, and neither has a
  date/source. This is the root of the reported 15.84 / "USD 660 per gram" symptom.
- Reuse value is `0.0` when the board has no market price, and the UI/net total shows that as
  a known zero. 4,022 of 4,973 rows in `motherboard_parts.csv` (80.9%) have an empty price.
- The board database (`motherboard_database.csv`) contains exactly **one** board code
  (`MS-7699`). Identification otherwise fuzzy-matches OCR text against **motherboard part
  names**, then can use a part's price as if it were the board's market price.
- There is no OCR evaluation set, no component-detection weights, and no trained-model code
  path in the app. The dataset is not in git (the 859 MB zip and extracted tree are ignored),
  and the repository-root `data.yaml` points at `images/train` which does not exist at that
  level.

---

## 2. File map

### Tracked files (`git ls-files`)

| Path | Size / lines | Purpose | Status |
|---|---|---:|---|
| `app.py` | 44,346 bytes / 1,036 lines | Streamlit UI, OCR orchestration, matching, valuation, PDF export | Main application |
| `main.py` | 3,478 bytes / 135 lines | Scratch OCR/identification script for `images/motherboard1.jpg` | Not imported by `app.py`; duplicates part of the pipeline with hard-coded crop coordinates |
| `styles.css` | 10,755 bytes / 465 lines | Dashboard CSS | Presentation only |
| `requirements.txt` | 16 lines | Pinned runtime dependencies | Does not include torch/ultralytics/PyYAML/rapidfuzz/reportlab/pytest; versions differ from the current environment |
| `motherboard_parts.csv` | 273,399 bytes / 4,974 lines (4,973 data rows) | Motherboard **part** catalogue: name, price, socket, form factor, memory, color | 4,957 unique names; 4,022 rows have an empty price; 10+ duplicate names |
| `motherboard_database.csv` | 117 bytes / 2 lines | Board-code database: `MS-7699` → MSI 760GA-P43 (FX) / 760G-P43 (FX), status `candidate` | Only one board code |
| `recovery_assumptions.json` | 1,542 bytes / 20 lines | Board weight, metal fractions/prices, processing cost, reuse share, currency | Provisional; no dates/sources; gold fraction/note inconsistency; still read by `app.py` |
| `datasets/pcb_components/data.yaml` | 19 lines | YOLO dataset config: 13 classes, `train/val/test` paths | Repo-root paths (`images/train`, etc.) do not exist in git; `extracted/fine/data.yaml` is correct for the extracted copy |
| `datasets/pcb_components/README.md` | 95 lines | Dataset description, class counts, split counts, license/use | Counts match the extracted `fine` copy; not a runtime input |
| `datasets/pcb_components/LICENSE.md` | 7 lines | Research/internal use; contact for commercial use | — |
| `datasets/pcb_components/.gitattributes` | 60 lines | Git LFS patterns (`*.pt`, `*.onnx`, `*.zip`, etc.) | LFS is configured but no weights/dataset are tracked |
| `.streamlit/config.toml` | 9 lines | Theme/headless server settings | — |
| `.gitignore` | 122 lines | Ignores outputs, datasets zip/extracted, venv, secrets | Dataset is not reproducible from a fresh clone |
| `images/motherboard1.jpg` | 421,446 bytes, 1200×899×3 | Sample board photo used by `main.py` | Tracked |

### Ignored / untracked working-tree items

| Path | Size / state | Relevance |
|---|---|---|
| `datasets/pcb_components/images_and_labels.zip` | ~859.7 MB (0.80 GiB) compressed | Canonical dataset archive, but gitignored and not committed |
| `datasets/pcb_components/extracted/fine/{images,labels}/{train,val,test}` | 7,236 files, ~0.858 GB | Extracted copy used for counts; gitignored |
| `datasets/pcb_components/.cache/` | tiny Hugging Face cache placeholder | Ignored |
| `outputs/` | empty, ignored | `main.py` writes `outputs/cropped_code.jpg` and `outputs/ocr_result.jpg` here |
| `venv/` | local virtualenv | Ignored |
| `bulk_images/` | exists but appears empty | Not referenced by app |
| `images/mt/*.pdf` (9 files) | untracked | Unrelated metallurgy PDFs; not referenced by app |
| `images/pcb3_jpg.rf.*.jpeg` (3 files) | untracked | Untracked sample images; not referenced by app |

The 9 PDFs and 3 JPEGs are not part of the app pipeline. They were not deleted (deletion
requires your approval).

---

## 3. Data flow: upload to result

1. **App start** (`main()`, `app.py:919`):
   - `load_parts()` (`app.py:37`) reads every row of `motherboard_parts.csv`.
   - `load_board_db()` (`app.py:47`) reads `motherboard_database.csv` into a dict keyed by
     upper-case `board_code`.
   - `load_assumptions()` (`app.py:59`) reads `recovery_assumptions.json`.
   - `check_component_weights()` (`app.py:366`) walks the repo for `*.pt/*.onnx/*.pth/*.bin`
     outside `venv`/`.cache`. Currently returns `False`.
2. **Sidebar** (`render_sidebar`, `app.py:426`): board weight input (default from JSON),
   component-model status chip, supported-class list.
3. **Header** (`render_header`, `app.py:488`): currency selector (USD/INR) and INR/USD rate
   (default `83.0`, editable).
4. **Upload** (`render_upload_row`, `app.py:515`): Streamlit file uploader, 10 MB cap, bytes →
   `np.asarray(bytearray(...))` → `cv2.imdecode(..., IMREAD_COLOR)`.
5. **Analysis trigger** (`app.py:965-990`): on a new upload with no prior analysis,
   - `run_ocr(image)` (`app.py:89`): EasyOCR reader (`get_ocr_reader`, `app.py:71-73`,
     `@st.cache_resource`, English, CPU) runs on the full image and on a CLAHE-enhanced copy
     (`preprocess_for_ocr`, `app.py:76-86`: downscale longest side to 1600, grayscale,
     CLAHE clip 2.0 / 8×8).
   - `identify_motherboard(full + crop results, parts, board_db)` (`app.py:109`):
     - concatenates OCR text, strips to `[A-Z0-9]` (`clean_text`, `app.py:33`);
     - searches `MS\d{4}` (`app.py:124`) and normalizes to `MS-XXXX`;
     - if found in `board_db`, exact match with confidence "High";
     - otherwise fuzzy-matches the cleaned text against **part names** in
       `motherboard_parts.csv` with `difflib.SequenceMatcher` (`app.py:140-172`), thresholds
       0.72 (Strong) and 0.50 (Moderate), top 3 candidates.
   - `compute_valuation(record, assumptions, weight)` (`app.py:177`): material values,
     processing cost, reuse value, net value.
   - `recommendation(record, match, valuation)` (`app.py:246`): reuse-potential buckets and
     text.
   - Results are stored in `st.session_state.analysis` and the page reruns.
6. **Rendering**:
   - KPI cards (`render_results_row`, `app.py:567`): reuse, material, processing, net.
   - Identification card (`render_cards_row`, `app.py:614`): record name/status/code, specs,
     market price, OCR text expander.
   - Material table (`app.py:652-674`): per-material value and share of total; gold-only
     low/high range appended.
   - Donut chart (`metal_chart`, `app.py:287`): material shares; "Show without gold" checkbox
     (`app.py:680`).
   - Gold-only assumptions expander (`app.py:1002-1014`): ppm, USD/g, recovery; caption says
     range is 70–95% recovery.
   - Visual evidence (`render_visual_evidence`, `app.py:696`): original and OCR-annotated images.
   - Component section (`render_component_row`, `app.py:719`): amber notice that detection is
     unavailable; PDF download and "Analyze another board".
   - Other pages: How It Works (`render_how_it_works`), Impact (`render_impact`), About
     (`render_about`), Contact (`render_contact`).
7. **PDF** (`build_pdf_report`, `app.py:381`): tries reportlab; on any exception falls back to
   plain text. Contains reuse, material, processing, net, and a generic disclaimer. It does
   **not** include low/base/high ranges, assumptions, sources, or OCR text.

`main.py` is a separate scratch flow: fixed image path, fixed crop `image[790:880, 260:470]`,
3× upscale, CLAHE, OCR, writes `outputs/cropped_code.jpg` and `outputs/ocr_result.jpg`, then
matches `MS\d{4}` against `motherboard_database.csv`. It is not used by the app.

---

## 4. Where every calculation happens

| Calculation | Location | Formula / behavior | Issue |
|---|---|---|---|
| Gold mass | `app.py:191` | `gold_mass_g = weight_kg * gold_ppm / 1000.0` | Correct only if ppm = mg/kg and weight = kg; bypasses the JSON gold fraction |
| Gold value | `app.py:192` | `mass_g * price_per_g * recovery` | Price is per gram here; JSON price is per kg. Mixing them is 1000× |
| Gold low/high | `app.py:194-195` | same mass × price × 0.70 / 0.95 | Only gold has a range; hardcoded 70/95% |
| Non-gold mass | `app.py:208` | `qty_kg = fraction_of_weight * weight_kg` | Correct |
| Non-gold value | `app.py:209` | `qty_kg * price_per_kg` or `qty_kg * price_usd_per_kg` | Accepts either key; no recovery rate in JSON; no low/base/high |
| Processing cost | `app.py:219` | `weight_kg * processing_cost_usd_per_kg` | Correct units; only one value |
| Reuse value | `app.py:225-232` | `market_price * functional_board_share` if price parses; else `0.0` + note | **Unknown is treated as zero**; violates the "Not estimated" rule |
| Net value | `app.py:234` | `reuse + material - processing` | Single value; includes zero reuse when unknown |
| Reuse potential buckets | `app.py:259-266` | price ≥ 150 → High; ≥ 70 → Moderate; else Low; no price → Uncertain | Thresholds hardcoded; based on board price, but part-row prices can leak in |
| Material share | `app.py:661` | `value / total_value * 100` | Excludes zero-value materials; no low/base/high |
| Dominance warning | `app.py:691` | any material value / total > 0.80 | Only gold is expected, but the loop is generic; text always says gold |
| Donut total | `app.py:300` | sum of positive values | Zero/negative items excluded |
| Currency formatting | `app.py:375-378` | INR: `value * rate`; USD: unchanged | Conversion applied per display value; rate default `83.0` at `app.py:936`; no date/source |
| PDF values | `app.py:399-402` | same formatted values | No ranges/sources |

There are no low/base/high totals in the current return value of `compute_valuation`. Only
gold has a low/high pair, stored as `_gold_low`/`_gold_high` keys inside its breakdown row.

### The gold bug in detail

`recovery_assumptions.json:12` contains:

```json
{ "metal": "Gold (plating, connector fingers)",
  "fraction_of_weight": 0.0004,
  "price_usd_per_kg": 66000.00,
  "note": "Approx. 40 ppm; indicative." }
```

- `0.0004` kg/kg = **400 ppm** (1 ppm = 1e-6 mass fraction), not 40 ppm.
- At 0.6 kg: `0.6 * 0.0004 * 66000 = 15.84` USD. This is exactly the reported figure.
- If the intended concentration is 40 ppm, the fraction should be `0.00004`; the same price
  gives `1.584` USD before recovery.
- The app's gold branch (`app.py:184-206`) does **not** use this row. It defaults to
  `gold_ppm=40`, `gold_price_per_g=66.00`, `gold_recovery_rate=0.85`, giving
  `0.6 * 40 / 1e6 = 0.000024 kg = 0.024 g`; `0.024 * 66 * 0.85 = 1.3464` USD.
- The reported "USD 660 per gram" is what 15.84 implies if you assume 40 ppm:
  `15.84 / (0.6 * 40 / 1e6) = 660,000 USD/kg = 660 USD/g`. That is 10× the JSON's
  `66,000 USD/kg = 66 USD/g`.
- Therefore the repo contains a **10× concentration inconsistency** (400 ppm fraction vs 40 ppm
  note) and a **per-kg vs per-gram unit hazard** (JSON `$66,000/kg` vs a UI field labeled
  `USD/g`). Either alone can produce a 10× or 1000× error; together they produced 15.84.
- The fix must use one representation: ppm (mg/kg) → kg via `ppm / 1,000,000`, price per kg,
  and a single gold path. The old JSON gold row and the app special case must be reconciled.

---

## 5. Every hardcoded price / ppm / weight / rate constant

### `app.py`

| Line | Value | Meaning | Notes |
|---:|---|---|---|
| 29-30 | 10, 1024*1024 | Upload limit 10 MB | UI/security, not economic |
| 82 | 1600 | OCR max image dimension | Processing |
| 84-85 | 2.0, (8,8) | CLAHE clip/tile | Processing |
| 124 | `MS\d{4}` | Board-code regex | Only this format |
| 161, 166 | 0.72, 0.50 | Fuzzy match Strong/Moderate thresholds | Algorithm parameters |
| 184-186 | 40, 66.00, 0.85 | Gold ppm, USD/g, recovery defaults | Hardcoded; should come from assumptions |
| 194-195 | 0.70, 0.95 | Gold low/high recovery | Hardcoded; should be per-material low/base/high |
| 209 | key names `price_per_kg`, `price_usd_per_kg` | Ambiguous price key | Unit ambiguity |
| 259-266 | 150, 70 | Reuse-potential price buckets | Hardcoded |
| 302 | palette hexes | Chart colors | Not economic |
| 368-372 | `*.pt`, `*.onnx`, `*.pth`, `*.bin` | Weight detection globs | Scans repo every rerun |
| 505 | index 0/1 | USD default | UI |
| 691 | 0.80 | >80% dominance warning | UI |
| 936 | 83.0 | INR/USD default | Hardcoded; no date/source |
| 940-944 | 40, 66.00, 0.85 | Gold session defaults | Duplicated with 184-186 |
| 1006-1013 | 0, 0.01, 1.0, 0.05 | Gold input bounds/steps | UI |
| 1014 | "70-95%" | Caption | Must match assumptions |

### `recovery_assumptions.json`

| Line | Field | Value | Notes |
|---:|---|---:|---|
| 2 | `board_weight_kg` | 0.6 | Assumed, not measured |
| 5 | copper fraction | 0.14 | Provisional |
| 6 | copper price | 9.00 USD/kg | Provisional; no date/source |
| 7 | aluminum fraction | 0.04 | Provisional |
| 8 | aluminum price | 2.30 USD/kg | Provisional |
| 9 | steel fraction | 0.06 | Provisional |
| 10 | steel price | 0.60 USD/kg | Provisional |
| 11 | gold fraction | 0.0004 (=400 ppm) | Contradicts note "Approx. 40 ppm" |
| 12 | gold price | 66,000 USD/kg (=66 USD/g) | No date/source |
| 13 | silver fraction | 0.0012 | Provisional |
| 14 | silver price | 880 USD/kg | Provisional |
| 14 | other fraction | 0.005 | Provisional |
| 14 | other price | 4.00 USD/kg | Provisional |
| 16 | processing cost | 1.80 USD/kg | Provisional |
| 5 | reuse share | 0.40 | Provisional; no date/source |
| 18 | currency | USD | No exchange rate |

### `main.py`

| Line | Value | Meaning |
|---:|---|---|
| 7 | `images/motherboard1.jpg` | Hardcoded sample path |
| 30 | `[790:880, 260:470]` | Hardcoded crop for one image |
| 33-39 | `fx=3, fy=3` | Hardcoded upscale |
| 45-50 | CLAHE 2.0 / 8×8 | Processing |
| 61, 91 | `outputs/...` | Hardcoded output paths |
| 107 | `MS\d{4}` | Code regex |
| 118-132 | exact board-code match | Only DB logic |

### Other

- `datasets/pcb_components/data.yaml`: `nc: 13` and 13 class names; no economic constants.
- `datasets/pcb_components/README.md`: class counts (34,470 … 268) and split counts
  (3,005/321/292). These match the extracted `fine` copy; they are documentation, not runtime
  inputs.
- `requirements.txt`: version pins, not values.
- No ppm/price/weight constants were found in `styles.css`, `.streamlit/config.toml`, or
  `.gitignore`.

---

## 6. How models are loaded

- **OCR**: `get_ocr_reader()` (`app.py:71-73`) is `@st.cache_resource` and constructs
  `easyocr.Reader(["en"], gpu=False)` once per process. EasyOCR downloads its detection and
  recognition models on first use (network dependency; not vendored). `run_ocr` runs two
  passes: full image and CLAHE-enhanced image (`app.py:89-94`). No auto-rotate, upscale of
  small text, multi-crop, or confidence-weighted fusion is implemented.
- **Component detection**: there is no model loading code. `check_component_weights()` only
  globs for `*.pt/*.onnx/*.pth/*.bin` outside `venv`/`.cache` (`app.py:366-372`). Currently
  zero such files exist outside ignored paths. The UI therefore always shows "Detection
  unavailable" (`app.py:469-479`, `719-739`). `COMPONENT_CLASSES` (`app.py:23-27`) is
  display-only. `ultralytics` and `torch` are installed in the current environment but are
  not imported by `app.py` and are not pinned in `requirements.txt`.
- **`main.py`** uses EasyOCR directly and a hard-coded crop; it is not the app path.

---

## 7. Dataset location and current state

- Declared location: `datasets/pcb_components/data.yaml` (repo root). It sets `path: .`,
  `train: images/train`, `val: images/val`, `test: images/test`, `nc: 13`, and 13 class names.
- **Problem**: `datasets/pcb_components/images/` does not exist in the repo. The usable
  extracted copy is `datasets/pcb_components/extracted/fine/` with its own correct `data.yaml`
  (`images/train`, etc.). The canonical `images_and_labels.zip` (~859.7 MB / 0.80 GiB) is gitignored, so
  a fresh clone cannot train without manually downloading the dataset.
- Extracted `fine` counts (measured): train 3,005 images/labels, val 321, test 292; total
  3,618 images and 3,618 label files. Class counts match the README exactly:
  Resistor 34,470; Capacitor 33,923; IC 12,015; Electrolytic Capacitor 10,508; Transistor
  4,049; Diode 3,904; Inductor 3,402; Connector 2,867; Marker 2,465; Other 1,680; LED 444;
  Switch/Button 287; Oscillator 268.
- Quality findings: 48 duplicate image groups (48 extra copies; 12 groups cross splits),
  169 empty label files, 0 malformed label lines, 0 empty images. The zip itself was not
  opened; counts are from the extracted copy.
- License: research/educational/internal; commercial use/redistribution requires contacting
  the author. This constrains any trained-weight release.

---

## 8. Dependencies and Python version

### Declared (`requirements.txt`)

Streamlit 1.68.0, opencv-python-headless 5.1.0.95, numpy 2.3.5, pandas 3.1.2, EasyOCR 1.7.2,
Pillow 13.0.0, plotly 7.2.0. EasyOCR is described as pulling torch/torchvision transitively.

### Current environment (measured)

- Python **3.13.7** (`C:\Users\lenovo\AppData\Local\Programs\Python\Python313`).
- Installed: numpy 2.4.3, opencv-python 5.0.0.93 (non-headless), pandas 2.3.3,
  streamlit 1.66.1, torch 2.14.1, torchvision 0.29.1, ultralytics 8.4.184,
  ultralytics-platform 0.1.91, ultralytics-thop 2.2.3, PyYAML 6.0.3.
- **Missing**: easyocr, plotly, pytest, rapidfuzz, reportlab. Because `app.py` imports
  easyocr and plotly at module scope, the app currently cannot be imported in this environment.
- Version drift: requirements pins differ from installed versions (e.g., streamlit 1.68 vs
  1.66.1, numpy 2.3.5 vs 2.4.3, pandas 3.1.2 vs 2.3.3, opencv headless 5.1.0.95 vs
  opencv-python 5.0.0.93). There is no lock/constraints file.
- `PyYAML` is installed but not declared; `rapidfuzz` is requested by Phase 2 but not
  declared; `reportlab` is an optional PDF dependency not declared; pytest is not declared.

---

## 9. Free-hosting memory / runtime risks

- torch CPU + EasyOCR is the dominant cost. Importing torch and loading the English reader
  typically consumes a large fraction of a 1 GB free-container memory budget; exact usage was
  **not measured** here (no memory profiling run). EasyOCR model files are downloaded on
  first use, so cold starts also depend on network/disk.
- `run_ocr` performs two full-image OCR passes (original + CLAHE) and stores the original,
  annotated, and analysis objects in Streamlit session state. The upload cap is 10 MB; the
  preprocessor downscales to a 1600 px longest side, but both passes and the annotated copy
  remain in memory. Peak memory was **not measured**.
- `check_component_weights()` runs a `rglob` over the whole repo on every rerun. With the
  859 MB zip and 7,236 extracted files present locally, this is unnecessary I/O and can be
  slow; it does not load the dataset into RAM.
- The dataset zip/extracted tree is not loaded by the app, but it should not be deployed with
  the app; it is gitignored anyway.
- `pandas` over 4,973 rows and the 1-row board DB are trivial. The risk is torch/EasyOCR and
  image buffers, not the data tables.
- Recommendations for Phase 1/2: lazy model loading behind a button, single OCR pass with
  fallback crops, lower max dimension, explicit memory/startup notes, and no deployment of
  dataset archives.

---

## 10. Ranked bug list

1. **Critical — dual gold models and unit/concentration inconsistency.** JSON gold row is
   400 ppm at $66,000/kg → $15.84 for 0.6 kg; app path is 40 ppm at $66/g and 0.85 recovery
   → ~$1.35. The 400 ppm fraction contradicts the 40 ppm note. Per-kg vs per-gram UI fields
   add a 1000× hazard. No single source of truth.
2. **High — reuse value is zero when the market price is missing.** 4,022/4,973 part rows
   (80.9%) have empty prices; `app.py:225-232` sets `reuse_value = 0.0` and the UI/net shows
   a known zero. Required behavior is "Not estimated".
3. **High — board identification is not board-level.** `motherboard_database.csv` has one
   row. Otherwise the app fuzzy-matches OCR text against motherboard **part** names and can
   use a part's price as the board's market price. This is a category error and can produce
   misleading reuse values.
4. **High — OCR accuracy is unmeasured.** No `eval/ocr_labels.csv`, no evaluation script, no
   unmatched-code log. Any accuracy claim would be fabricated. The current matcher also only
   recognizes `MS\d{4}` and ignores OCR confidence.
5. **High — component detection has no weights, no training/eval path, and the dataset is not
   in git.** `check_component_weights` finds zero weights; `data.yaml` root paths are wrong;
   the 859 MB zip/extracted tree is ignored. Dataset quality issues: 48 duplicate image groups,
   169 empty label files.
6. **High — dependency/reproducibility gaps.** easyocr, plotly, pytest, rapidfuzz, and
   reportlab are missing in the current environment; torch/ultralytics/PyYAML are not
   declared; pins drift from installed versions; OpenCV headless vs non-headless mismatch.
   `app.py` cannot be imported as-is here.
7. **High — no sources or dates for prices, fractions, recovery rates, reuse share, or
   processing cost.** The JSON values are provisional. This prevents audit, updating, and
   compliance with the "no fabricated sources" rule.
8. **Medium-high — hardcoded economic defaults in `app.py`.** Gold 40 ppm/$66/g/0.85 and
   70–95% range, INR rate 83.0, reuse/price thresholds, and gold-only expander. No
   low/base/high totals; net is a single number.
9. **Medium — OCR preprocessing and matching are limited.** No auto-rotate, contrast beyond
   CLAHE, small-text upscale, multi-crop, or confidence scoring; `main.py` has a hardcoded
   crop for one image; matching uses `difflib` against part names only.
10. **Medium — PDF report is thin.** It lacks ranges, assumptions, sources, OCR text, and
    "Not estimated" handling; a broad `except Exception` silently falls back to text.
11. **Medium — `check_component_weights` scans the whole repo on every rerun** (7,236 files +
    859 MB zip locally), causing avoidable I/O.
12. **Low — untracked/ignored artifacts** (9 metallurgy PDFs, 3 sample JPEGs, empty
    `bulk_images/`, `outputs/`, venv, dataset zip/extracted) confuse the working tree and
    deployment context. Not deleted without approval.
13. **Low — no test suite, no pytest, no lock file**, and `README`/About text contains
    claims (e.g., "~5,000 motherboard records") that are not all backed by board-level data.
14. **Low — minor consistency issues**: `parse_price` treats `0` as missing via `if price:`;
    `metal_chart` silently drops non-positive values; the dominance message always says gold;
    `main.py` duplicates the OCR/ID pipeline with different logic.

---

## 11. What is not measured / not available

- OCR top-1 accuracy, unreadable share, and database match share: **Not available** (no labels
  or eval harness).
- Component-detection precision/recall/counts: **Not available** (no weights, training, or
  evaluation).
- Actual board weight, metal fractions, gold/silver ppm, and recovery rates: **Not measured**;
  the JSON values are provisional assumptions.
- Metal prices and their dates/sources: **Not available** in the repo; the values in
  `recovery_assumptions.json` are unverified inputs.
- Board market prices: only 951/4,973 part rows have a price; the board DB has no price column.
- Memory usage, cold-start time, and OCR runtime: **Not measured**.
- Dataset duplicate/empty-label counts are from the extracted `fine` copy; the 800 MB zip was
  not opened.

---

## 12. Proposed Phase 1 direction (not implemented yet)

1. Create `assumptions.yaml` as the single source of truth for: board weight; per-material
   low/base/high composition (with gold in ppm and an explicit ppm→kg conversion); per-material
   low/base/high recovery rates; metal prices per kg with `price_date`, `source_url`, and a
   TODO/status when unknown; processing cost per kg with date/source; currency and INR/USD
   rate with date/source; reuse share with low/base/high and source.
2. Implement pure valuation functions in a testable module (keeping `compute_valuation` as the
   app-facing name): `mass_kg = weight_kg × fraction` for mass-fraction inputs, or
   `weight_kg × ppm / 1,000,000` for ppm; `value = mass_kg × recovery_rate × price_per_kg`;
   compute low/base/high per material and totals; return reuse as `None`/not estimated when no
   price; convert currency once at display/export time.
3. Replace the gold-only expander with a full Assumptions expander showing every input, unit,
   low/base/high, source, date, and availability/TODO. Add a "Show without gold" toggle that
   recalculates totals/chart, and a >80% dominance warning for any material.
4. Add pytest coverage: ppm conversion, a hand-calculated worked example, low ≤ base ≤ high,
   no negatives, missing-price → not estimated (not zero), optional price fetch fallback, and
   a per-material implied-price-per-gram sanity check against configurable plausible bands.
5. Migrate `app.py` off `recovery_assumptions.json` and off hardcoded 40/66/0.85/83.0.
   `recovery_assumptions.json` will be left in place (not deleted) but marked non-runtime; I
   will ask before archiving/deleting it. If you prefer it removed, say so explicitly.
6. Add an optional price-fetch path that catches all errors and falls back to the dated config
   value; it must never crash the app.
7. Run the new tests before every commit; keep commits small on `phase-0-audit`/a Phase 1
   branch.

### Decisions needed from you before Phase 1

- Confirm gold base concentration **40 ppm** (the note/task) rather than the JSON's 400 ppm.
- Confirm whether to keep the existing provisional prices (copper $9/kg, aluminum $2.30/kg,
  steel $0.60/kg, gold $66,000/kg, silver $880/kg, other $4/kg, processing $1.80/kg, reuse
  share 0.40, weight 0.6 kg) or supply sourced replacements. I will not invent sources.
- Approve retiring `recovery_assumptions.json` (or tell me to archive/delete it; I will not
  delete without approval).
- The brief ends mid-sentence at Phase 3.1 ("class"); I will need the remaining Phase 3
  requirements when we reach that phase.

---

## 13. Recommended next action

Approve Phase 1. The first commits should be: (a) `assumptions.yaml` + pure valuation module,
(b) tests for conversions/ranges/price sanity/missing-price, (c) app wiring, ranges, assumptions
expander, and Not-estimated handling, (d) optional price fetch/fallback. No dataset, weight,
or large download should be committed.
