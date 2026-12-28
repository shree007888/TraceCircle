from collections import Counter
from pathlib import Path

import streamlit as st


BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "tracecircle_yolov8s_best.pt"

EXPECTED_CLASSES = [
    "Resistor",
    "Capacitor",
    "Electrolytic Capacitor",
    "IC",
    "Inductor",
    "Diode",
    "LED",
    "Transistor",
    "Oscillator",
    "Connector",
    "Switch/Button",
    "Other",
    "Marker",
]


@st.cache_resource
def load_component_model():
    """Load the trained YOLO model once and reuse it across Streamlit reruns."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model checkpoint not found: {MODEL_PATH}"
        )

    from ultralytics import YOLO

    model = YOLO(str(MODEL_PATH))

    names = model.names
    if isinstance(names, dict):
        actual_classes = [names[i] for i in sorted(names)]
    else:
        actual_classes = list(names)

    if actual_classes != EXPECTED_CLASSES:
        raise ValueError(
            "Model class order does not match TraceCircle's expected classes. "
            f"Expected: {EXPECTED_CLASSES}; Found: {actual_classes}"
        )

    if model.task != "detect":
        raise ValueError(
            f"Expected an object-detection model, but found task: {model.task}"
        )

    return model


def detect_components(image, confidence=0.25, image_size=1024):
    """
    Detect electronic components in an OpenCV BGR image.

    Returns:
        annotated_image: BGR image with detection boxes.
        detections: individual component detections.
        counts: class-wise detection counts.
    """

    if image is None or not hasattr(image, "shape") or image.size == 0:
        raise ValueError("Invalid or empty input image.")

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    model = load_component_model()

    results = model.predict(
        source=image,
        imgsz=image_size,
        conf=confidence,
        device="cpu",
        max_det=1000,
        verbose=False,
    )

    if not results:
        raise RuntimeError("YOLO did not return an inference result.")

    result = results[0]
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = result.names[class_id]
            score = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": score,
                "box": [
                    round(float(x1), 2),
                    round(float(y1), 2),
                    round(float(x2), 2),
                    round(float(y2), 2),
                ],
            })

    counts = dict(Counter(
        detection["class_name"] for detection in detections
    ))

    annotated_image = result.plot()

    return {
        "annotated_image": annotated_image,
        "detections": detections,
        "counts": counts,
        "total": len(detections),
        "confidence_threshold": confidence,
        "image_size": image_size,
    }
