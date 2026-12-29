import io
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageOps

mp_pose = mp.solutions.pose

# Standard reference object real-world dimensions in cm (longest side, shortest side)
REFERENCE_SIZES_CM = {
    "card": (8.56, 5.398),   # Standard ATM/Credit card
    "a4": (29.7, 21.0),      # A4 sheet
}


def decode_image(image_bytes: bytes):
    """Decode uploaded image bytes, apply mobile EXIF rotation, and return a BGR OpenCV image."""
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)
        pil_img = pil_img.convert("RGB")
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        raise ValueError("Invalid image file.")


def find_reference_px_per_cm(img, ref_type: str = "card"):
    """
    Finds the reference object (card or A4 sheet) using contour detection + aspect ratio validation.
    Returns (px_per_cm, (x, y, w, h)) or (None, None).
    """
    img_h, img_w, _ = img.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(blur, 40, 130)
    edged = cv2.dilate(edged, None, iterations=2)
    edged = cv2.erode(edged, None, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    ref_long_cm, ref_short_cm = REFERENCE_SIZES_CM.get(ref_type, (8.56, 5.398))
    expected_ratio = ref_long_cm / ref_short_cm
    min_area = (img_w * img_h) * (0.08 if ref_type == "a4" else 0.004)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours:
        area = cv2.contourArea(c)
        if area < max(1500, min_area):
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.025 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            ratio = max(w, h) / max(1, min(w, h))
            # Check aspect ratio against expected card/A4 ratio
            if abs(ratio - expected_ratio) > 0.45:
                continue
            longest_px = max(w, h)
            px_per_cm = longest_px / ref_long_cm
            return px_per_cm, (x, y, w, h)

    return None, None


def measure_person_height(image_bytes: bytes, ref_type: str = "card", camera_height_cm: float = 150.0):
    img = decode_image(image_bytes)
    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    px_per_cm, _ = find_reference_px_per_cm(img, ref_type)
    calibration_mode = "reference" if px_per_cm else "estimated"

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    ) as pose:
        results = pose.process(rgb)

    if not results.pose_landmarks:
        return {"error": "No person detected. Make sure the full body is visible in frame."}

    lm = results.pose_landmarks.landmark
    nose = lm[mp_pose.PoseLandmark.NOSE]
    left_eye = lm[mp_pose.PoseLandmark.LEFT_EYE]
    right_eye = lm[mp_pose.PoseLandmark.RIGHT_EYE]
    left_heel = lm[mp_pose.PoseLandmark.LEFT_HEEL]
    right_heel = lm[mp_pose.PoseLandmark.RIGHT_HEEL]
    left_foot = lm[mp_pose.PoseLandmark.LEFT_FOOT_INDEX]
    right_foot = lm[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX]

    # Use lowest visible heel or foot index for the bottom
    foot_candidates = [
        pt.y * h
        for pt in (left_heel, right_heel, left_foot, right_foot)
        if pt.visibility > 0.35
    ]
    if not foot_candidates:
        return {"error": "Feet not clearly visible. Step back so your full body fits in frame."}
    foot_y = max(foot_candidates)

    # Average eye level for a more stable head reference
    eye_y = ((left_eye.y + right_eye.y) / 2.0) * h
    raw_px_height = foot_y - eye_y
    if raw_px_height <= 0:
        return {"error": "Could not detect both head and feet clearly."}

    # Top of head is typically ~6.5–7.5% of total height above the eyes
    head_offset_px = raw_px_height * 0.075
    total_px_height = raw_px_height + head_offset_px

    if px_per_cm:
        height_cm = total_px_height / px_per_cm
        margin_cm = 3.0
    else:
        # Fallback estimate when no reference object is present
        height_cm = (total_px_height / (h * 0.78)) * 170.0
        margin_cm = 8.0

    return {
        "mode": "person",
        "calibration": calibration_mode,
        "height_cm": round(height_cm, 1),
        "margin_cm": margin_cm,
        "px_per_cm": round(px_per_cm, 2) if px_per_cm else None,
        "landmarks": {
            "top_y_norm": max(0.0, (eye_y - head_offset_px) / h),
            "bottom_y_norm": min(1.0, foot_y / h),
            "x_norm": nose.x,
        },
    }


def measure_object_dimensions(image_bytes: bytes, ref_type: str = "card"):
    img = decode_image(image_bytes)
    img_h, img_w, _ = img.shape
    px_per_cm, ref_box = find_reference_px_per_cm(img, ref_type)

    # If using an A4 sheet and it was found, search INSIDE the paper region first
    search_x, search_y, search_w, search_h = 0, 0, img_w, img_h
    if ref_type == "a4" and ref_box is not None:
        rx, ry, rw, rh = ref_box
        pad_x = int(rw * 0.05)
        pad_y = int(rh * 0.05)
        search_x = max(0, rx + pad_x)
        search_y = max(0, ry + pad_y)
        search_w = max(1, rw - 2 * pad_x)
        search_h = max(1, rh - 2 * pad_y)

    roi = img[search_y:search_y + search_h, search_x:search_x + search_w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(blur, 40, 140)
    edged = cv2.dilate(edged, None, iterations=2)
    edged = cv2.erode(edged, None, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"error": "No clear object detected. Place the object on a plain surface."}

    cx_roi, cy_roi = search_w / 2, search_h / 2
    candidates = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < 1500:
            continue
        x, y, w, h = cv2.boundingRect(c)

        # Skip contours that cover almost the entire ROI/frame
        if w > search_w * 0.85 or h > search_h * 0.85:
            continue

        # Convert coordinates back to full image
        abs_x = x + search_x
        abs_y = y + search_y

        # Skip the reference card itself when searching full frame
        if ref_type == "card" and ref_box and abs(abs_x - ref_box[0]) < 20 and abs(abs_y - ref_box[1]) < 20:
            continue

        # Score: prefer larger objects closer to the center
        cx, cy = x + w / 2, y + h / 2
        dist = np.hypot(cx - cx_roi, cy - cy_roi)
        score = area / (1.0 + dist)
        candidates.append((score, (abs_x, abs_y, w, h)))

    if not candidates:
        return {"error": "No clear object detected. Try a plain background or center the object."}

    _, (x, y, w_px, h_px) = max(candidates, key=lambda item: item[0])

    if px_per_cm:
        calibration_mode = "reference"
        length_cm = max(w_px, h_px) / px_per_cm
        breadth_cm = min(w_px, h_px) / px_per_cm
        margin_cm = 1.5
    else:
        calibration_mode = "estimated"
        est_px_per_cm = img_w / 100.0
        length_cm = max(w_px, h_px) / est_px_per_cm
        breadth_cm = min(w_px, h_px) / est_px_per_cm
        margin_cm = 6.0

    return {
        "mode": "object",
        "calibration": calibration_mode,
        "length_cm": round(length_cm, 1),
        "breadth_cm": round(breadth_cm, 1),
        "margin_cm": margin_cm,
        "px_per_cm": round(px_per_cm, 2) if px_per_cm else None,
        "box_norm": {
            "x": x / img_w,
            "y": y / img_h,
            "w": w_px / img_w,
            "h": h_px / img_h,
        },
    }
